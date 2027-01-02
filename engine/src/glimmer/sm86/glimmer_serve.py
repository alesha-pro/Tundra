#!/usr/bin/env python3
"""Chat with a packed INT4 or GGUF target, image encoder and DFlash-2 assistant."""
import argparse
import html
import importlib.util
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from glimmer_protocol import Channels, Policy, fail, history

MODEL = "muse-glimmer"
EFFORTS = ("low", "medium", "high", "xhigh")
THINK = " to=self<|message|>"
ENDPOINTS = {
    "health": "/health",
    "v1": "/v1",
    "models": "/v1/models",
    "chat_completions": "/v1/chat/completions",
    "completions": "/v1/completions",
}


def _loader_diag_module():
    """Optional terminal/serve/loader_diag.py next to this frontend (for Linux CUDA 12 library discovery)."""
    if "_glimmer_loader_diag" in sys.modules:
        return sys.modules["_glimmer_loader_diag"]
    here = Path(__file__).resolve()
    roots = (here.parent, *here.parents[3:5])
    path = next((r / "terminal/serve/loader_diag.py" for r in roots
                 if (r / "terminal/serve/loader_diag.py").is_file()), None)
    if path is None:
        return None
    spec = importlib.util.spec_from_file_location("_glimmer_loader_diag", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules["_glimmer_loader_diag"] = module
    spec.loader.exec_module(module)
    return module


def _status_html(info):
    model = html.escape(str(info["model"]))
    status = html.escape(str(info["status"]))
    cap = info.get("capacity")
    cap_text = f"{cap:,} tokens" if isinstance(cap, int) else "auto"
    rows = "".join(
        f"<li><code>{html.escape(path)}</code> ({html.escape(name)})</li>"
        for name, path in ENDPOINTS.items()
    )
    return (
        "<!doctype html>\n"
        "<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        "<title>Tundra - Muse-Glimmer</title>"
        "<style>"
        "body{font-family:system-ui,-apple-system,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;"
        "background:#f8fafc;color:#0f172a;line-height:1.5}"
        "code{background:#e2e8f0;padding:0.15rem 0.35rem;border-radius:4px}"
        ".card{background:#fff;border:1px solid #cbd5e1;border-radius:10px;padding:1rem 1.25rem;margin:1rem 0}"
        "textarea{width:100%;box-sizing:border-box;min-height:80px;padding:0.6rem;border:1px solid #cbd5e1;border-radius:8px;font:inherit}"
        "button{margin-top:0.5rem;padding:0.5rem 1rem;border:0;border-radius:8px;background:#0369a1;color:#fff;font:inherit;cursor:pointer}"
        "pre{white-space:pre-wrap;background:#0f172a;color:#e2e8f0;padding:0.85rem;border-radius:8px;min-height:2.5rem}"
        "</style></head><body>"
        "<h1>Tundra Muse-Glimmer</h1>"
        f"<div class=\"card\"><p><strong>Status:</strong> {status} | "
        f"<strong>Model:</strong> <code>{model}</code> | "
        f"<strong>Context:</strong> {html.escape(cap_text)}</p>"
        f"<p><strong>Endpoints:</strong></p><ul>{rows}</ul></div>"
        "<div class=\"card\"><h2>Quick chat</h2>"
        "<textarea id=\"prompt\" placeholder=\"Ask Muse-Glimmer...\"></textarea>"
        "<button id=\"send\" type=\"button\">Send</button>"
        "<pre id=\"out\">Ready.</pre></div>"
        "<script>"
        "const btn=document.getElementById('send'),inp=document.getElementById('prompt'),out=document.getElementById('out');"
        "btn.onclick=async()=>{"
        "const text=inp.value.trim();if(!text)return;btn.disabled=true;out.textContent='Generating...';"
        "try{const r=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},"
        f"body:JSON.stringify({{model:{json.dumps(info['model'])},messages:[{{role:'user',content:text}}]}})}});"
        "const d=await r.json();"
        "out.textContent=d.error?('Error: '+d.error.message):(d.choices&&d.choices[0]&&d.choices[0].message&&d.choices[0].message.content)||JSON.stringify(d,null,2);"
        "}catch(e){out.textContent='Request failed: '+e;}finally{btn.disabled=false;}};"
        "</script></body></html>\n"
    ).encode("utf-8")


def agent_layer():
    """terminal/serve/agent_template.py, the same clock and rules as the main server's. Loaded only when asked for."""
    if "agent_template" not in sys.modules:
        here = Path(__file__).resolve()
        roots = (here.parent, *here.parents[3:5])
        path = next((r / "terminal/serve/agent_template.py" for r in roots
                     if (r / "terminal/serve/agent_template.py").is_file()), None)
        if path is None:
            fail("the agent mode needs terminal/serve/agent_template.py next to this frontend")
        spec = importlib.util.spec_from_file_location("agent_template", path)
        module = sys.modules["agent_template"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return sys.modules["agent_template"]


def native_effort(word):
    """The level of this model behind a level or a mode of the agent layer. It has no level above xhigh."""
    word = agent_layer().native_effort(word)
    return {"none": "low", "max": "xhigh"}.get(word, word)


def agent_request(request, settings, default):
    """(request, Plan or None, layer or None). The request comes back as it is when nothing asks for the agent mode."""
    kwargs = request.get("chat_template_kwargs")
    if settings is None and not any(name in source for name in ("agent_template", "clock_inject")
                                    for source in (request, kwargs if isinstance(kwargs, dict) else {})):
        return request, None, None
    layer = agent_layer()
    request, plan = layer.plan(request, "openai", settings or layer.OFF, default)
    if plan and plan.template:
        request = {**request, "reasoning_effort": native_effort(request.get("reasoning_effort", default))}
        if plan.effort == "none":
            request["enable_thinking"] = False
    return request, plan, layer if plan else None


def clocked(messages, policy, layer):
    """The clock opens the thinking, in the prompt and in the parser alike; without thinking it ends the last message."""
    if not isinstance(messages[-1], dict) or messages[-1].get("role") == "assistant":
        return messages
    stamp = layer.clock_text(layer.agent_step(messages))
    if policy.thinking is False:
        return layer.with_reminder(messages, stamp)
    policy.prefix = THINK + stamp
    return messages


class ChatFormat:
    def __init__(self, root):
        try:
            from jinja2.sandbox import ImmutableSandboxedEnvironment
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Missing Python package 'jinja2'. Install runtime dependencies with: "
                "python -m pip install -r requirements.txt"
            ) from exc
        try:
            from tokenizers import Tokenizer
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Missing Python package 'tokenizers'. Install runtime dependencies with: "
                "python -m pip install -r requirements.txt (or: python -m pip install tokenizers)"
            ) from exc

        target = root / "packed-int4"
        self.tok = Tokenizer.from_file(str(target / "tokenizer.json"))
        self.bos = json.loads((target / "tokenizer_config.json").read_text())["bos_token"]
        source = (target / "chat_template.jinja").read_text()
        # Generation spans mark training labels only. Retain their whitespace rules.
        source = re.sub(r"{%- (?:end)?generation %}", "{%- set span = true %}", source)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = fail
        self.template = env.from_string(source)

    def encode(self, messages, effort, date=None, policy=None, images=None, layer=None):
        if effort not in EFFORTS:
            fail("unsupported reasoning_effort")
        policy = policy or Policy({})
        if layer:                               # the clocks in the earlier reasoning stay whole whatever the template trims
            messages, restore = layer.hide_clocks(messages, ("reasoning_content", "reasoning"))
        messages = history(messages, images)
        # The native template has no tool_choice or thinking switch.
        # Restrict available schemas and prime the corresponding recipient.
        if policy.required:
            messages.append(dict(role="developer", content=(
                "You must call the appropriate provided function(s) now. "
                "Use a separate message for each call. Do not answer directly.")))
        if policy.tools and not policy.parallel:
            messages.append(dict(role="developer", content="Use at most one function call in this turn."))
        text = self.template.render(
            messages=messages, tools=policy.tools,
            reasoning_effort=effort, add_generation_prompt=True, bos_token=self.bos,
            current_date=date or datetime.now(timezone.utc).date().isoformat())
        return self.tok.encode((restore(text) if layer else text) + policy.prefix, add_special_tokens=False).ids

    def decode(self, ids, policy=None):
        channels = Channels(policy or Policy({}), lambda delta: None)
        channels.feed(self.tok.decode(ids, skip_special_tokens=False))
        return channels.finish()[0]


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def timings_from_row(row, prompt_tokens, generated):
    """`timings` in llama.cpp's names, from the engine's final row.

    The engine reports durations in seconds (`pp_s` prefill, `seconds` decode);
    rates are derived here. The engine's own keys (`pp_s`, `seconds`, `tok_s`,
    `cached_tokens`, `rounds`, `tau`, `ms`, `prefill`, …) are kept alongside
    the llama.cpp names, so existing clients keep reading them. `draft_n` is
    not reported by the engine, so only `draft_n_accepted` is given:
    (generated - 1) - rounds, omitted if negative. The decode rate matches
    the runner's `tok_s`: (generated - 1) / seconds, first token to last, so
    a one-token reply has no rate.
    """
    timings = {key: value for key, value in row.items() if key != "ids"}
    cache_n = int(row.get("cached_tokens") or 0)
    cache_n = max(0, min(cache_n, prompt_tokens))
    prompt_n = prompt_tokens - cache_n
    pp_s, seconds = _number(row.get("pp_s")), _number(row.get("seconds"))
    prompt_ms = round(pp_s * 1000, 1) if pp_s is not None else None
    predicted_ms = round(seconds * 1000, 1) if seconds is not None else None
    if pp_s is not None:
        timings["prefill_ms"] = pp_s * 1000
    timings.update({"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": prompt_ms,
                    "prompt_per_token_ms": round(prompt_ms / prompt_n, 3)
                    if prompt_n and prompt_ms is not None else None,
                    "prompt_per_second": round(prompt_n / pp_s, 1)
                    if prompt_n and pp_s and pp_s > 0 else None,
                    "predicted_n": generated, "predicted_ms": predicted_ms,
                    "predicted_per_token_ms": round(seconds * 1000 / (generated - 1), 3)
                    if generated > 1 and seconds is not None else None,
                    "predicted_per_second": round((generated - 1) / seconds, 1)
                    if generated > 1 and seconds and seconds > 0 else None})
    rounds = row.get("rounds")
    # Serial mode has no drafter: `rounds` is just decode steps, so draft
    # fields would falsely imply speculative decoding happened.
    if row.get("mode") != "serial" and isinstance(rounds, int) \
            and not isinstance(rounds, bool) and rounds > 0 and generated > 1:
        accepted = (generated - 1) - rounds
        if accepted >= 0:
            timings["draft_n_accepted"] = accepted
        timings["draft_rounds"] = rounds
    if _number(row.get("ms")) is not None:
        timings["ms_per_round"] = row["ms"]
    if isinstance(row.get("prefill"), int) and not isinstance(row.get("prefill"), bool):
        timings["prefill_chunk"] = row["prefill"]
    return timings


class Runner:
    def __init__(self, args):
        self.args = args
        self.format = ChatFormat(args.model_dir)
        self.vision = None
        self.vision_lock = threading.Lock()
        self.parallel = int(getattr(args, "parallel", 1) or 1)
        self.multi_slot = self.parallel > 1
        if self.multi_slot and getattr(args, "draft_gguf", None) is not None:
            raise ValueError("--draft-gguf is not supported with --parallel > 1 (multi-slot paged mode)")
        self.stdin_lock = threading.Lock()
        self.pending_lock = threading.Lock()
        self.pending = {}
        self.req_seq = 0
        self.reader_thread = None
        self.reader_eof = False
        tp_arg = getattr(args, "tp", None)
        gpus_arg = getattr(args, "gpus", None)
        gpu_ids_arg = getattr(args, "gpu_ids", None)
        if tp_arg is not None and gpus_arg is not None and int(tp_arg) != int(gpus_arg):
            raise ValueError("--tp disagrees with --gpus")
        cmd = [str(args.runner.resolve()), str(args.model_dir), "--serve-stdio"]
        if tp_arg is not None:
            cmd.extend(["--tp", str(tp_arg)])
        elif gpus_arg is not None:
            cmd.extend(["--gpus", str(gpus_arg)])
        elif not gpu_ids_arg:
            cmd.extend(["--gpus", "1"])
        if gpu_ids_arg:
            cmd.extend(["--gpu-ids", str(gpu_ids_arg)])
        if self.multi_slot:
            cmd.extend(["--parallel", str(self.parallel)])
        if args.capacity is not None:
            cmd.extend(["--capacity", str(args.capacity)])
        if getattr(args, "fast_prefill", False):
            cmd.append("--fast-prefill")
        if getattr(args, "gpu_embed", False):
            cmd.append("--gpu-embed")
        if getattr(args, "no_draft", False):
            cmd.append("--no-draft")
        if getattr(args, "no_prompt_cache", False):
            cmd.append("--no-prompt-cache")
        for flag in ("cvec", "cvec_scale", "cvec_layers", "cvec_start", "cvec_gate", "cvec_deadline",
                     "gguf", "draft_gguf", "draft_tree", "kv_type", "vram_budget", "ubatch"):
            value = getattr(args, flag, None)
            if value is not None:
                cmd.extend(["--" + flag.replace("_", "-"), str(value)])
        for lora_spec in (getattr(args, "lora", None) or ()):
            cmd.extend(["--lora", str(lora_spec)])
        child_env = dict(os.environ)
        diag = _loader_diag_module() if sys.platform.startswith("linux") else None
        if diag is not None:
            child_env = diag.with_linux_cuda12_env(child_env, extra_dirs=[args.runner.resolve().parent / "lib"])
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, bufsize=1, env=child_env)
        try:
            ready = self._read_raw()
            if not ready.get("ready"):
                raise RuntimeError("runner failed to initialize")
            if isinstance(ready.get("capacity"), int) and ready["capacity"] > 0:
                self.args.capacity = ready["capacity"]
            elif self.args.capacity is None:
                raise RuntimeError("runner did not report its capacity")
            if self.multi_slot:
                self.reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
                self.reader_thread.start()
        except BaseException as exc:
            self.close()
            rc = self.proc.returncode
            if isinstance(exc, RuntimeError) and diag is not None and rc == 127:
                note = diag.linux_loader_note(rc, env=child_env, extra_dirs=[args.runner.resolve().parent / "lib"])
                if note:
                    raise RuntimeError(f"{exc}{note}") from exc
            raise

    def _read_raw(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("runner exited")
        return json.loads(line)

    def _reader_loop(self):
        try:
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    break
                row = json.loads(line)
                req_id = str(row.get("req_id", ""))
                with self.pending_lock:
                    q = self.pending.get(req_id)
                if q is not None:
                    q.put(row)
        except BaseException:
            pass
        finally:
            with self.pending_lock:
                self.reader_eof = True
                queues = list(self.pending.values())
            for q in queues:
                q.put(None)

    def read(self, q=None):
        if q is None:
            return self._read_raw()
        item = q.get()
        if item is None:
            raise RuntimeError("runner exited")
        return item

    def _next_req_id(self):
        with self.pending_lock:
            self.req_seq += 1
            return f"r{self.req_seq}"

    def close(self):
        try:
            with self.stdin_lock:
                if self.proc.poll() is None:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass
        try:
            self.proc.stdin.close()
        except (BrokenPipeError, OSError, ValueError):
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        if self.reader_thread is not None:
            self.reader_thread.join(timeout=2)
        self.proc.stdout.close()

    def complete(self, request, send=None):
        if not isinstance(request, dict):
            fail("expected a JSON object")
        if request.get("model", MODEL) != MODEL:
            fail("unknown model")
        if request.get("n", 1) != 1 or request.get("response_format"):
            fail("expected one completion without response_format")
        stream = request.get("stream", False)
        opts = request.get("stream_options")
        if opts is None:
            opts = {}
        if type(stream) is not bool or not isinstance(opts, dict):
            fail("invalid stream options")
        if type(opts.get("include_usage", False)) is not bool:
            fail("include_usage must be boolean")
        if stream and send is None:
            fail("stream requires an event sink")
        limit = request.get("max_completion_tokens", request.get("max_tokens", self.args.max_tokens))
        if type(limit) is not int or not 1 <= limit <= 16384:
            fail("max_tokens must be an integer in [1,16384]")
        request, agent, layer = agent_request(request, getattr(self.args, "agent", None),
                                              getattr(self.args, "agent_effort", None) or self.args.reasoning_effort)
        policy = Policy(request)
        effort = request.get("reasoning_effort", self.args.reasoning_effort)
        messages = request.get("messages")
        if agent and isinstance(messages, list) and messages:
            messages = agent.apply(messages, policy.tools, {})[0]
            if agent.clock:
                messages = clocked(messages, policy, layer)
        urls = []
        ids = self.format.encode(messages, effort, policy=policy, images=urls, **({"layer": layer} if agent and agent.clock else {}))
        if urls:
            with self.vision_lock:
                if self.vision is None:
                    from glimmer_vision import Vision
                    self.vision = Vision(self.args.model_dir, self.args.vision_device)
            ids, images = self.vision.prepare(ids, urls, self.format.tok)
        if len(ids) + limit + 16 > self.args.capacity:
            fail("prompt and output exceed capacity minus 16 reserved tokens")
        params = {k: request[k] for k in ("temperature", "top_k", "top_p", "min_p", "seed",
                                          "cvec", "cvec_scale", "cvec_start", "cvec_gate", "cvec_deadline")
                  if request.get(k) is not None}
        if "seed" in params and (type(params["seed"]) is not int or
                                 not -(2**63) <= params["seed"] < 2**64):
            fail("seed must be a 64-bit integer")
        feedback = bool(policy.stops)
        reuse = not self.args.no_prompt_cache and bool(request.get("cache_prompt", request.get("prefix_cache", True)))
        params.update(ids=ids, max_tokens=limit, stream=stream or feedback,
                      feedback=feedback, reuse=reuse)
        meta = dict(id="chatcmpl-" + uuid.uuid4().hex, created=int(time.time()), model=MODEL)

        def chunk(delta, finish=None):
            if stream:
                send(dict(**meta, object="chat.completion.chunk",
                          choices=[dict(index=0, delta=delta, finish_reason=finish)]))

        channels = Channels(policy, chunk)
        from tokenizers.decoders import DecodeStream
        decoder = DecodeStream(skip_special_tokens=False)
        if urls:
            params["image_rows"] = sum(h * w for _, _, (h, w) in images)
            with self.vision_lock:
                payload, vision_stats = self.vision.features(images)
            if len(payload) != params["image_rows"] * 6656 * 2:
                raise RuntimeError("unexpected image embedding size")

        if not self.multi_slot:
            with self.stdin_lock:
                self.proc.stdin.write(json.dumps(params, allow_nan=False) + "\n")
                self.proc.stdin.flush()
                row = self.read()
                if "error" in row:
                    fail(row["error"])
                if urls:
                    if row.get("image_bytes") != len(payload):
                        raise RuntimeError("incompatible image protocol")
                    self.proc.stdin.buffer.write(payload)
                    self.proc.stdin.buffer.flush()
                    row = self.read()
                # Always drain the current response on disconnect or malformed output.
                # A subsequent client must never consume the previous turn's IDs.
                try:
                    chunk({"role": "assistant"})
                    while "delta" in row:
                        text = "".join(decoder.step(self.format.tok, i) or "" for i in row["delta"])
                        channels.feed(text)
                        if feedback:
                            self.proc.stdin.write("stop\n" if channels.stopped else "next\n")
                            self.proc.stdin.flush()
                        row = self.read()
                finally:
                    while "delta" in row and self.proc.poll() is None:
                        if feedback:
                            self.proc.stdin.write("stop\n")
                            self.proc.stdin.flush()
                        row = self.read()
        else:
            req_id = self._next_req_id()
            params["req_id"] = req_id
            q = queue.Queue()
            with self.pending_lock:
                if self.reader_eof:
                    raise RuntimeError("runner exited")
                self.pending[req_id] = q
            row = {}
            try:
                with self.stdin_lock:
                    self.proc.stdin.write(json.dumps(params, allow_nan=False) + "\n")
                    self.proc.stdin.flush()
                    if urls:
                        row = self.read(q)
                        if "error" in row:
                            fail(row["error"])
                        if row.get("image_bytes") != len(payload):
                            raise RuntimeError("incompatible image protocol")
                        self.proc.stdin.buffer.write(payload)
                        self.proc.stdin.buffer.flush()
                row = self.read(q)
                if "error" in row:
                    fail(row["error"])
                try:
                    chunk({"role": "assistant"})
                    while "delta" in row:
                        text = "".join(decoder.step(self.format.tok, i) or "" for i in row["delta"])
                        channels.feed(text)
                        if feedback:
                            cmd_str = json.dumps({"req_id": req_id, "cmd": "stop" if channels.stopped else "next"}) + "\n"
                            with self.stdin_lock:
                                self.proc.stdin.write(cmd_str)
                                self.proc.stdin.flush()
                        row = self.read(q)
                finally:
                    if "delta" in row and self.proc.poll() is None:
                        stop_cmd = json.dumps({"req_id": req_id, "cmd": "stop"}) + "\n"
                        try:
                            with self.stdin_lock:
                                self.proc.stdin.write(stop_cmd)
                                self.proc.stdin.flush()
                        except (BrokenPipeError, OSError):
                            pass
                        while "delta" in row and self.proc.poll() is None:
                            if feedback:
                                try:
                                    with self.stdin_lock:
                                        self.proc.stdin.write(stop_cmd)
                                        self.proc.stdin.flush()
                                except (BrokenPipeError, OSError):
                                    break
                            row = self.read(q)
            finally:
                with self.pending_lock:
                    self.pending.pop(req_id, None)

        if "error" in row:
            fail(row["error"])
        output = row.pop("ids")
        if not params["stream"]:
            channels.feed(self.format.tok.decode(output, skip_special_tokens=False))
        message, finish = channels.finish()
        timings = timings_from_row(row, len(ids), len(output))
        usage = dict(prompt_tokens=len(ids), completion_tokens=len(output),
                     total_tokens=len(ids) + len(output),
                     prompt_tokens_details=dict(cached_tokens=timings["cache_n"]))
        if urls:
            timings.update(vision_stats)
        if stream:
            send(dict(**meta, object="chat.completion.chunk",
                      choices=[dict(index=0, delta={}, finish_reason=finish)], timings=timings))
            if opts.get("include_usage"):
                send(dict(**meta, object="chat.completion.chunk", choices=[], usage=usage, timings=timings))
            return
        return dict(**meta, object="chat.completion",
                    choices=[dict(index=0, message=message, finish_reason=finish)],
                    usage=usage, timings=timings)


class Handler(BaseHTTPRequestHandler):
    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            # A client can leave while queued behind another completion.
            self.close_connection = True

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def _route_path(self):
        return self.path.split("?", 1)[0].rstrip("/")

    def _status_info(self):
        runner = getattr(self.server, "runner", None)
        proc = getattr(runner, "proc", None)
        ok = proc is not None and proc.poll() is None
        capacity = getattr(getattr(runner, "args", None), "capacity", None)
        return ok, {
            "status": "ok" if ok else "offline",
            "service": "tundra",
            "model": MODEL,
            "capacity": capacity,
        }

    def _wants_html(self):
        accept = self.headers.get("Accept") or ""
        if not accept:
            return False
        best = {}
        for raw_item in accept.split(","):
            item = raw_item.strip()
            if not item:
                continue
            parts = [p.strip() for p in item.split(";")]
            media = parts[0].lower()
            if "/" not in media:
                continue
            m_type, m_sub = [x.strip() for x in media.split("/", 1)]
            if not m_type or not m_sub:
                continue
            q = 1.0
            valid_q = True
            for param in parts[1:]:
                if "=" not in param:
                    continue
                k, v = param.split("=", 1)
                if k.strip().lower() == "q":
                    try:
                        q = float(v.strip())
                    except ValueError:
                        valid_q = False
                    break
            if not valid_q or not 0.0 <= q <= 1.0:
                continue
            key = (m_type, m_sub)
            prev = best.get(key)
            if prev is None or q > prev:
                best[key] = q

        def quality_for(m_type, m_sub):
            for candidate in ((m_type, m_sub), (m_type, "*"), ("*", "*")):
                if candidate in best:
                    return best[candidate]
            return 0.0

        q_html = quality_for("text", "html")
        q_json = quality_for("application", "json")
        return q_html > 0.0 and q_html > q_json

    def reply(self, status, body):
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def error(self, status, message):
        self.reply(status, {"error": {"message": message, "code": status}})

    def _resolve_get(self):
        path = self._route_path()
        if path == "":
            _, info = self._status_info()
            if self._wants_html():
                data = _status_html(info)
                return (
                    200,
                    [("Content-Type", "text/html; charset=utf-8"), ("Content-Security-Policy", "frame-src 'none'")],
                    data,
                )
            data = json.dumps({**info, "endpoints": dict(ENDPOINTS)}, ensure_ascii=False).encode()
            return 200, [("Content-Type", "application/json")], data
        if path == "/favicon.ico":
            return 204, [], None
        if path in ("/health", "/api/health"):
            ok, info = self._status_info()
            data = json.dumps(info, ensure_ascii=False).encode()
            return (200 if ok else 503), [("Content-Type", "application/json")], data
        if path == "/v1":
            _, info = self._status_info()
            body = {
                "object": "list",
                "status": info["status"],
                "service": "tundra",
                "model": MODEL,
                "endpoints": {
                    "models": "/v1/models",
                    "chat_completions": "/v1/chat/completions",
                    "completions": "/v1/completions",
                    "health": "/health",
                },
                "data": [dict(id=MODEL, object="model", created=0, owned_by="local")],
            }
            return 200, [("Content-Type", "application/json")], json.dumps(body, ensure_ascii=False).encode()
        if path in ("/v1/models", "/models"):
            body = dict(object="list", data=[dict(id=MODEL, object="model", created=0, owned_by="local")])
            return 200, [("Content-Type", "application/json")], json.dumps(body, ensure_ascii=False).encode()
        if path.startswith(("/v1/models/", "/models/")):
            head = "/v1/models/" if path.startswith("/v1/models/") else "/models/"
            asked = unquote(path[len(head):])
            if asked == MODEL:
                body = dict(id=MODEL, object="model", created=0, owned_by="local")
                return 200, [("Content-Type", "application/json")], json.dumps(body, ensure_ascii=False).encode()
            body = {"error": {"message": f"unknown model '{asked}'", "code": 404}}
            return 404, [("Content-Type", "application/json")], json.dumps(body, ensure_ascii=False).encode()
        body = {"error": {"message": "unknown endpoint", "code": 404}}
        return 404, [("Content-Type", "application/json")], json.dumps(body, ensure_ascii=False).encode()

    def _send_resolved(self, *, send_body):
        status, headers, body = self._resolve_get()
        self.send_response(status)
        for name, value in headers:
            self.send_header(name, value)
        if body is not None:
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if send_body and body:
            self.wfile.write(body)

    def do_HEAD(self):
        self._send_resolved(send_body=False)

    def do_GET(self):
        self._send_resolved(send_body=True)

    def do_POST(self):
        path = self._route_path()
        if path not in ("/v1/chat/completions", "/v1/completions"):
            return self.error(404, "unknown endpoint")
        is_text_completion = path == "/v1/completions"
        started = False

        def event(value):
            nonlocal started
            if not started:
                started = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
            if value is not None and is_text_completion and "error" not in value:
                converted = {
                    "id": value["id"].replace("chatcmpl-", "cmpl-", 1),
                    "object": "text_completion",
                    "created": value["created"],
                    "model": value["model"],
                    "choices": [
                        {
                            "index": c["index"],
                            "text": (c.get("delta") or {}).get("content") or "",
                            "logprobs": None,
                            "finish_reason": c.get("finish_reason"),
                        }
                        for c in value.get("choices", [])
                    ],
                }
                if "usage" in value:
                    converted["usage"] = value["usage"]
                if "timings" in value:
                    converted["timings"] = value["timings"]
                value = converted
            data = json.dumps(value) if value is not None else "[DONE]"
            self.wfile.write(("data: " + data + "\n\n").encode())
            self.wfile.flush()

        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 16 << 20:
                fail("expected a nonempty request up to 16 MiB")
            payload = json.loads(self.rfile.read(size))
            if is_text_completion:
                if not isinstance(payload, dict):
                    fail("expected a JSON object")
                if payload.get("echo") not in (None, False):
                    fail("echo is not supported on /v1/completions")
                if payload.get("suffix") not in (None, ""):
                    fail("suffix is not supported on /v1/completions")
                if payload.get("logprobs") is not None:
                    fail("logprobs is not supported on /v1/completions")
                if payload.get("best_of") not in (None, 1):
                    fail("best_of is not supported on /v1/completions")
                for penalty_key in ("frequency_penalty", "presence_penalty"):
                    pval = payload.get(penalty_key)
                    if pval is not None and (isinstance(pval, bool) or not isinstance(pval, (int, float)) or pval != 0):
                        fail(f"{penalty_key} is not supported on /v1/completions")
                lb = payload.get("logit_bias")
                if lb is not None and (not isinstance(lb, dict) or len(lb) > 0):
                    fail("logit_bias is not supported on /v1/completions")
                for bad_key in ("tools", "tool_choice", "functions", "function_call", "parallel_tool_calls"):
                    if payload.get(bad_key) is not None:
                        fail(f"{bad_key} is not supported on /v1/completions; use /v1/chat/completions")
                prompt = payload.get("prompt")
                if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], str):
                    prompt = prompt[0]
                if not isinstance(prompt, str) or not prompt:
                    fail("prompt must be a non-empty string")
                chat_req = {
                    k: v for k, v in payload.items()
                    if k not in ("prompt", "echo", "suffix", "logprobs", "best_of",
                                 "frequency_penalty", "presence_penalty", "logit_bias")
                }
                chat_req["messages"] = [{"role": "user", "content": prompt}]
                result = self.server.runner.complete(chat_req, event)
                if started:
                    return event(None)
                choice = result["choices"][0]
                result = {
                    "id": result["id"].replace("chatcmpl-", "cmpl-", 1),
                    "object": "text_completion",
                    "created": result["created"],
                    "model": result["model"],
                    "choices": [{
                        "index": 0,
                        "text": choice["message"].get("content") or "",
                        "logprobs": None,
                        "finish_reason": choice["finish_reason"],
                    }],
                    "usage": result["usage"],
                    "timings": result["timings"],
                }
            else:
                result = self.server.runner.complete(payload, event)
                if started:
                    return event(None)
        except (ValueError, RecursionError) as exc:
            if started:
                event(dict(error=dict(message=str(exc), code=400)))
                return event(None)
            return self.error(400, str(exc))
        except (RuntimeError, OSError) as exc:
            if started:
                try:
                    event(dict(error=dict(message=str(exc), code=503)))
                    event(None)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                return
            return self.error(503, str(exc))
        self.reply(200, result)


def chat(runner, prompt):
    history = []
    while True:
        try:
            text = prompt if prompt is not None else input("> ")
        except EOFError:
            return
        history.append({"role": "user", "content": text})
        try:
            response = runner.complete({"messages": history})
        except ValueError as exc:
            history.pop()
            if prompt is not None:
                raise
            print(exc, file=sys.stderr)
            continue
        choice = response["choices"][0]
        answer = choice["message"]["content"]
        print(answer, flush=True)
        stats = response["timings"]
        rate = stats.get("predicted_per_second")
        print(f"{response['usage']['completion_tokens']} tokens, "
              f"{rate:.2f} tok/s decode" if rate is not None else "decode rate unknown", end="", file=sys.stderr)
        if stats.get("wall_s") is not None:
            print(f", {stats['wall_s']:.3f} s total", end="", file=sys.stderr)
        print(f", {choice['finish_reason']}", file=sys.stderr)
        if prompt is not None:
            return
        history.append(dict(role="assistant", content=answer))


def default_runner():
    roots = (Path(__file__).parent, Path("build/glimmer/sm86"))
    for name in ("tundra-glimmer-sm86", "strata-glimmer-sm86"):
        for root in roots:
            if (root / name).is_file():
                return root / name
    build = Path(__file__).resolve().parent / "../../../build"
    runners = list(build.glob("ampere-*/glimmer/sm86/tundra-glimmer-sm86"))
    if len(runners) == 1:
        return runners[0].resolve()
    return roots[1] / "tundra-glimmer-sm86"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("chat", "serve"))
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--gguf", type=Path, help="Target GGUF; the tokenizer still comes from --model-dir")
    parser.add_argument("--draft-gguf", type=Path, help="DFlash-2 Q4_K instead of packed-int4-assistant")
    parser.add_argument("--draft-tree", dest="draft_tree",
                        type=lambda s: s.strip().lower(),
                        choices=("pastree", "chain"),
                        help="DFlash-2 speculative draft policy: pastree (pair-scored tree, default) or chain (linear)")
    parser.add_argument("--no-draft", action="store_true", help="GGUF target alone, saves about 2.2 GiB")
    parser.add_argument("--kv-type", "--kv", dest="kv_type",
                        type=lambda s: s.strip().lower(),
                        choices=("auto", "fp16", "f16", "bf16",
                                 "fp8", "fp8_e4m3", "e4m3", "fp8_e4m3fn",
                                 "q8", "int8", "q8_0", "i8",
                                 "q4", "int4", "q4_0", "q4_1", "i4"),
                        help="Global KV cache format (default: auto -> q8 for GGUF, q4 for packed INT4)")
    parser.add_argument("--vram-budget", help="Fit the KV type and prefill width, for example 12G")
    parser.add_argument("--ubatch", type=int, choices=(16, 64, 128, 256, 512),
                        help="Prefill micro-batch width (use 128 for tight VRAM)")
    parser.add_argument("--fast-prefill", action="store_true",
                        help="Enable W4A8/INT8 Tensor Core prefill engine (opt-in)")
    parser.add_argument("--parallel", type=int, default=1,
                        help="Concurrent continuous batching slots (1..64)")
    parser.add_argument("--gpu-embed", action="store_true", help="Keep GGUF token embeddings on each device")
    parser.add_argument("--runner", type=Path, default=default_runner())
    parser.add_argument("--tp", type=int, choices=(1, 2, 3, 4), default=None,
                        help="Tensor parallel degree (1, 2, 3, or 4)")
    parser.add_argument("--gpus", type=int, choices=(1, 2, 3, 4), default=None)
    parser.add_argument("--gpu-ids", dest="gpu_ids", default=None,
                        help="Comma-separated ordered CUDA device IDs (for example 2,1,0)")
    parser.add_argument("--vision-device", choices=("auto", "gpu", "cpu"), default="auto")
    parser.add_argument("--capacity", "--max-context", "--max-ctx", type=int,
                        help="Fixed capacity. By default the runner targets 262144 and can step down to fit")
    parser.add_argument("--no-prompt-cache", action="store_true",
                        help="Disable KV prefix cache reuse between turns")
    parser.add_argument("--prompt-cache", choices=(0, 1), type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--reasoning-effort", choices=(*EFFORTS, "none", "max", "chat", "brainstorm"), default="low",
                        help="chat and brainstorm need --agent-template on; without it none is low and max is xhigh")
    parser.add_argument("--agent-template", choices=("off", "on"), default="off",
                        help="working rules for agents in the system message (terminal/serve/agent_template.py)")
    parser.add_argument("--clock-inject", choices=("off", "on"),
                        help="the UTC time and the step number at the start of the thinking; follows --agent-template")
    parser.add_argument("--cvec", type=Path)
    parser.add_argument("--cvec-scale", type=float)
    parser.add_argument("--cvec-layers")
    parser.add_argument("--cvec-start", type=int)
    parser.add_argument("--cvec-gate", choices=("think", "always"))
    parser.add_argument("--cvec-deadline", type=int)
    parser.add_argument("--lora", action="append", default=[],
                        help="Runtime GGUF LoRA adapter PATH[:SCALE] (repeatable)")
    parser.add_argument("--prompt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18000)
    args = parser.parse_args()
    if not 1 <= args.parallel <= 64:
        parser.error("--parallel must be in 1..64")
    if args.parallel > 1 and args.draft_gguf is not None:
        parser.error("--draft-gguf is not supported with --parallel > 1 (multi-slot paged mode)")
    if args.tp is not None and args.gpus is not None and args.tp != args.gpus:
        parser.error("--tp disagrees with --gpus")
    args.no_prompt_cache = args.no_prompt_cache or not args.prompt_cache
    args.agent, args.agent_effort = None, args.reasoning_effort
    if args.reasoning_effort in ("chat", "brainstorm") and args.agent_template == "off":
        parser.error(f"--reasoning-effort {args.reasoning_effort} is a mode of --agent-template on")
    if args.agent_template == "on" or args.clock_inject == "on":
        args.agent = agent_layer().Settings(args.agent_template == "on", {"on": True, "off": False}.get(args.clock_inject))
    if args.reasoning_effort not in EFFORTS:
        args.reasoning_effort = native_effort(args.reasoning_effort)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    runner = Runner(args)
    try:
        if args.command == "chat":
            chat(runner, args.prompt)
        else:
            server_cls = ThreadingHTTPServer if runner.multi_slot else HTTPServer
            with server_cls((args.host, args.port), Handler) as server:
                server.runner = runner
                print(f"Serving on {server.server_address}", file=sys.stderr, flush=True)
                server.serve_forever()
    finally:
        runner.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
