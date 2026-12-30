#!/usr/bin/env python3
"""Chat with a packed INT4 or GGUF target, image encoder and DFlash-2 assistant."""
import argparse
import importlib.util
import json
import re
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from glimmer_protocol import Channels, Policy, fail, history

MODEL = "muse-glimmer"
EFFORTS = ("low", "medium", "high", "xhigh")
THINK = " to=self<|message|>"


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
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer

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


class Runner:
    def __init__(self, args):
        self.args = args
        self.format = ChatFormat(args.model_dir)
        self.vision = None
        cmd = [str(args.runner.resolve()), str(args.model_dir), "--serve-stdio",
               "--gpus", str(args.gpus)]
        if args.capacity is not None:
            cmd.extend(["--capacity", str(args.capacity)])
        if getattr(args, "gpu_embed", False):
            cmd.append("--gpu-embed")
        if getattr(args, "no_draft", False):
            cmd.append("--no-draft")
        if getattr(args, "no_prompt_cache", False):
            cmd.append("--no-prompt-cache")
        for flag in ("cvec", "cvec_scale", "cvec_layers", "cvec_start", "cvec_gate", "cvec_deadline",
                     "gguf", "draft_gguf", "draft_tree", "kv_type", "k_type", "v_type", "kv_tail", "vram_budget", "ubatch"):
            value = getattr(args, flag, None)
            if value is not None:
                cmd.extend(["--" + flag.replace("_", "-"), str(value)])
        for lora_spec in (getattr(args, "lora", None) or ()):
            cmd.extend(["--lora", str(lora_spec)])
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, bufsize=1)
        try:
            ready = self.read()
            if not ready.get("ready"):
                raise RuntimeError("runner failed to initialize")
            if isinstance(ready.get("capacity"), int) and ready["capacity"] > 0:
                self.args.capacity = ready["capacity"]
            elif self.args.capacity is None:
                raise RuntimeError("runner did not report its capacity")
        except BaseException:
            self.close()
            raise

    def read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("runner exited")
        return json.loads(line)

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write("QUIT\n")
        except BrokenPipeError:
            pass
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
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
            payload, vision_stats = self.vision.features(images)
            if len(payload) != params["image_rows"] * 6656 * 2:
                raise RuntimeError("unexpected image embedding size")
        self.proc.stdin.write(json.dumps(params, allow_nan=False) + "\n")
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
                row = self.read()
        finally:
            while "delta" in row and self.proc.poll() is None:
                if feedback:
                    self.proc.stdin.write("stop\n")
                row = self.read()
        output = row.pop("ids")
        if not params["stream"]:
            channels.feed(self.format.tok.decode(output, skip_special_tokens=False))
        message, finish = channels.finish()
        usage = dict(prompt_tokens=len(ids), completion_tokens=len(output),
                     total_tokens=len(ids) + len(output),
                     prompt_tokens_details=dict(cached_tokens=row["cached_tokens"]))
        row["prefill_ms"] = row["pp_s"] * 1000
        if urls:
            row.update(vision_stats)
        if stream:
            chunk({}, finish)
            if opts.get("include_usage"):
                send(dict(**meta, object="chat.completion.chunk", choices=[], usage=usage, timings=row))
            return
        return dict(**meta, object="chat.completion",
                    choices=[dict(index=0, message=message, finish_reason=finish)],
                    usage=usage, timings=row)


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

    def reply(self, status, body):
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def error(self, status, message):
        self.reply(status, {"error": {"message": message, "code": status}})

    def do_GET(self):
        if self.path == "/health":
            ok = self.server.runner.proc.poll() is None
            self.reply(200 if ok else 503, {"status": "ok" if ok else "offline"})
        elif self.path == "/v1/models":
            self.reply(200, dict(object="list", data=[
                dict(id=MODEL, object="model", created=0, owned_by="local")]))
        else:
            self.error(404, "unknown endpoint")

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.error(404, "unknown endpoint")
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
            data = json.dumps(value) if value is not None else "[DONE]"
            self.wfile.write(("data: " + data + "\n\n").encode())
            self.wfile.flush()

        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 16 << 20:
                fail("expected a nonempty request up to 16 MiB")
            result = self.server.runner.complete(json.loads(self.rfile.read(size)), event)
            if started:
                return event(None)
        except (ValueError, RecursionError) as exc:
            if started:
                event(dict(error=dict(message=str(exc), code=400)))
                return event(None)
            return self.error(400, str(exc))
        except (RuntimeError, OSError) as exc:
            if started:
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
        print(f"{response['usage']['completion_tokens']} tokens, {stats['tok_s']:.2f} tok/s decode, "
              f"{stats['wall_s']:.3f} s total, {choice['finish_reason']}", file=sys.stderr)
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


def kv_format(text):
    return text.strip().lower()


def tail_tokens(text):
    if not re.fullmatch("[0-9]+", text) or int(text) >= 2**31:
        raise argparse.ArgumentTypeError("expected a non-negative 32-bit token count")
    return int(text)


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
                        type=kv_format,
                        choices=("auto", "fp16", "f16", "bf16",
                                 "fp8", "fp8_e4m3", "e4m3", "fp8_e4m3fn",
                                 "q8", "int8", "q8_0", "i8",
                                 "q4", "int4", "q4_0", "q4_1", "i4",
                                 "kvarn2", "kvarn3", "kvarn4", "kvarn5", "kvarn6", "kvarn7", "kvarn8"),
                        help="Global KV cache format (default: auto -> q8 for GGUF, q4 for packed INT4)")
    parser.add_argument("--k-type", "--k", dest="k_type",
                        type=kv_format,
                        choices=("fp16", "f16", "bf16",
                                 "fp8", "fp8_e4m3", "e4m3", "fp8_e4m3fn",
                                 "q8", "int8", "q8_0", "i8",
                                 "q4", "int4", "q4_0", "q4_1", "i4",
                                 "kvarn2", "kvarn3", "kvarn4", "kvarn5", "kvarn6", "kvarn7", "kvarn8"),
                        help="Key KV cache format for asymmetric KVarN pairs")
    parser.add_argument("--v-type", "--v", dest="v_type",
                        type=kv_format,
                        choices=("fp16", "f16", "bf16",
                                 "fp8", "fp8_e4m3", "e4m3", "fp8_e4m3fn",
                                 "q8", "int8", "q8_0", "i8",
                                 "q4", "int4", "q4_0", "q4_1", "i4",
                                 "kvarn2", "kvarn3", "kvarn4", "kvarn5", "kvarn6", "kvarn7", "kvarn8"),
                        help="Value KV cache format for asymmetric KVarN pairs")
    parser.add_argument("--kv-tail", type=tail_tokens, metavar="N")
    parser.add_argument("--vram-budget", help="Fit the KV type and prefill width, for example 12G")
    parser.add_argument("--ubatch", type=int, choices=(16, 64, 128, 256, 512),
                        help="Prefill micro-batch width (use 128 for tight VRAM)")
    parser.add_argument("--gpu-embed", action="store_true", help="Keep GGUF token embeddings on each device")
    parser.add_argument("--runner", type=Path, default=default_runner())
    parser.add_argument("--gpus", type=int, choices=(1, 2, 4), default=1)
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
    if args.kv_tail and args.kv_type in ("fp16", "f16", "bf16") and not (args.k_type or args.v_type):
        parser.error("--kv-tail requires a compressed KV format")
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
            with HTTPServer((args.host, args.port), Handler) as server:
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
