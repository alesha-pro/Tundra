#!/usr/bin/env python3
"""Tundra benchmark and quality harness.

Measures a running server through its HTTP API, the way an app would use it:

  speed        one chat at a time: writing speed for prose and code, with greedy
               and with real sampling, then how fast a fresh long prompt is read
               and how fast the same prompt is read again from the prefix cache
  concurrency  1, 4, 8, 16 and 32 different chats at the same moment

It speaks the OpenAI chat API (/v1/chat/completions) and the Anthropic messages
API (/v1/messages), so the same run can compare several engines. Two or more
targets are measured in mirrored order (A B B A), which cancels slow drift such
as a card that warms up. Every answer is checked for looped repetition, and a
looped answer never contributes a speed.

A second mode needs no server. `tundra_bench.py quality --ref A --cand B`
compares the logit dumps of two builds position by position and can fail on a
quality limit; `tundra_bench.py quality --help` lists its options.

Standard library only. See bench/README.md for the method and the options.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
import platform
import re
import secrets
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

SCHEMA = "tundra-bench/1"
HERE = Path(__file__).resolve().parent

# The prose prompt and the first code prompt are the default prompts of the
# club-3090 bench script, so results line up with numbers published that way.
CASES = {
    "prose": ("Write a detailed 800-word essay explaining transformer attention.", 1000),
    "code": ("Write a Python implementation of quicksort with comments explaining each step.", 800),
    "cpp": ("Write a C++17 class that implements a fixed-capacity ring buffer of integers, with push, pop, "
            "size and iteration, and comments explaining each method.", 800),
}
NOTE = ("Station log {salt}: the river gauge held steady through the quiet season. "
        "Each reading was copied into the ledger by hand before noon. ")
PREFILL_ASK = "Read the notes below, then reply with the single word DONE."
CONC_ASK = "Write a detailed multi-paragraph summary of the notes above."
DEFAULT_RATIO = 1.35  # tokens per word until the server has told us better


# ---------------------------------------------------------------- targets

class Target:
    """One server to measure. `start` and `stop` are optional shell commands for
    engines that cannot share a card and must be swapped between blocks."""

    FIELDS = ("name", "url", "api", "model", "key_env", "start", "stop", "ready_path", "meta")

    def __init__(self, name, url, api="openai", model="auto", key_env="", start="", stop="",
                 ready_path="/v1/models", meta=None):
        if api not in ("openai", "anthropic"):
            raise ValueError("target %s: api must be openai or anthropic" % name)
        self.name, self.url, self.api, self.model = name, url.rstrip("/"), api, model
        self.key_env, self.start, self.stop, self.ready_path = key_env, start, stop, ready_path
        self.meta = dict(meta or {})

    def public(self):
        """What goes into the report. The API key itself is never recorded."""
        return {k: getattr(self, k) for k in self.FIELDS}


def parse_target(spec):
    """name=URL[,api=anthropic][,model=ID][,key_env=VAR][,sha=...][,version=...][,weights=...]"""
    name, sep, rest = spec.partition("=")
    parts = rest.split(",")
    if not sep or not name.strip() or not parts[0].startswith(("http://", "https://")):
        raise ValueError("expected name=http://host:port[,key=value...], got %r" % spec)
    fields, meta = {}, {}
    for item in parts[1:]:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError("target %s: expected key=value, got %r" % (name, item))
        (fields if key in ("api", "model", "key_env") else meta)[key.strip()] = value.strip()
    return Target(name.strip(), parts[0], meta=meta, **fields)


def load_targets(path):
    """A JSON file: {"targets": [{"name": ..., "url": ..., "flags": ..., "config_file": ...}]}.
    Unknown keys are kept as metadata. A readable config_file is embedded in the report."""
    out = []
    for item in json.loads(Path(path).read_text(encoding="utf-8"))["targets"]:
        known = {k: item[k] for k in Target.FIELDS if k in item and k != "meta"}
        meta = dict(item.get("meta") or {}, **{k: v for k, v in item.items() if k not in Target.FIELDS})
        cfg = meta.get("config_file")
        if cfg and Path(cfg).is_file():
            try:
                meta["config"] = json.loads(Path(cfg).read_text(encoding="utf-8"))
            except ValueError:
                meta["config"] = Path(cfg).read_text(encoding="utf-8", errors="replace")[:20000]
        out.append(Target(meta=meta, **known))
    return out


# ---------------------------------------------------------------- one request

def _headers(target):
    head = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    key = os.environ.get(target.key_env, "") if target.key_env else ""
    if target.api == "anthropic":
        head["anthropic-version"] = "2023-06-01"
        if key:
            head["x-api-key"] = key
    elif key:
        head["Authorization"] = "Bearer " + key
    return head


def build_body(target, model, prompt, max_tokens, sampler, thinking="off", extra=None):
    """The request for one user message, in the target's dialect."""
    body = {"model": model, "max_tokens": int(max_tokens), "stream": True,
            "messages": [{"role": "user", "content": prompt}]}
    if target.api == "anthropic":
        body.update({k: v for k, v in sampler.items() if k != "min_p"})
        if thinking != "default":
            body["thinking"] = {"type": "enabled", "budget_tokens": 1024} if thinking == "on" else {"type": "disabled"}
    else:
        body.update(sampler)
        body["stream_options"] = {"include_usage": True}
        if thinking != "default":
            body["chat_template_kwargs"] = {"enable_thinking": thinking == "on"}
    body.update(extra or {})
    return body


def _take_openai(event, res):
    if event.get("error"):
        res["error"] = "stream error: " + json.dumps(event["error"])[:300]
        return False
    usage = event.get("usage")
    if isinstance(usage, dict):
        res["usage_reported"] = True
        res["completion_tokens"] = usage.get("completion_tokens") or res["completion_tokens"]
        res["prompt_tokens"] = usage.get("prompt_tokens") or res["prompt_tokens"]
        details = usage.get("prompt_tokens_details")
        cached = details.get("cached_tokens") if isinstance(details, dict) else usage.get("cached_tokens")
        res["cached_tokens"] = int(cached or 0) or res["cached_tokens"]
    choices = event.get("choices") or []
    if not choices:
        return False
    choice = choices[0]
    res["finish"] = choice.get("finish_reason") or res["finish"]
    delta = choice.get("delta") or {}
    text = delta.get("content") or choice.get("text") or ""
    thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
    res["text"] += text
    res["reasoning"] += thought
    return bool(text or thought)


def _take_anthropic(event, res):
    kind = event.get("type")
    if kind == "error":
        res["error"] = "stream error: " + json.dumps(event.get("error"))[:300]
        return False
    usage = (event.get("message") or {}).get("usage") if kind == "message_start" else event.get("usage")
    if isinstance(usage, dict):
        res["usage_reported"] = True
        if usage.get("output_tokens"):
            res["completion_tokens"] = usage["output_tokens"]
        if usage.get("input_tokens") is not None:
            # Servers split the prompt differently between the three counters.
            # Their sum is the whole prompt in every convention seen so far.
            read = int(usage.get("cache_read_input_tokens") or 0)
            res["prompt_tokens"] = int(usage["input_tokens"]) + read + int(usage.get("cache_creation_input_tokens") or 0)
            res["cached_tokens"] = read
    if kind == "message_delta":
        res["finish"] = (event.get("delta") or {}).get("stop_reason") or res["finish"]
    if kind != "content_block_delta":
        return False
    delta = event.get("delta") or {}
    text, thought = delta.get("text") or "", delta.get("thinking") or ""
    res["text"] += text
    res["reasoning"] += thought
    return bool(text or thought or delta.get("partial_json"))


def stream_request(target, model, prompt, max_tokens, sampler, thinking="off", timeout=1800.0, extra=None,
                   finish=True):
    """Send one streamed request and time it. Never raises: a failure is a result.
    With finish=False the caller runs finish_result later, outside the timed window."""
    path = "/v1/messages" if target.api == "anthropic" else "/v1/chat/completions"
    data = json.dumps(build_body(target, model, prompt, max_tokens, sampler, thinking, extra)).encode("utf-8")
    take = _take_anthropic if target.api == "anthropic" else _take_openai
    res = {"ok": False, "error": None, "wall_s": 0.0, "ttft_s": None, "completion_tokens": 0, "prompt_tokens": 0,
           "cached_tokens": 0, "usage_reported": False, "chunks": 0, "text": "", "reasoning": "", "finish": None}
    start = res["started"] = time.perf_counter()
    try:
        request = urllib.request.Request(target.url + path, data=data, headers=_headers(target), method="POST")
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    event = json.loads(payload)
                except ValueError:
                    continue
                if isinstance(event, dict) and take(event, res):
                    if res["ttft_s"] is None:
                        res["ttft_s"] = time.perf_counter() - start
                    res["chunks"] += 1
                if res["error"] or (isinstance(event, dict) and event.get("type") == "message_stop"):
                    break
    except urllib.error.HTTPError as exc:
        detail = exc.read(400).decode("utf-8", "replace").strip()
        exc.close()
        res["error"] = "HTTP %d: %s" % (exc.code, detail or exc.reason)
        res["http_status"] = exc.code
    except Exception as exc:  # a dropped stream, a timeout, a refused connection
        res["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:200])
    res["wall_s"] = time.perf_counter() - start
    return finish_result(res, max_tokens) if finish else res


def finish_result(res, max_tokens):
    """Derive the speeds of one request from its raw timings and counts."""
    tokens = res["completion_tokens"]
    if not tokens and res["chunks"]:
        tokens = res["completion_tokens"] = res["chunks"]
        res["tokens_estimated"] = True  # the server sent no usage: one chunk is counted as one token
    res["silent"] = res["error"] is None and tokens == 0
    res["ok"] = res["error"] is None and tokens > 0
    ttft = res["ttft_s"] if res["ttft_s"] is not None else res["wall_s"]
    res["ttft_ms"] = ttft * 1000.0
    window = res["wall_s"] - ttft
    res["wall_tps"] = tokens / res["wall_s"] if res["ok"] and res["wall_s"] > 0 else None
    # An answer that arrives in one piece has no writing phase to time.
    res["decode_tps"] = tokens / window if res["ok"] and tokens > 1 and window >= max(0.05 * res["wall_s"], 1e-3) else None
    res["short"] = bool(res["ok"] and tokens < 0.25 * max_tokens)
    loop = detect_loop(res["text"]) or detect_loop(res["reasoning"])
    res["looped"] = loop
    res["text_sha256"] = hashlib.sha256((res["reasoning"] + "\x00" + res["text"]).encode("utf-8")).hexdigest()
    return res


# ---------------------------------------------------------------- loop detector

def _cycle(seq, max_period, min_cover):
    """The longest stretch where seq repeats itself with a fixed period, as
    (repeated items, period), if it holds at least four copies of the unit."""
    best = (0, 0)
    for period in range(1, min(max_period, len(seq) // 4) + 1):
        run = top = 0
        for i in range(period, len(seq)):
            run = run + 1 if seq[i] == seq[i - period] else 0
            top = max(top, run)
        if top >= max(3 * period, min_cover) and top > best[0]:
            best = (top, period)
    return best


def detect_loop(text):
    """Return None for a normal answer, or what repeats in a degenerate one."""
    words = text.split()
    cover, period = _cycle(words, 80, 24)
    if cover:
        return {"kind": "word-cycle", "period": period, "copies": cover // period + 1,
                "sample": " ".join(words[-period:])[:80]}
    chars = re.sub(r"\s+", " ", text)[-4000:]
    cover, period = _cycle(chars, 120, 200)
    if cover:
        return {"kind": "char-cycle", "period": period, "copies": cover // period + 1, "sample": chars[-period:][:80]}
    lines = [line.strip() for line in text.splitlines() if len(line.strip()) >= 16]
    if len(lines) >= 8:
        line, count = Counter(lines).most_common(1)[0]
        if count >= max(4, 0.4 * len(lines)):
            return {"kind": "line-repeat", "period": 1, "copies": count, "sample": line[:80]}
    tail = words[-240:]
    if len(tail) >= 120:
        grams = [tuple(tail[i:i + 3]) for i in range(len(tail) - 2)]
        if len(set(grams)) < 0.3 * len(grams):
            return {"kind": "low-diversity", "period": 0, "copies": 0, "sample": " ".join(tail[-12:])[:80]}
    return None


# ---------------------------------------------------------------- statistics and order

def summarize(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    mean = statistics.fmean(vals)
    spread = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"n": len(vals), "median": statistics.median(vals), "mean": mean, "stdev": spread,
            "cv_pct": 100.0 * spread / mean if mean else 0.0, "min": min(vals), "max": max(vals)}


def percentile(values, q):
    """Nearest rank, the rule the club-3090 concurrency probe uses."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))] if ordered else None


def mirrored_schedule(names, cycles):
    """A B B A for two targets, A B C C B A for three. One target runs one block."""
    if len(names) == 1:
        return [{"block": 0, "cycle": 0, "half": 0, "target": names[0]}]
    order = []
    for cycle in range(cycles):
        for pos, name in enumerate(list(names) + list(reversed(names))):
            order.append({"block": len(order), "cycle": cycle, "half": int(pos >= len(names)), "target": name})
    return order


def paired_deltas(rows, baseline, metric, keys):
    """Compare every target with the baseline inside each mirrored cycle.

    rows are clean measurements. The result maps (keys..., target) to the percent
    change of each cycle, their mean, and whether every cycle agrees on the sign.
    One cycle alone is never called consistent: it cannot tell a change from noise."""
    cells = {}
    for row in rows:
        if row.get(metric) is not None:
            cells.setdefault(tuple(row[k] for k in keys), {}).setdefault(
                (row["cycle"], row["target"]), []).append(row[metric])
    out = []
    for group, by_cell in sorted(cells.items(), key=str):
        for target in sorted({t for _, t in by_cell} - {baseline}):
            deltas = []
            for cycle in sorted({c for c, _ in by_cell}):
                base, other = by_cell.get((cycle, baseline)), by_cell.get((cycle, target))
                if base and other and statistics.fmean(base) > 0:
                    deltas.append(100.0 * (statistics.fmean(other) / statistics.fmean(base) - 1.0))
            if deltas:
                signs = {d > 0 for d in deltas if d != 0}
                out.append(dict(zip(keys, group), target=target, baseline=baseline, metric=metric,
                                cycle_delta_pct=deltas, mean_delta_pct=statistics.fmean(deltas),
                                consistent=len(deltas) > 1 and len(signs) <= 1))
    return out


# ---------------------------------------------------------------- prompts

def note_prompt(head, tail, tokens, salt, ratio):
    """A prompt of about `tokens` tokens that no cache has seen: the salt is in
    the first line and in every sentence."""
    unit = NOTE.format(salt=salt)
    fixed = len((head + tail).split()) + 2
    count = max(1, round((tokens / ratio - fixed) / len(unit.split())))
    return "[%s] %s\n\n%s%s" % (salt, head, unit * count, ("\n" + tail) if tail else "")


def new_salt():
    return secrets.token_hex(4)


# ---------------------------------------------------------------- environment

def _run(cmd, cwd=None):
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=30, cwd=cwd)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def collect_environment(run=_run, root=HERE):
    """Hardware and software of the machine that runs the harness. Run it on the
    machine that holds the cards, or the GPU fields stay empty and say so."""
    env = {"captured_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "os": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
           "cpu": platform.processor() or None, "ram_gib": None, "gpus": [], "driver": None,
           "cuda_driver_api": None, "cuda_toolkit": None, "harness_git_sha": None, "harness_git_dirty": None}
    try:
        info = Path("/proc/meminfo").read_text(encoding="utf-8")
        env["ram_gib"] = round(int(re.search(r"MemTotal:\s+(\d+)", info)[1]) / 1048576, 1)
        env["cpu"] = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text(encoding="utf-8"))[1].strip()
    except (OSError, TypeError):
        pass
    rows = run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader,nounits"])
    for row in (rows or "").splitlines():
        cols = [c.strip() for c in row.split(",")]
        if len(cols) == 4:
            env["gpus"].append({"index": cols[0], "name": cols[1], "memory_total_mib": cols[3]})
            env["driver"] = cols[2]
    if rows is None:
        env["gpu_note"] = "nvidia-smi was not available where the harness ran, so the cards were not captured"
    found = re.search(r"CUDA Version:\s*([\d.]+)", run(["nvidia-smi"]) or "")
    env["cuda_driver_api"] = found[1] if found else None
    found = re.search(r"release ([\d.]+)", run(["nvcc", "--version"]) or "")
    env["cuda_toolkit"] = found[1] if found else None
    sha = run(["git", "rev-parse", "HEAD"], cwd=str(root))
    if sha:
        env["harness_git_sha"] = sha.strip()
        env["harness_git_dirty"] = bool((run(["git", "status", "--porcelain"], cwd=str(root)) or "").strip())
    return env


def fetch_models(target, timeout=10.0):
    """(id, context length) of the models the server lists, or None when it does not answer."""
    try:
        request = urllib.request.Request(target.url + target.ready_path, headers=_headers(target))
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace") or "{}")
    except (OSError, ValueError):
        return None
    items = data.get("data") if isinstance(data, dict) else None
    return [(str(m["id"]), m.get("context_length") or m.get("max_model_len"))
            for m in items if isinstance(m, dict) and m.get("id")] if isinstance(items, list) else []


# ---------------------------------------------------------------- the run

class Arm:
    """Run state of one target: its server process, its model and its token ratio."""

    def __init__(self, target):
        self.target, self.proc, self.model = target, None, target.model
        self.ratio, self.ratio_measured, self.warm = DEFAULT_RATIO, False, False
        self.skip_depths, self.counters, self.models = {}, Counter(), None


class Bench:
    def __init__(self, targets, opts, log=None):
        self.opts, self.arms = opts, {t.name: Arm(t) for t in targets}
        self.names = [t.name for t in targets]
        self.rows, self.flags = [], []
        self.log = log or ((lambda text: None) if opts.quiet else (lambda text: print(text, file=sys.stderr, flush=True)))

    # -- server lifecycle

    def ensure_up(self, arm):
        target = arm.target
        if target.start and arm.proc is None:
            self.log("[%s] starting: %s" % (target.name, target.start))
            Path(self.opts.out).mkdir(parents=True, exist_ok=True)
            group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                     else {"start_new_session": True})
            with open(Path(self.opts.out) / (target.name + "-server.log"), "ab") as sink:
                arm.proc = subprocess.Popen(target.start, shell=True, stdout=sink, stderr=subprocess.STDOUT, **group)
            arm.warm = False
        deadline = time.monotonic() + self.opts.ready_timeout
        while True:
            arm.models = fetch_models(target)
            if arm.models is not None:
                break
            if arm.proc is not None and arm.proc.poll() not in (None, 0):
                raise RuntimeError("%s: the start command exited with %s" % (target.name, arm.proc.returncode))
            if time.monotonic() > deadline or not target.start:
                raise RuntimeError("%s: no answer from %s%s" % (target.name, target.url, target.ready_path))
            time.sleep(1.0)
        if arm.model == "auto":
            if not arm.models:
                raise RuntimeError("%s: the server lists no model, pass model=ID" % target.name)
            arm.model = arm.models[0][0]

    def shut_down(self, arm):
        target = arm.target
        if target.stop:
            subprocess.run(target.stop, shell=True, timeout=300)
        if arm.proc is not None and arm.proc.poll() is None:
            try:
                if os.name == "nt":
                    arm.proc.terminate()
                else:
                    os.killpg(arm.proc.pid, signal.SIGTERM)
                arm.proc.wait(timeout=60)
            except (OSError, subprocess.TimeoutExpired):
                arm.proc.kill()
        if target.start:
            arm.proc = None
            time.sleep(self.opts.switch_pause)

    # -- single requests

    def sampler(self, mode, seed):
        opts = self.opts
        out = {"temperature": 0.0} if mode == "greedy" else {"temperature": opts.temperature, "top_p": opts.top_p}
        if mode == "sampled" and opts.top_k is not None:
            out["top_k"] = opts.top_k
        if mode == "sampled" and opts.min_p is not None:
            out["min_p"] = opts.min_p
        if seed is not None:
            out["seed"] = seed
        return out

    def ask(self, arm, prompt, max_tokens, mode="greedy", seed=None, finish=True):
        return stream_request(arm.target, arm.model, prompt, max_tokens, self.sampler(mode, seed),
                              self.opts.thinking, self.opts.timeout, self.opts.extra_body, finish)

    def record(self, block, kind, res, **fields):
        row = dict(block, kind=kind, **fields)
        row.update({k: v for k, v in res.items() if k not in ("text", "reasoning", "started")})
        row["preview"] = (res["text"] or res["reasoning"])[:160]
        if self.opts.save_text:
            row["text"], row["reasoning"] = res["text"], res["reasoning"]
        self.rows.append(row)
        state = "error: " + res["error"] if res["error"] else "LOOPED" if res["looped"] else "ok"
        self.log("  %-9s %-28s ttft %7.0f ms  %5d tok  %s" % (
            kind, " ".join(str(v) for v in fields.values())[:28], res["ttft_ms"], res["completion_tokens"], state))
        return row

    def warm_up(self, arm):
        """Settle the engine, then learn how many tokens this model spends per word."""
        for i in range(self.opts.warmups):
            name = list(self.opts.cases)[i % len(self.opts.cases)]
            res = self.ask(arm, CASES[name][0], min(CASES[name][1], 256))
            if res["error"]:
                raise RuntimeError("%s: warm-up failed: %s" % (arm.target.name, res["error"]))
        if not arm.ratio_measured and (self.opts.prefill_depths or "concurrency" in self.opts.suites):
            prompt = note_prompt(PREFILL_ASK, "", 2000, new_salt(), DEFAULT_RATIO)
            res = self.ask(arm, prompt, 4)
            if res["usage_reported"] and res["prompt_tokens"]:
                arm.ratio, arm.ratio_measured = res["prompt_tokens"] / len(prompt.split()), True
            else:
                self.flags.append("%s reports no prompt token counts: prompt sizes and reading speeds are "
                                  "estimates" % arm.target.name)
        arm.warm = True

    # -- suites

    def speed(self, arm, block):
        opts = self.opts
        for mode in opts.modes:
            for case in opts.cases:
                prompt, cap = CASES[case]
                for _ in range(opts.block_runs):
                    slot = arm.counters[(case, mode)]
                    arm.counters[(case, mode)] += 1
                    seed = None if opts.seed < 0 else opts.seed + slot
                    res = self.ask(arm, prompt, cap, mode, seed)
                    self.record(block, "decode", res, case=case, mode=mode, slot=slot, seed=seed)
        for depth in opts.prefill_depths:
            for _ in range(opts.prefill_runs):
                if depth in arm.skip_depths:
                    continue
                prompt = note_prompt(PREFILL_ASK, "", depth, new_salt(), arm.ratio)
                res = self.ask(arm, prompt, opts.prefill_max_tokens)
                if res["error"]:
                    # One refusal is enough: a 90K prompt is not sent again to a server that cannot hold it.
                    arm.skip_depths[depth] = res["error"]
                    self.record(block, "prefill", res, depth=depth)
                    continue
                if res["usage_reported"] and res["prompt_tokens"]:
                    arm.ratio = res["prompt_tokens"] / len(prompt.split())
                else:
                    res["prompt_tokens"], res["tokens_estimated"] = round(len(prompt.split()) * arm.ratio), True
                fresh = max(res["prompt_tokens"] - res["cached_tokens"], 0)
                res["pp_tps"] = fresh / (res["ttft_ms"] / 1000.0) if res["ttft_ms"] > 0 else None
                first = self.record(block, "prefill", res, depth=depth)
                if opts.cache_pause:
                    time.sleep(opts.cache_pause)
                again = self.ask(arm, prompt, opts.prefill_max_tokens)
                if not again["usage_reported"]:
                    again["prompt_tokens"] = res["prompt_tokens"]
                again["uncached_ttft_ms"] = first["ttft_ms"]
                self.record(block, "cache", again, depth=depth, pause_s=opts.cache_pause)

    def concurrency(self, arm, block):
        opts = self.opts
        for mode in opts.modes:
            for level in opts.levels:
                for rnd in range(opts.conc_rounds):
                    gate = threading.Barrier(level)
                    prompts = [note_prompt("Notes for chat %d." % i, CONC_ASK, opts.conc_prompt_tokens,
                                           new_salt(), arm.ratio) for i in range(level)]
                    seeds = [None if opts.seed < 0 else opts.seed + 1000 * rnd + i for i in range(level)]

                    def one(i):
                        gate.wait()
                        return self.ask(arm, prompts[i], opts.conc_gen_tokens, mode, seeds[i], finish=False)

                    with concurrent.futures.ThreadPoolExecutor(max_workers=level) as pool:
                        streams = list(pool.map(one, range(level)))
                    # The answers are checked only now, so that the check costs no measured time.
                    wall = max(s["started"] + s["wall_s"] for s in streams) - min(s["started"] for s in streams)
                    streams = [finish_result(s, opts.conc_gen_tokens) for s in streams]
                    self.rows.append(dict(block, kind="concurrency", mode=mode, streams=level, round=rnd,
                                          **concurrency_round(streams, wall)))
                    last = self.rows[-1]
                    self.log("  concurrency %-7s N=%-2d round %d  %8.1f tok/s  errors %d" % (
                        mode, level, rnd, last["aggregate_tps"], last["errors"]))

    def run(self):
        schedule = self.schedule = mirrored_schedule(self.names, self.opts.cycles)
        try:
            for i, block in enumerate(schedule):
                arm = self.arms[block["target"]]
                self.log("block %d/%d: %s (cycle %d)" % (i + 1, len(schedule), arm.target.name, block["cycle"]))
                self.ensure_up(arm)
                if not arm.warm:
                    self.warm_up(arm)
                if "speed" in self.opts.suites:
                    self.speed(arm, block)
                if "concurrency" in self.opts.suites:
                    self.concurrency(arm, block)
                upcoming = schedule[i + 1]["target"] if i + 1 < len(schedule) else None
                if arm.target.start and upcoming != arm.target.name:
                    self.shut_down(arm)
        finally:
            for arm in self.arms.values():
                if arm.proc is not None:
                    self.shut_down(arm)
        return schedule


def concurrency_round(streams, wall):
    """One round of the probe: every token of every answer over the time from the
    first request to the last word, so reading the prompts is part of it."""
    good = [s for s in streams if s["ok"]]
    ttfts = [s["ttft_ms"] for s in good]
    rates = [s["decode_tps"] for s in good if s["decode_tps"]]
    tokens = sum(s["completion_tokens"] for s in streams)
    return {"wall_s": wall, "aggregate_tps": tokens / wall if wall > 0 else 0.0, "total_tokens": tokens,
            "done": len(good), "errors": sum(1 for s in streams if s["error"]),
            "silent": sum(1 for s in streams if s["silent"]), "looped": sum(1 for s in streams if s["looped"]),
            "first_error": next((s["error"] for s in streams if s["error"]), None),
            "per_stream_tps": statistics.median(rates) if rates else None,
            "ttft_p50_ms": percentile(ttfts, 0.5), "ttft_p95_ms": percentile(ttfts, 0.95),
            "mean_out_tokens": statistics.fmean([s["completion_tokens"] for s in good]) if good else 0.0}


# ---------------------------------------------------------------- report

def _clean(rows):
    return [r for r in rows if r.get("ok") and not r.get("looped")]


def _group(rows, keys):
    out = {}
    for row in rows:
        out.setdefault(tuple(row[k] for k in keys), []).append(row)
    return out


def build_summary(rows, names, flags=()):
    """Tables of the report, computed from the raw rows. A looped, failed or
    silent answer is counted and shown, and is left out of every speed."""
    base, flags = names[0], list(flags)
    decode, prefill, cache, conc, parity = [], [], [], [], []
    by_kind = _group(rows, ["kind"])
    for (case, mode, target), group in _group(by_kind.get(("decode",), []), ["case", "mode", "target"]).items():
        good = _clean(group)
        item = {"case": case, "mode": mode, "target": target, "runs": len(group), "clean": len(good),
                "looped": sum(1 for r in group if r["looped"]), "errors": sum(1 for r in group if r["error"]),
                "silent": sum(1 for r in group if r["silent"]), "short": sum(1 for r in good if r["short"]),
                "withheld": not good,
                "decode_tps": summarize(r["decode_tps"] for r in good), "wall_tps": summarize(r["wall_tps"] for r in good),
                "ttft_ms": summarize(r["ttft_ms"] for r in good),
                "tokens": summarize(r["completion_tokens"] for r in good),
                "distinct_outputs": len({r["text_sha256"] for r in good})}
        decode.append(item)
        if item["looped"]:
            flags.append("%s %s %s: %d of %d answers looped and were left out" % (
                target, case, mode, item["looped"], len(group)))
        if item["errors"] or item["silent"]:
            flags.append("%s %s %s: %d failed and %d empty answers" % (
                target, case, mode, item["errors"], item["silent"]))
        if target != base:
            mine = {r["slot"]: r["text_sha256"] for r in good}
            theirs = {r["slot"]: r["text_sha256"] for r in _clean(by_kind.get(("decode",), []))
                      if (r["case"], r["mode"], r["target"]) == (case, mode, base)}
            shared = sorted(set(mine) & set(theirs))
            parity.append({"case": case, "mode": mode, "target": target, "baseline": base, "compared": len(shared),
                           "identical": sum(1 for s in shared if mine[s] == theirs[s])})
    for (depth, target), group in _group(by_kind.get(("prefill",), []), ["depth", "target"]).items():
        good = _clean(group)
        hit = max((r["cached_tokens"] / r["prompt_tokens"] for r in good if r["prompt_tokens"]), default=0.0)
        prefill.append({"depth": depth, "target": target, "runs": len(group), "clean": len(good),
                        "skipped": next((r["error"] for r in group if r["error"]), None), "withheld": not good,
                        "prompt_tokens": summarize(r["prompt_tokens"] for r in good),
                        "estimated": any(r.get("tokens_estimated") for r in good),
                        "ttft_ms": summarize(r["ttft_ms"] for r in good),
                        "pp_tps": summarize(r.get("pp_tps") for r in good), "max_cached_fraction": hit})
        if hit > 0.05:
            flags.append("%s at %d tokens: the fresh prompt was partly served from a cache (%.0f%%)" % (
                target, depth, 100 * hit))
    for (depth, target), group in _group(by_kind.get(("cache",), []), ["depth", "target"]).items():
        good = [r for r in group if r["ok"]]
        fresh = summarize(r["uncached_ttft_ms"] for r in good)
        again = summarize(r["ttft_ms"] for r in good)
        cache.append({"depth": depth, "target": target, "runs": len(group), "clean": len(good),
                      "ttft_ms": again, "uncached_ttft_ms": fresh,
                      "speedup": fresh["median"] / again["median"] if good and again["median"] > 0 else None,
                      "cached_tokens": summarize(r["cached_tokens"] for r in good),
                      "prompt_tokens": summarize(r["prompt_tokens"] for r in good)})
    for (streams, mode, target), group in _group(by_kind.get(("concurrency",), []), ["streams", "mode", "target"]).items():
        good = [r for r in group if not r["looped"] and r["done"]]
        last = good[-1] if good else None
        conc.append({"streams": streams, "mode": mode, "target": target, "rounds": len(group), "clean": len(good),
                     "withheld": not good, "errors": sum(r["errors"] for r in group),
                     "silent": sum(r["silent"] for r in group), "looped": sum(r["looped"] for r in group),
                     "first_error": next((r["first_error"] for r in group if r["first_error"]), None),
                     "last_round": {k: last[k] for k in ("aggregate_tps", "per_stream_tps", "ttft_p50_ms",
                                                         "ttft_p95_ms", "mean_out_tokens")} if last else None,
                     "aggregate_tps": summarize(r["aggregate_tps"] for r in good)})
        if conc[-1]["errors"] or conc[-1]["looped"] or conc[-1]["silent"]:
            flags.append("%s %d chats %s: %d errors, %d empty and %d looped answers" % (
                target, streams, mode, conc[-1]["errors"], conc[-1]["silent"], conc[-1]["looped"]))
    modes = {r["mode"] for r in rows if "mode" in r}
    if modes and modes != {"greedy", "sampled"}:
        flags.append("only %s was measured: a result needs both greedy and real sampling" % ", ".join(sorted(modes)))
    pairs = []
    if len(names) > 1:
        pairs += paired_deltas(_clean(by_kind.get(("decode",), [])), base, "decode_tps", ["case", "mode"])
        pairs += paired_deltas(_clean(by_kind.get(("prefill",), [])), base, "pp_tps", ["depth"])
        pairs += paired_deltas([r for r in by_kind.get(("concurrency",), []) if not r["looped"] and r["done"]],
                               base, "aggregate_tps", ["streams", "mode"])
    return {"baseline": base, "decode": decode, "parity": parity, "prefill": prefill, "cache": cache,
            "concurrency": conc, "pairs": pairs, "flags": flags,
            "dual_temperature": modes == {"greedy", "sampled"} or not modes}


def _num(value, digits=1):
    return "n/a" if value is None else ("%." + str(digits) + "f") % value


def _stat(stats, key="median", digits=1):
    return "n/a" if not stats else _num(stats[key], digits)


def _table(head, rows):
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(" --- " for _ in head) + "|"]
    lines += ["| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in row) + " |" for row in rows]
    return "\n".join(lines)


_PAIR_NAMES = {"decode_tps": "writing, %(case)s, %(mode)s", "pp_tps": "reading, %(depth)s tokens",
               "aggregate_tps": "%(streams)s chats at once, %(mode)s"}


def render_markdown(report):
    """The report as Markdown. Plain ASCII punctuation only."""
    s, env, cfg = report["summary"], report["environment"], report["settings"]
    out = ["# Tundra benchmark report", "", report.get("label") or "No label given.", ""]
    out += ["## Hardware and software", ""]
    gpus = ", ".join("%s (%s MiB)" % (g["name"], g["memory_total_mib"]) for g in env.get("gpus", []))
    out += [_table(["Item", "Value"], [
        ["Cards", gpus or env.get("gpu_note", "not captured")],
        ["Driver", env.get("driver") or "not captured"],
        ["CUDA (driver API / toolkit)", "%s / %s" % (env.get("cuda_driver_api") or "n/a", env.get("cuda_toolkit") or "n/a")],
        ["CPU and RAM", "%s, %s GiB" % (env.get("cpu") or "n/a", env.get("ram_gib") or "n/a")],
        ["System", "%s, Python %s" % (env.get("os"), env.get("python"))],
        ["Harness commit", "%s%s" % (env.get("harness_git_sha") or "n/a", " (modified)" if env.get("harness_git_dirty") else "")],
        ["Measured (UTC)", env.get("captured_utc")]]), ""]
    out += ["## Targets", "", _table(["Name", "API", "Model", "Context", "Commit or version", "Weights", "Flags"], [
        [t["name"], t["api"], t.get("served_model") or t["model"], t.get("served_context") or "not reported",
         t["meta"].get("sha") or t["meta"].get("version") or "not given",
         t["meta"].get("weights") or "not given", t["meta"].get("flags") or t.get("start") or "not given"]
        for t in report["targets"]]), ""]
    order = " ".join(b["target"] for b in report["schedule"])
    out += ["## Method", "",
            "- Order of the measured blocks: %s." % order,
            "- Warm-up answers per target: %d. Measured answers per block and case: %d." % (cfg["warmups"], cfg["block_runs"]),
            "- Greedy: temperature 0. Sampled: temperature %s, top_p %s, top_k %s, min_p %s. Seed: %s." % (
                cfg["temperature"], cfg["top_p"], cfg["top_k"], cfg["min_p"],
                "not sent" if cfg["seed"] < 0 else "%d plus the run number, the same list for every target" % cfg["seed"]),
            "- Thinking: %s. Each speed is the median of the clean answers; the mean and the spread are next to it." % cfg["thinking"],
            "- Writing speed is answer tokens divided by the time after the first token. "
            "Reading speed is fresh prompt tokens divided by the time to the first token.",
            "- An answer with looped repetition, an error or no text is counted, shown, and left out of every speed.", ""]
    if not s["dual_temperature"]:
        out += ["**Incomplete:** this run did not measure both greedy and real sampling.", ""]
    if s["decode"]:
        out += ["## Writing speed, one chat", "", _table(
            ["Case", "Mode", "Target", "Clean / runs", "Tokens", "Writing tok/s (median)", "Mean", "Spread %",
             "With reading tok/s", "First token ms", "Notes"],
            [[d["case"], d["mode"], d["target"], "%d / %d" % (d["clean"], d["runs"]), _stat(d["tokens"], digits=0),
              "withheld" if d["withheld"] else _stat(d["decode_tps"]), _stat(d["decode_tps"], "mean"),
              _stat(d["decode_tps"], "cv_pct"), _stat(d["wall_tps"]), _stat(d["ttft_ms"], digits=0),
              ", ".join(n for n in ("%d looped" % d["looped"] if d["looped"] else "",
                                    "%d failed" % d["errors"] if d["errors"] else "",
                                    "%d short" % d["short"] if d["short"] else "") if n) or "clean"]
             for d in s["decode"]]), ""]
    if s["parity"]:
        out += ["## Same text as the baseline", "",
                "Answers with the same seed are compared as text. This only means something when both targets "
                "serve the same weights. It is not a token-by-token check.", "",
                _table(["Case", "Mode", "Target", "Baseline", "Identical / compared"],
                       [[p["case"], p["mode"], p["target"], p["baseline"], "%d / %d" % (p["identical"], p["compared"])]
                        for p in s["parity"]]), ""]
    if s["prefill"]:
        out += ["## Reading a fresh prompt", "", _table(
            ["Prompt size", "Target", "Clean / runs", "Prompt tokens", "First token ms", "Reading tok/s (median)",
             "Mean", "Notes"],
            [[p["depth"], p["target"], "%d / %d" % (p["clean"], p["runs"]), _stat(p["prompt_tokens"], digits=0),
              _stat(p["ttft_ms"], digits=0), "not measured" if p["withheld"] else _stat(p["pp_tps"], digits=0),
              _stat(p["pp_tps"], "mean", 0),
              ("refused: " + p["skipped"][:60]) if p["skipped"] else "token counts estimated" if p["estimated"] else "clean"]
             for p in s["prefill"]]), ""]
    if s["cache"]:
        out += ["## Reading the same prompt again (prefix cache)", "", _table(
            ["Prompt size", "Target", "Clean / runs", "First token ms, fresh", "First token ms, again", "Times faster",
             "Tokens reused"],
            [[c["depth"], c["target"], "%d / %d" % (c["clean"], c["runs"]), _stat(c["uncached_ttft_ms"], digits=0),
              _stat(c["ttft_ms"], digits=0), _num(c["speedup"]),
              _stat(c["cached_tokens"], digits=0) if c["cached_tokens"] and c["cached_tokens"]["median"] else "not reported"]
             for c in s["cache"]]), ""]
    if s["concurrency"]:
        out += ["## Several chats at once", "",
                "All tokens of all answers divided by the time from the first request to the last word. "
                "The table shows the last clean round.", "", _table(
                    ["Chats", "Mode", "Target", "Clean / rounds", "Together tok/s", "Each chat tok/s", "First token p50 ms",
                     "First token p95 ms", "Tokens per answer", "Errors"],
                    [[c["streams"], c["mode"], c["target"], "%d / %d" % (c["clean"], c["rounds"])]
                     + (["withheld"] + ["n/a"] * 4 if c["withheld"] else [
                         _num(c["last_round"]["aggregate_tps"]), _num(c["last_round"]["per_stream_tps"]),
                         _num(c["last_round"]["ttft_p50_ms"], 0), _num(c["last_round"]["ttft_p95_ms"], 0),
                         _num(c["last_round"]["mean_out_tokens"], 0)])
                     + ["%d errors, %d empty, %d looped" % (c["errors"], c["silent"], c["looped"])]
                     for c in s["concurrency"]]), ""]
    if s["pairs"]:
        out += ["## Paired comparison with %s" % s["baseline"], "",
                "Each cycle compares the two visits of a target with the two visits of the baseline. "
"A difference counts only when at least two cycles agree on its direction and it is larger than "
                "the spread of the runs.", "", _table(
                    ["What", "Target", "Change per cycle %", "Mean change %", "Every cycle agrees"],
                    [[_PAIR_NAMES[p["metric"]] % {k: p.get(k) for k in ("case", "depth", "streams", "mode")},
                      p["target"], ", ".join("%+.1f" % d for d in p["cycle_delta_pct"]), "%+.1f" % p["mean_delta_pct"],
                      "yes" if p["consistent"] else "no" if len(p["cycle_delta_pct"]) > 1 else "one cycle is not enough"]
                     for p in s["pairs"]]), ""]
    out += ["## Warnings", ""] + (["- " + f for f in s["flags"]] or ["None."]) + [""]
    return "\n".join(out)


def build_report(bench, schedule, env, label=""):
    opts = bench.opts
    settings = {k: getattr(opts, k) for k in (
        "suites", "cases", "modes", "temperature", "top_p", "top_k", "min_p", "seed", "thinking", "warmups", "cycles",
        "block_runs", "prefill_depths", "prefill_runs", "prefill_max_tokens", "cache_pause", "levels",
        "conc_prompt_tokens", "conc_gen_tokens", "conc_rounds", "timeout", "extra_body")}
    targets = []
    for name in bench.names:
        arm = bench.arms[name]
        targets.append(dict(arm.target.public(), served_model=arm.model,
                            served_context=dict(arm.models or []).get(arm.model),
                            tokens_per_word=round(arm.ratio, 4), refused_depths=arm.skip_depths))
    return {"schema": SCHEMA, "label": label, "argv": sys.argv[1:], "environment": env, "settings": settings,
            "targets": targets, "schedule": schedule, "rows": bench.rows,
            "summary": build_summary(bench.rows, bench.names, bench.flags)}


# ---------------------------------------------------------------- command line

def _ints(text):
    return [int(x) for x in text.split(",") if x.strip()]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", action="append", default=[], metavar="NAME=URL[,key=value]",
                    help="a server to measure; repeat for an A B B A comparison, the first is the baseline")
    ap.add_argument("--targets-file", help="JSON file with targets, their flags and start and stop commands")
    ap.add_argument("--suite", choices=("speed", "concurrency", "all"), default="speed")
    ap.add_argument("--cases", default="prose,code,cpp", help="writing cases: " + ", ".join(CASES))
    ap.add_argument("--modes", default="greedy,sampled", help="greedy, sampled or both (both is the rule)")
    ap.add_argument("--temperature", type=float, default=0.7, help="sampled runs; use the model's recommended value")
    ap.add_argument("--top-p", type=float, default=0.95, help="sampled runs; use the model's recommended value")
    ap.add_argument("--top-k", type=int, default=20, help="sampled runs; -1 sends none")
    ap.add_argument("--min-p", type=float, default=None, help="sampled runs, OpenAI dialect only")
    ap.add_argument("--seed", type=int, default=42, help="base seed, run number is added; negative sends none")
    ap.add_argument("--thinking", choices=("off", "on", "default"), default="off")
    ap.add_argument("--warmups", type=int, default=3)
    ap.add_argument("--runs", type=int, default=5, help="measured answers per case with one target")
    ap.add_argument("--cycles", type=int, default=3, help="mirrored cycles with two or more targets")
    ap.add_argument("--block-runs", type=int, default=1, help="measured answers per case and block when comparing")
    ap.add_argument("--prefill-depths", default="2000,10000,32000,90000", help="prompt sizes in tokens; empty skips")
    ap.add_argument("--prefill-runs", type=int, default=1, help="fresh prompts per size and block")
    ap.add_argument("--prefill-max-tokens", type=int, default=16)
    ap.add_argument("--cache-pause", type=float, default=0.0, help="seconds to wait before the cached read")
    ap.add_argument("--concurrency", default="1,4,8,16,32", help="numbers of chats at once")
    ap.add_argument("--conc-prompt-tokens", type=int, default=256)
    ap.add_argument("--conc-gen-tokens", type=int, default=256)
    ap.add_argument("--conc-rounds", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=1800.0, help="seconds for one request")
    ap.add_argument("--ready-timeout", type=float, default=900.0, help="seconds to wait for a started server")
    ap.add_argument("--switch-pause", type=float, default=5.0, help="seconds to wait after a server was stopped")
    ap.add_argument("--extra-body", type=json.loads, default=None, help="JSON object merged into every request")
    ap.add_argument("--save-text", action="store_true", help="keep every answer in the JSON report")
    ap.add_argument("--label", default="", help="one line for the head of the report")
    ap.add_argument("--quiet", action="store_true", help="do not print a line per request")
    ap.add_argument("--out", default=str(HERE / "results" / time.strftime("%Y%m%d-%H%M%S")))
    ap.add_argument("--render", metavar="REPORT.JSON", help="write the Markdown of an existing report and exit")
    opts = ap.parse_args(argv)
    opts.suites = ["speed", "concurrency"] if opts.suite == "all" else [opts.suite]
    opts.cases = [c for c in opts.cases.split(",") if c]
    opts.modes = [m for m in opts.modes.split(",") if m]
    opts.prefill_depths, opts.levels = _ints(opts.prefill_depths), _ints(opts.concurrency)
    opts.top_k = None if opts.top_k is not None and opts.top_k < 0 else opts.top_k
    if set(opts.cases) - set(CASES) or set(opts.modes) - {"greedy", "sampled"} or not opts.cases or not opts.modes:
        ap.error("unknown case or mode")
    if "sampled" in opts.modes and opts.temperature <= 0:
        ap.error("sampled runs need a temperature above 0")
    return opts


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["quality"]:  # compare two logit dumps: no server is measured
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        import quality_metrics
        return quality_metrics.main(argv[1:], prog="tundra_bench.py quality")
    opts = parse_args(argv)
    if opts.render:
        report = json.loads(Path(opts.render).read_text(encoding="utf-8"))
        Path(opts.render).with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
        return 0
    try:
        targets = [parse_target(spec) for spec in opts.target]
        targets += load_targets(opts.targets_file) if opts.targets_file else []
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    if not targets or len({t.name for t in targets}) != len(targets):
        print("error: give at least one --target, each with its own name", file=sys.stderr)
        return 2
    if len(targets) == 1:
        opts.block_runs = opts.runs
    bench = Bench(targets, opts)
    env = collect_environment()
    stopped = None
    try:
        bench.run()
    except RuntimeError as exc:
        stopped = str(exc)
        print("error: %s" % exc, file=sys.stderr)
        if not bench.rows:
            return 2
        # What was measured before the stop is kept, with the reason on top of the warnings.
        bench.flags.insert(0, "the run stopped early: %s" % stopped)
    report = build_report(bench, bench.schedule, env, opts.label)
    out = Path(opts.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "report.md").write_text(render_markdown(report), encoding="utf-8")
    bench.log("report: %s" % (out / "report.md"))
    for flag in report["summary"]["flags"]:
        bench.log("warning: %s" % flag)
    return 2 if stopped else 1 if report["summary"]["flags"] else 0


if __name__ == "__main__":
    sys.exit(main())
