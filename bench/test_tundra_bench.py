"""Tests of bench/tundra_bench.py against a local mock server. No GPU, no network.

    python3 -m unittest discover -s bench
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import socket
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tundra_bench as tb  # noqa: E402

CODE = '''def quicksort(items):
    """Sort a list with the quicksort algorithm."""
    # A list of zero or one items is already sorted.
    if len(items) <= 1:
        return items
    # Pick the middle item as the pivot.
    pivot = items[len(items) // 2]
    # Split the rest into smaller, equal and larger items.
    left = [x for x in items if x < pivot]
    middle = [x for x in items if x == pivot]
    right = [x for x in items if x > pivot]
    # Sort both sides and join the three parts.
    return quicksort(left) + middle + quicksort(right)

class RingBuffer {
public:
    explicit RingBuffer(std::size_t capacity) : data_(capacity), head_(0), size_(0) {}
    // Add a value, dropping the oldest one when the buffer is full.
    void push(int value) { data_[(head_ + size_) % data_.size()] = value; if (size_ < data_.size()) ++size_; }
    // Remove and return the oldest value.
    int pop() { int value = data_[head_]; head_ = (head_ + 1) % data_.size(); --size_; return value; }
    std::size_t size() const { return size_; }
private:
    std::vector<int> data_;
    std::size_t head_, size_;
};
'''


class Mock(ThreadingHTTPServer):
    """An OpenAI and Anthropic style server whose timing follows simple rules:
    the first token waits for the prompt tokens it has not seen, then tokens come
    at a fixed pace. A prompt seen before is read from a pretend prefix cache."""

    daemon_threads = True
    request_queue_size = 128  # 32 chats connect at the same moment

    def __init__(self, token_delay=0.002, tokens=24, behave="normal", limit=10 ** 9, port=0, background=True):
        super().__init__(("127.0.0.1", port), Handler)
        self.token_delay, self.tokens, self.behave, self.limit = token_delay, tokens, behave, limit
        self.seen, self.requests, self.lock = set(), [], threading.Lock()
        self.active = self.peak = 0
        if background:
            threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self):
        return "http://127.0.0.1:%d" % self.server_address[1]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        body = json.dumps({"object": "list", "data": [{"id": "mock-model", "context_length": 262144}]}).encode()
        self.send_response(200 if self.path == "/v1/models" else 404)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def send(self, obj, event=None):
        head = ("event: %s\n" % event) if event else ""
        self.wfile.write((head + "data: " + (obj if isinstance(obj, str) else json.dumps(obj)) + "\n\n").encode())
        self.wfile.flush()

    def do_POST(self):
        srv = self.server
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = req["messages"][0]["content"]
        ptoks = int(len(prompt.split()) * 1.5)
        with srv.lock:
            srv.requests.append({"path": self.path, "body": req, "headers": {k.lower(): v for k, v in self.headers.items()}})
            key = hashlib.sha256(prompt.encode()).hexdigest()
            cached = ptoks - 1 if key in srv.seen else 0
            srv.seen.add(key)
            srv.active += 1
            srv.peak = max(srv.peak, srv.active)
        try:
            if srv.behave == "error" or ptoks > srv.limit:
                body = json.dumps({"error": {"message": "prompt of %d tokens does not fit" % ptoks}}).encode()
                self.send_response(400)
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            count = 0 if srv.behave == "silent" else min(srv.tokens, req["max_tokens"])
            words = ["again and"] * count if srv.behave == "loop" else ["w%d-%s" % (i, key[:4]) for i in range(count)]
            time.sleep(0.01 + (ptoks - cached) * 2e-5)
            (self.anthropic if self.path == "/v1/messages" else self.openai)(srv, words, ptoks, cached)
        finally:
            with srv.lock:
                srv.active -= 1

    def openai(self, srv, words, ptoks, cached):
        for word in words:
            self.send({"choices": [{"index": 0, "delta": {"content": word + " "}, "finish_reason": None}]})
            time.sleep(srv.token_delay)
        self.send({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        if srv.behave != "no_usage":
            self.send({"choices": [], "usage": {"prompt_tokens": ptoks, "completion_tokens": len(words),
                                                "prompt_tokens_details": {"cached_tokens": cached}}})
        self.send("[DONE]")

    def anthropic(self, srv, words, ptoks, cached):
        self.send({"type": "message_start", "message": {"usage": {"input_tokens": ptoks, "output_tokens": 0}}},
                  "message_start")
        self.send({"type": "ping"}, "ping")
        self.send({"type": "content_block_delta", "index": 0,
                   "delta": {"type": "thinking_delta", "thinking": "plan "}}, "content_block_delta")
        for word in words:
            self.send({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": word + " "}},
                      "content_block_delta")
            time.sleep(srv.token_delay)
        self.send({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                   "usage": {"input_tokens": 1, "cache_creation_input_tokens": ptoks - cached - 1,
                             "cache_read_input_tokens": cached, "output_tokens": len(words)}}, "message_delta")
        self.send({"type": "message_stop"}, "message_stop")


def run_main(*args):
    out = tempfile.mkdtemp(prefix="tundra-bench-test-")
    code = tb.main([*args, "--out", out, "--warmups", "1", "--switch-pause", "0", "--quiet"])
    report = json.loads((Path(out) / "report.json").read_text(encoding="utf-8"))
    return code, report, (Path(out) / "report.md").read_text(encoding="utf-8")


class Requests(unittest.TestCase):
    def test_openai_stream(self):
        srv = Mock()
        os.environ["TB_TEST_KEY"] = "secret"
        target = tb.parse_target("a=%s,key_env=TB_TEST_KEY,sha=abc123" % srv.url)
        sampler = {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 7}
        res = tb.stream_request(target, "mock-model", "one two three four", 100, sampler)
        self.assertTrue(res["ok"], res)
        self.assertEqual((res["completion_tokens"], res["prompt_tokens"], res["cached_tokens"]), (24, 6, 0))
        self.assertEqual(len(res["text"].split()), 24)
        self.assertLess(res["ttft_ms"], res["wall_s"] * 1000)
        self.assertAlmostEqual(res["decode_tps"], 24 / (res["wall_s"] - res["ttft_ms"] / 1000), places=6)
        self.assertGreater(res["decode_tps"], res["wall_tps"])
        self.assertIsNone(res["looped"])
        sent = srv.requests[0]
        self.assertEqual(sent["path"], "/v1/chat/completions")
        self.assertEqual(sent["headers"]["authorization"], "Bearer secret")
        self.assertEqual(sent["body"]["stream_options"], {"include_usage": True})
        self.assertEqual(sent["body"]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual({k: sent["body"][k] for k in sampler}, sampler)
        self.assertEqual(target.meta, {"sha": "abc123"})
        self.assertNotIn("secret", json.dumps(target.public()))

    def test_anthropic_stream(self):
        srv = Mock()
        os.environ["TB_TEST_KEY"] = "secret"
        target = tb.parse_target("b=%s,api=anthropic,key_env=TB_TEST_KEY" % srv.url)
        sampler = {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 7}
        first = tb.stream_request(target, "mock-model", "one two three four", 100, sampler)
        again = tb.stream_request(target, "mock-model", "one two three four", 100, sampler)
        self.assertTrue(first["ok"], first)
        self.assertEqual((first["completion_tokens"], first["prompt_tokens"], first["cached_tokens"]), (24, 6, 0))
        self.assertEqual((again["prompt_tokens"], again["cached_tokens"]), (6, 5))
        self.assertEqual((first["reasoning"], first["finish"]), ("plan ", "end_turn"))
        self.assertEqual(first["chunks"], 25)  # the thinking piece starts the clock, as text would
        sent = srv.requests[0]
        self.assertEqual(sent["path"], "/v1/messages")
        self.assertEqual(sent["headers"]["x-api-key"], "secret")
        self.assertEqual(sent["headers"]["anthropic-version"], "2023-06-01")
        self.assertEqual(sent["body"]["thinking"], {"type": "disabled"})
        self.assertNotIn("min_p", sent["body"])
        self.assertNotIn("stream_options", sent["body"])
        self.assertEqual(sent["body"]["seed"], 7)

    def test_failures_are_results(self):
        target = tb.Target("a", Mock(behave="error").url)
        res = tb.stream_request(target, "m", "hello", 10, {})
        self.assertFalse(res["ok"])
        self.assertEqual(res["http_status"], 400)
        self.assertIn("does not fit", res["error"])
        res = tb.stream_request(tb.Target("a", Mock(behave="silent").url), "m", "hello", 10, {})
        self.assertTrue(res["silent"] and not res["ok"] and res["decode_tps"] is None)
        res = tb.stream_request(tb.Target("a", Mock(behave="no_usage").url), "m", "hello", 10, {})
        self.assertTrue(res["ok"] and res["tokens_estimated"])
        self.assertEqual(res["completion_tokens"], 10)
        dead = socket.socket()
        dead.bind(("127.0.0.1", 0))
        res = tb.stream_request(tb.Target("a", "http://127.0.0.1:%d" % dead.getsockname()[1]), "m", "hi", 10, {}, timeout=0.5)
        dead.close()
        self.assertFalse(res["ok"])
        self.assertIsNotNone(res["error"])

    def test_one_piece_answer_has_no_writing_speed(self):
        res = dict(error=None, wall_s=1.0, ttft_s=0.99, completion_tokens=500, chunks=1, text="x", reasoning="")
        self.assertIsNone(tb.finish_result(res, 1000)["decode_tps"])
        self.assertEqual(res["wall_tps"], 500.0)


class Loops(unittest.TestCase):
    def test_normal_answers_pass(self):
        rng = random.Random(1)
        vocab = ["word%d" % i for i in range(400)]
        essay = " ".join(rng.choice(vocab) for _ in range(900))
        table = "| a | b | c |\n| --- | --- | --- |\n" + "".join("| %d | %d | %d |\n" % (i, i * i, i + 7) for i in range(30))
        for text in ("", "DONE", essay, CODE, CODE + "\n" + essay, table, "=" * 100 + "\n" + essay):
            self.assertIsNone(tb.detect_loop(text), text[:60])

    def test_loops_are_found(self):
        rng = random.Random(2)
        intro = " ".join("word%d" % rng.randrange(400) for _ in range(300))
        cases = {
            "word-cycle": intro + " and then the model said it again" * 6,
            "char-cycle": intro + " " + "ha" * 150,
            "line-repeat": "\n".join("%s\nprint(result_of_the_sort)" % "x%d = %d" % (i, i) for i in range(12)),
            "low-diversity": " ".join(rng.choice(["yes", "no", "maybe"]) for _ in range(200)),
        }
        for kind, text in cases.items():
            found = tb.detect_loop(text)
            self.assertIsNotNone(found, kind)
            self.assertEqual(found["kind"], kind)
        self.assertEqual(tb.detect_loop("the cat sat. " * 30)["period"], 3)
        self.assertGreaterEqual(tb.detect_loop("the cat sat. " * 30)["copies"], 29)
        # A loop in the middle counts too, and so does one in the thinking text.
        self.assertIsNotNone(tb.detect_loop(intro + " same again" * 20 + " " + intro))
        res = dict(error=None, wall_s=1.0, ttft_s=0.1, completion_tokens=90, chunks=90, text="fine", reasoning="hm " * 90)
        self.assertEqual(tb.finish_result(res, 100)["looped"]["kind"], "word-cycle")


class Order(unittest.TestCase):
    def test_mirrored_schedule(self):
        def order(names, cycles):
            return "".join(b["target"] for b in tb.mirrored_schedule(names, cycles))
        self.assertEqual(order(["a", "b"], 2), "abbaabba")
        self.assertEqual(order(["a", "b", "c"], 1), "abccba")
        self.assertEqual(order(["a"], 3), "a")
        blocks = tb.mirrored_schedule(["a", "b"], 2)
        self.assertEqual([b["cycle"] for b in blocks], [0, 0, 0, 0, 1, 1, 1, 1])
        self.assertEqual([b["half"] for b in blocks], [0, 0, 1, 1] * 2)
        # Each target sits at the same mean position, so a steady drift cancels.
        for name in "ab":
            spots = [b["block"] % 4 for b in blocks if b["target"] == name]
            self.assertEqual(sum(spots) / len(spots), 1.5)

    def test_paired_deltas(self):
        def row(cycle, target, value, case="prose"):
            return {"cycle": cycle, "target": target, "case": case, "mode": "greedy", "decode_tps": value}
        rows = [row(0, "a", 100), row(0, "b", 108), row(0, "b", 112), row(0, "a", 100),
                row(1, "a", 100), row(1, "b", 120), row(1, "b", 120), row(1, "a", 100),
                row(0, "a", 100, "code"), row(0, "b", 110, "code"), row(1, "a", 100, "code"), row(1, "b", 95, "code"),
                row(0, "a", None), row(2, "b", 500)]
        pairs = {p["case"]: p for p in tb.paired_deltas(rows, "a", "decode_tps", ["case", "mode"])}
        self.assertEqual([round(d, 6) for d in pairs["prose"]["cycle_delta_pct"]], [10.0, 20.0])
        self.assertAlmostEqual(pairs["prose"]["mean_delta_pct"], 15.0)
        self.assertTrue(pairs["prose"]["consistent"])
        self.assertFalse(pairs["code"]["consistent"])  # one cycle up, one down: no claim
        # A linear drift over the four blocks of a cycle does not show as a difference.
        drift = [row(0, t, 100 + 3 * i) for i, t in enumerate("abba")]
        only = tb.paired_deltas(drift, "a", "decode_tps", ["case", "mode"])[0]
        self.assertAlmostEqual(only["mean_delta_pct"], 0.0)
        self.assertFalse(only["consistent"])  # one cycle cannot tell a change from noise


class Probe(unittest.TestCase):
    def test_round_aggregation(self):
        def stream(tokens, ttft, tps, error=None, looped=None):
            return {"ok": error is None and tokens > 0, "error": error, "silent": error is None and tokens == 0,
                    "looped": looped, "completion_tokens": tokens, "ttft_ms": ttft, "decode_tps": tps}
        streams = [stream(256, 100.0 * (i + 1), 50.0 + i) for i in range(20)]
        streams += [stream(0, 0, None, error="HTTP 503"), stream(0, 5.0, None), stream(256, 50.0, 10.0, looped={"kind": "x"})]
        got = tb.concurrency_round(streams, 4.0)
        self.assertEqual(got["total_tokens"], 21 * 256)
        self.assertAlmostEqual(got["aggregate_tps"], 21 * 256 / 4.0)
        self.assertEqual((got["done"], got["errors"], got["silent"], got["looped"]), (21, 1, 1, 1))
        self.assertEqual(got["first_error"], "HTTP 503")
        ttfts = sorted([100.0 * (i + 1) for i in range(20)] + [50.0])
        self.assertEqual(got["ttft_p50_ms"], ttfts[10])
        self.assertEqual(got["ttft_p95_ms"], ttfts[19])
        self.assertEqual(got["per_stream_tps"], 59.0)
        self.assertEqual(tb.percentile([], 0.5), None)
        self.assertEqual(tb.percentile([3, 1, 2], 0.95), 3)

    def test_chats_start_together_with_different_prompts(self):
        srv = Mock(token_delay=0.004)
        code, report, _ = run_main("--target", "a=" + srv.url, "--suite", "concurrency", "--concurrency", "1,4,8",
                                   "--conc-rounds", "2", "--conc-prompt-tokens", "120", "--conc-gen-tokens", "16")
        self.assertEqual(code, 0, report["summary"]["flags"])
        self.assertEqual(srv.peak, 8)
        prompts = [r["body"]["messages"][0]["content"] for r in srv.requests if r["body"]["max_tokens"] == 16]
        self.assertEqual(len(prompts), 2 * 2 * (1 + 4 + 8))
        self.assertEqual(len(set(prompts)), len(prompts))
        sizes = [int(len(p.split()) * 1.5) for p in prompts]
        self.assertTrue(all(100 <= s <= 140 for s in sizes), sizes)
        rows = {(c["streams"], c["mode"]): c for c in report["summary"]["concurrency"]}
        self.assertEqual(set(rows), {(n, m) for n in (1, 4, 8) for m in ("greedy", "sampled")})
        for (level, _), item in rows.items():
            self.assertEqual((item["rounds"], item["clean"], item["errors"]), (2, 2, 0))
            self.assertEqual(item["last_round"]["mean_out_tokens"], 16)
            self.assertLessEqual(item["last_round"]["ttft_p50_ms"], item["last_round"]["ttft_p95_ms"])
        # Eight chats at once write more together than one alone.
        self.assertGreater(rows[(8, "greedy")]["last_round"]["aggregate_tps"],
                           2 * rows[(1, "greedy")]["last_round"]["aggregate_tps"])
        raw = [r for r in report["rows"] if r["kind"] == "concurrency" and r["streams"] == 8]
        self.assertTrue(all(abs(r["aggregate_tps"] - r["total_tokens"] / r["wall_s"]) < 1e-6 for r in raw))


class EndToEnd(unittest.TestCase):
    def test_two_engines_two_dialects(self):
        fast, slow = Mock(token_delay=0.001), Mock(token_delay=0.005)
        code, report, text = run_main(
            "--target", "fast=%s,sha=1111111,weights=IQ3_XXS" % fast.url, "--target", "slow=%s,api=anthropic" % slow.url,
            "--suite", "all", "--cycles", "2", "--cases", "prose,code", "--prefill-depths", "600,3000",
            "--concurrency", "2", "--conc-rounds", "1", "--conc-gen-tokens", "12", "--prefill-max-tokens", "3",
            "--label", "mock run")
        s = report["summary"]
        self.assertEqual(code, 0, s["flags"])
        self.assertEqual("".join(b["target"][0] for b in report["schedule"]), "fssffssf")
        self.assertEqual(report["schema"], "tundra-bench/1")
        self.assertTrue(s["dual_temperature"])
        decode = {(d["case"], d["mode"], d["target"]): d for d in s["decode"]}
        self.assertEqual(len(decode), 2 * 2 * 2)
        for item in decode.values():
            self.assertEqual((item["runs"], item["clean"], item["looped"], item["withheld"]), (4, 4, 0, False))
            self.assertEqual(item["tokens"]["median"], 24)
            for key in ("median", "mean", "stdev", "cv_pct", "min", "max"):
                self.assertIn(key, item["decode_tps"])
        # Seeds: the same list for both targets and both modes, a new seed for every run.
        seeds = {}
        for row in report["rows"]:
            if row["kind"] == "decode":
                seeds.setdefault((row["target"], row["case"], row["mode"]), []).append(row["seed"])
        self.assertTrue(all(v == [42, 43, 44, 45] for v in seeds.values()), seeds)
        sent = [r["body"] for r in fast.requests if r["body"]["max_tokens"] == 1000]
        self.assertEqual({b["temperature"] for b in sent}, {0.0, 0.7})
        self.assertTrue(all("top_p" not in b for b in sent if b["temperature"] == 0.0))
        self.assertTrue(all((b["top_p"], b["top_k"]) == (0.95, 20) for b in sent if b["temperature"] == 0.7))
        # The slower engine loses in every cycle, for writing and for chats at once.
        pairs = [p for p in s["pairs"] if p["metric"] in ("decode_tps", "aggregate_tps")]
        self.assertEqual(len(pairs), 4 + 2)
        for pair in pairs:
            self.assertEqual((pair["baseline"], pair["target"], len(pair["cycle_delta_pct"])), ("fast", "slow", 2))
            self.assertTrue(pair["consistent"] and pair["mean_delta_pct"] < -20, pair)
        # Reading: every fresh prompt is new to the server, the second read is a cache hit.
        for item in s["prefill"]:
            self.assertEqual((item["runs"], item["clean"], item["max_cached_fraction"]), (4, 4, 0.0))
            self.assertLess(abs(item["prompt_tokens"]["median"] - item["depth"]), 0.05 * item["depth"])
            self.assertGreater(item["pp_tps"]["median"], 0)
        by_depth = {(p["depth"], p["target"]): p["ttft_ms"]["median"] for p in s["prefill"]}
        self.assertGreater(by_depth[(3000, "fast")], by_depth[(600, "fast")])
        for item in s["cache"]:
            self.assertGreater(item["cached_tokens"]["median"], 0.95 * item["depth"])
            self.assertGreater(item["speedup"], 1.0)
        long_prompts = [r["body"]["messages"][0]["content"] for r in fast.requests if r["body"]["max_tokens"] == 3]
        self.assertEqual(len(long_prompts), 2 * 4 * 2)
        self.assertEqual(len(set(long_prompts)), 2 * 4)
        # The report: every section, the given facts, plain ASCII, the same text when rendered again.
        for title in ("Hardware and software", "Targets", "Method", "Writing speed, one chat", "Same text as the baseline",
                      "Reading a fresh prompt", "Reading the same prompt again", "Several chats at once",
                      "Paired comparison with fast", "Warnings"):
            self.assertIn("## " + title, text)
        for fact in ("mock run", "1111111", "IQ3_XXS", "fast slow slow fast fast slow slow fast", "temperature 0.7",
                     "mock-model", "262144", "writing, prose, sampled", "reading, 3000 tokens", "2 chats at once, greedy",
                     "None."):
            self.assertIn(fact, text)
        self.assertTrue(text.isascii())
        self.assertNotIn("nan", text.lower())
        self.assertEqual(tb.render_markdown(json.loads(json.dumps(report))), text)
        self.assertEqual(report["targets"][0]["refused_depths"], {})
        self.assertNotIn("text", report["rows"][0])

    def test_looped_answers_give_no_speed(self):
        srv = Mock(behave="loop", tokens=60)
        code, report, text = run_main("--target", "a=" + srv.url, "--runs", "2", "--prefill-depths", "", "--cases", "prose")
        self.assertEqual(code, 1)
        for item in report["summary"]["decode"]:
            self.assertEqual((item["runs"], item["clean"], item["looped"]), (2, 0, 2))
            self.assertTrue(item["withheld"])
            self.assertIsNone(item["decode_tps"])
        self.assertTrue(all(r["looped"]["kind"] == "word-cycle" for r in report["rows"]))
        self.assertIn("looped and were left out", " ".join(report["summary"]["flags"]))
        self.assertIn("| withheld |", text)
        self.assertIn("2 looped", text)
        self.assertNotRegex(text, r"\| prose \| \w+ \| a \| 0 / 2 \| n/a \| \d")

    def test_single_mode_and_refused_depth_are_reported(self):
        srv = Mock(limit=2500)
        code, report, text = run_main("--target", "a=" + srv.url, "--runs", "2", "--modes", "greedy", "--cases", "code",
                                      "--prefill-depths", "1000,5000", "--prefill-runs", "3", "--save-text")
        self.assertEqual(code, 1)
        self.assertFalse(report["summary"]["dual_temperature"])
        self.assertIn("**Incomplete:**", text)
        big = [p for p in report["summary"]["prefill"] if p["depth"] == 5000][0]
        self.assertEqual((big["runs"], big["clean"], big["withheld"]), (1, 0, True))  # asked once, not three times
        self.assertIn("does not fit", big["skipped"])
        self.assertIn("refused: HTTP 400", text)
        self.assertIn("5000", report["targets"][0]["refused_depths"])
        self.assertEqual([p for p in report["summary"]["prefill"] if p["depth"] == 1000][0]["clean"], 3)
        self.assertEqual(len(report["rows"][0]["text"].split()), 24)
        self.assertEqual(report["summary"]["decode"][0]["distinct_outputs"], 1)

    def test_started_server_is_swapped_and_stopped(self):
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        targets = Path(tempfile.mkdtemp()) / "targets.json"
        config = targets.with_name("model.json")
        config.write_text('{"context": 262144}', encoding="utf-8")
        targets.write_text(json.dumps({"targets": [{
            "name": "a", "url": "http://127.0.0.1:%d" % port, "flags": "serve --config model.json",
            "config_file": str(config), "start": '"%s" "%s" --serve %d' % (sys.executable, __file__, port)}]}))
        code, report, text = run_main("--targets-file", str(targets), "--runs", "1", "--prefill-depths", "",
                                      "--cases", "prose", "--ready-timeout", "30")
        self.assertEqual(code, 0, report["summary"]["flags"])
        self.assertEqual(report["targets"][0]["meta"]["config"], {"context": 262144})
        self.assertIn("serve --config model.json", text)
        self.assertEqual(report["summary"]["decode"][0]["clean"], 1)
        time.sleep(0.3)
        self.assertIsNone(tb.fetch_models(tb.Target("a", "http://127.0.0.1:%d" % port), timeout=2))

    def test_a_run_that_stops_early_keeps_what_it_measured(self):
        srv, gone = Mock(), Mock()
        gone.shutdown()
        gone.server_close()  # nothing listens there any more
        out = tempfile.mkdtemp()
        code = tb.main(["--target", "a=" + srv.url, "--target", "b=" + gone.url,
                        "--cases", "prose", "--prefill-depths", "", "--warmups", "1", "--quiet", "--out", out])
        self.assertEqual(code, 2)
        report = json.loads((Path(out) / "report.json").read_text(encoding="utf-8"))
        self.assertEqual({r["target"] for r in report["rows"]}, {"a"})
        self.assertEqual(len(report["rows"]), 2)
        self.assertIn("the run stopped early: b: no answer", report["summary"]["flags"][0])
        self.assertIn("the run stopped early", (Path(out) / "report.md").read_text(encoding="utf-8"))

    def test_bad_input(self):
        for spec in ("nourl", "a=ftp://x", "a=http://x,api", "=http://x"):
            with self.assertRaises(ValueError):
                tb.parse_target(spec)
        with self.assertRaises(ValueError):
            tb.parse_target("a=http://x,api=grpc")
        self.assertEqual(tb.main(["--target", "a=http://127.0.0.1:1", "--quiet", "--out", tempfile.mkdtemp()]), 2)
        self.assertEqual(tb.main(["--target", "a=http://x", "--target", "a=http://y"]), 2)
        self.assertEqual(tb.main([]), 2)


class Environment(unittest.TestCase):
    def test_fields_from_tools(self):
        answers = {
            ("nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader,nounits"):
                "0, NVIDIA GeForce RTX 3090, 570.86.16, 24576\n1, NVIDIA GeForce RTX 3090, 570.86.16, 24576\n",
            ("nvidia-smi",): "| NVIDIA-SMI 570.86.16   Driver Version: 570.86.16   CUDA Version: 12.8 |",
            ("nvcc", "--version"): "Cuda compilation tools, release 12.8, V12.8.93",
            ("git", "rev-parse", "HEAD"): "0123456789abcdef\n",
            ("git", "status", "--porcelain"): " M bench/tundra_bench.py\n",
        }
        env = tb.collect_environment(run=lambda cmd, cwd=None: answers.get(tuple(cmd)))
        self.assertEqual([g["name"] for g in env["gpus"]], ["NVIDIA GeForce RTX 3090"] * 2)
        self.assertEqual((env["driver"], env["cuda_driver_api"], env["cuda_toolkit"]), ("570.86.16", "12.8", "12.8"))
        self.assertEqual((env["harness_git_sha"], env["harness_git_dirty"]), ("0123456789abcdef", True))
        self.assertNotIn("gpu_note", env)

    def test_no_card_is_said_plainly(self):
        env = tb.collect_environment(run=lambda cmd, cwd=None: None)
        self.assertEqual(env["gpus"], [])
        self.assertIn("not captured", env["gpu_note"])
        report = {"summary": tb.build_summary([], ["a"]), "environment": env, "targets": [], "schedule": [],
                  "settings": vars(tb.parse_args(["--target", "a=http://x"]))}
        self.assertIn("not captured", tb.render_markdown(report))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        Mock(port=int(sys.argv[2]), background=False).serve_forever()
    unittest.main()
