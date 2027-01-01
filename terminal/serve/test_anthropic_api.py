"""serve/test_anthropic_api.py - the Anthropic Messages API (/v1/messages, /v1/messages/count_tokens) end to end.

Every test runs against the mock engine (no GPU, no model pack). The model's text is scripted; the server parses it
and answers in Anthropic's shape, whole and streamed. What a Claude Code session or an Anthropic SDK sends is covered:
a system prompt in blocks with cache_control, tools with nested schemas, tool_result blocks with list content and
is_error, thinking, images, stop_sequences, max_tokens, usage with the prompt cache, the API key, error bodies and a
client that hangs up.

    python -m pytest serve/test_anthropic_api.py
"""
from __future__ import annotations

import base64
import contextlib
import http.client
import io
import json
import socket
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve.frontend import ChatTemplate, anthropic_to_messages  # noqa: E402
from serve.server import (ByteTokenizer, GpuBusy, MockEngine, QueueWaitExpired, Service,  # noqa: E402
                          serve)
from serve.server_parts.anthropic_api import (PING_FRAME, anthropic_collect, call_id_of,  # noqa: E402
                                              tool_error_content, tool_use_id)

try:
    import anthropic
except ImportError:                                           # pragma: no cover
    anthropic = None

TEMPLATE = ChatTemplate(TERMINAL / "serve/chat_template.jinja")
QWEN4 = TERMINAL / "tests" / "data" / "qwen4" / "chat_template.jinja"
PNG = base64.b64encode(bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082")).decode()


def call(name, **params):
    """A tool call in the template's form, each value written exactly as given."""
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


#: Tools shaped like Claude Code's: nested objects, arrays of objects, enums.
TOOLS = [
    {"name": "Bash", "description": "Run a shell command.",
     "input_schema": {"type": "object", "required": ["command"], "properties": {
         "command": {"type": "string"}, "timeout": {"type": "number"},
         "run_in_background": {"type": "boolean"}}}},
    {"name": "TodoWrite", "description": "Write the todo list.",
     "input_schema": {"type": "object", "required": ["todos"], "properties": {"todos": {"type": "array", "items": {
         "type": "object", "required": ["content", "status"], "properties": {
             "content": {"type": "string"},
             "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
             "meta": {"type": "object", "properties": {"priority": {"type": "integer"}}}}}}}}},
    {"name": "Read", "description": "Read a file.",
     "input_schema": {"type": "object", "required": ["file_path"], "properties": {
         "file_path": {"type": "string"}, "limit": {"type": "integer"}}}},
]
TODOS = [{"content": "write tests", "status": "in_progress", "meta": {"priority": 1}},
         {"content": "ship", "status": "pending"}]

#: The system prompt as Claude Code sends it: an array of text blocks, the last one marked for the prompt cache.
SYSTEM = [{"type": "text", "text": "You are Claude Code, Anthropic's official CLI for Claude."},
          {"type": "text", "text": "Answer briefly. Use the tools when they help.", "cache_control": {"type": "ephemeral"}}]

HEADERS = {"Content-Type": "application/json", "anthropic-version": "2023-06-01",
           "anthropic-beta": "interleaved-thinking-2025-05-14,fine-grained-tool-streaming-2025-05-14"}


def sse_frames(raw: str) -> list[tuple[str | None, str]]:
    """(event name, data) of each SSE frame, in order; a comment-only frame is (None, comment)."""
    frames = []
    for chunk in raw.replace("\r\n", "\n").split("\n\n"):
        if not chunk.strip():
            continue
        name, data, comment = None, [], []
        for line in chunk.split("\n"):
            if line.startswith("event: "):
                name = line[len("event: "):]
            elif line.startswith("data: "):
                data.append(line[len("data: "):])
            elif line.startswith(":"):
                comment.append(line)
        frames.append((name, "\n".join(data)) if data else (None, "\n".join(comment)))
    return frames


class RecordingEngine(MockEngine):
    """The mock engine that keeps what it was asked: the prompt, max_new, the sampling and whether it was cancelled."""

    def __init__(self, *a, reused=0, beat_every=0, **k):
        super().__init__(*a, **k)
        self.reused, self.beat_every = reused, beat_every
        self.calls, self.cancelled, self.sent = 0, None, 0
        self.started = threading.Event()

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls += 1
        self.last_max_new, self.last_sampling, self.sent = max_new, dict(sampling or {}), 0
        self.started.set()
        try:
            for i, t in enumerate(super().generate(ids, max_new, sampling, cancel, embeddings)):
                if self.beat_every and i and i % self.beat_every == 0:
                    yield None                      # the engine's heartbeat: a ping event on the stream
                self.sent += 1
                yield t
        finally:
            self.cancelled = cancel.is_set()
            self.last = {"generated": self.sent, "prompt_tokens": len(ids), "prompt_ms": 1.0, "decode_ms": 1.0,
                         "finish": "stop", "reused": min(self.reused, len(ids))}


class Harness(unittest.TestCase):
    """One server per test class, its script set per test (self.script(...))."""
    SCRIPT = "</think>\n\nhello"
    CTX = 16384
    KW: dict = {}

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = RecordingEngine(cls.tok, cls.SCRIPT, max_context=cls.CTX, **cls.KW)
        cls.svc = Service(cls.engine, cls.tok, TEMPLATE)
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.script(self.SCRIPT)

    def tearDown(self):
        self.svc.api_key = ""

    def script(self, *texts):
        end = self.tok.encode("<|im_end|>", parse_special=True)
        self.engine.scripts = [self.tok.encode(x, parse_special=True) + end for x in texts]
        self.engine.script, self.engine.turns = self.engine.scripts[0], 0

    def request(self, path, body, headers=None, raw_body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                c.request("POST", path, body=raw_body if raw_body is not None else json.dumps(body).encode(),
                          headers={**HEADERS, **(headers or {})})
                r = c.getresponse()
                return r.status, dict(r.getheaders()), r.read().decode()
        finally:
            c.close()

    def post(self, body, path="/v1/messages", **kw):
        status, headers, raw = self.request(path, body, **kw)
        return status, json.loads(raw)

    def stream(self, body, **kw):
        status, headers, raw = self.request("/v1/messages", {**body, "stream": True}, **kw)
        self.assertEqual(status, 200, raw)
        self.assertTrue(headers.get("Content-Type", "").startswith("text/event-stream"), headers)
        return raw

    def events(self, body, **kw):
        """The stream's events, checked frame by frame: an `event:` line naming the type its JSON `data:` carries."""
        out = []
        for name, data in sse_frames(self.stream(body, **kw)):
            self.assertIsNotNone(name, f"a frame without an event line: {data!r}")
            e = json.loads(data)
            self.assertEqual(e["type"], name)
            out.append(e)
        return out

    def assert_lifecycle(self, events):
        """Anthropic's order: message_start, then blocks (start, deltas of that index, stop) one after another,
        then one message_delta and message_stop.  Pings may come anywhere after message_start."""
        events = [e for e in events if e["type"] != "ping"]
        self.assertEqual(events[0]["type"], "message_start")
        self.assertEqual(events[-2]["type"], "message_delta")
        self.assertEqual(events[-1]["type"], "message_stop")
        open_index, next_index = None, 0
        for e in events[1:-2]:
            if e["type"] == "content_block_start":
                self.assertIsNone(open_index, "a block started before the previous one stopped")
                self.assertEqual(e["index"], next_index)
                open_index, next_index = e["index"], next_index + 1
            elif e["type"] in ("content_block_delta", "content_block_stop"):
                self.assertEqual(e["index"], open_index, e)
                if e["type"] == "content_block_stop":
                    open_index = None
            else:
                self.fail(f"unexpected event inside the message: {e}")
        self.assertIsNone(open_index, "the last block never stopped")
        return events

    def blocks(self, events):
        """The blocks a stream built, reassembled the way an SDK does (input_json_delta pieces joined, then parsed)."""
        return anthropic_collect([(e["type"], e) for e in events if e["type"] != "ping"])["content"]

    def prompt(self):
        return self.tok.decode(self.engine.last_prompt)


def ask(text="hi", **kw):
    return {"model": "claude-sonnet-4-5", "max_tokens": 512, "messages": [{"role": "user", "content": text}], **kw}


# ------------------------------------------------------------------------------------------------ pure helpers
class Helpers(unittest.TestCase):
    def test_tool_use_ids_are_anthropic_ids_and_map_back(self):
        self.assertEqual(tool_use_id("call_0123abcd"), "toolu_0123abcd")
        self.assertEqual(call_id_of("toolu_0123abcd"), "call_0123abcd")
        for other in (None, "", "toolu", "abc", ["x"], 7):
            self.assertEqual(call_id_of(tool_use_id(other)), other)

    def test_an_error_result_says_so_in_every_content_form(self):
        self.assertEqual(tool_error_content("no such file"), "Error: no such file")
        self.assertEqual(tool_error_content(None), "Error")
        self.assertEqual(tool_error_content(""), "Error")
        self.assertEqual(tool_error_content([]), "Error")
        parts = [{"type": "text", "text": "exit 2"}]
        self.assertEqual(tool_error_content(parts), [{"type": "text", "text": "Error: "}, *parts])

    def test_the_ping_frame_is_an_anthropic_event(self):
        (name, data), = sse_frames(PING_FRAME.decode())
        self.assertEqual((name, json.loads(data)), ("ping", {"type": "ping"}))


class Translation(unittest.TestCase):
    """anthropic_to_messages: what the chat template gets from an Anthropic request."""

    def test_system_as_a_string_and_as_cache_control_blocks(self):
        for system in ("You are Claude Code, Anthropic's official CLI for Claude.\nAnswer briefly. Use the tools when they help.",
                       [{**SYSTEM[0], "text": SYSTEM[0]["text"] + "\n"}, SYSTEM[1]]):
            messages, _, _ = anthropic_to_messages({"system": system, "messages": [{"role": "user", "content": "x"}]})
            self.assertEqual(messages[0]["role"], "system")
            self.assertIn("official CLI for Claude.\nAnswer briefly.", messages[0]["content"])
            self.assertNotIn("cache_control", json.dumps(messages))

    def test_images_base64_and_url_reach_the_template_in_order(self):
        content = [{"type": "text", "text": "compare"},
                   {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG}},
                   {"type": "image", "source": {"type": "url", "url": "https://example.com/cat.png"}}]
        messages, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": content}]})
        parts = messages[-1]["content"]
        self.assertEqual([p["type"] for p in parts], ["text", "image", "image"])
        self.assertEqual(parts[1]["source"], f"data:image/png;base64,{PNG}")
        self.assertEqual(parts[2]["source"], "https://example.com/cat.png")

    def test_a_tool_image_result_stays_an_image(self):
        messages, _, _ = anthropic_to_messages({"messages": [
            {"role": "user", "content": "look"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "Read",
                                               "input": {"file_path": "a.png"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG}}]}]}]})
        tool = next(m for m in messages if m["role"] == "tool")
        self.assertEqual([p["type"] for p in tool["content"]], ["image"])

    def test_tool_choice_none_and_thinking_controls(self):
        msgs = [{"role": "user", "content": "u"}]
        self.assertEqual(anthropic_to_messages({"messages": msgs, "thinking": {"type": "disabled"}})[2],
                         {"enable_thinking": False})
        req = {"messages": msgs, "thinking": {"type": "enabled", "budget_tokens": 2048}}
        self.assertNotIn("enable_thinking", anthropic_to_messages(req)[2])
        self.assertEqual(req["reasoning_budget_tokens"], 2048)

    def test_tool_result_is_error_and_list_content(self):
        messages, _, _ = anthropic_to_messages({"tools": TOOLS, "messages": [
            {"role": "user", "content": "run both"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_a", "name": "Bash", "input": {"command": "false"}},
                {"type": "tool_use", "id": "toolu_b", "name": "Read", "input": {"file_path": "x"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_a", "is_error": True,
                 "content": [{"type": "text", "text": "exit 1"}, {"type": "text", "text": "\nstderr: nope"}]},
                {"type": "tool_result", "tool_use_id": "toolu_b", "is_error": False, "content": "file text"},
                {"type": "text", "text": "go on"}]}]})
        tools = [m for m in messages if m["role"] == "tool"]
        self.assertEqual([t["content"] for t in tools], ["Error: exit 1\nstderr: nope", "file text"])
        self.assertEqual(messages[-1], {"role": "user", "content": "go on"})


# ------------------------------------------------------------------------------------------------ whole answers
class NonStreaming(Harness):
    def test_text(self):
        status, b = self.post(ask(metadata={"user_id": "user_abc"}, temperature=0.7, top_p=0.9, top_k=20))
        self.assertEqual(status, 200, b)
        self.assertEqual((b["type"], b["role"], b["stop_reason"], b["stop_sequence"]), ("message", "assistant", "end_turn", None))
        self.assertTrue(b["id"].startswith("msg_"))
        self.assertEqual(b["content"], [{"type": "text", "text": "hello"}])
        self.assertEqual(self.engine.last_sampling.get("temperature"), 0.7)
        self.assertEqual(self.engine.last_sampling.get("top_p"), 0.9)
        self.assertEqual(self.engine.last_sampling.get("top_k"), 20)

    def test_thinking_then_text(self):
        self.script("Two and two make four.\n</think>\n\nThe answer is 4.")
        status, b = self.post(ask("2+2?", thinking={"type": "enabled", "budget_tokens": 1024}))
        self.assertEqual(status, 200, b)
        self.assertEqual([c["type"] for c in b["content"]], ["thinking", "text"])
        self.assertEqual(b["content"][0]["thinking"].strip(), "Two and two make four.")
        self.assertTrue(b["content"][0]["signature"])
        self.assertEqual(b["content"][1]["text"], "The answer is 4.")

    def test_thinking_disabled_reads_no_open_think(self):
        status, b = self.post(ask(thinking={"type": "disabled"}))
        self.assertEqual(status, 200, b)
        self.assertNotIn("thinking", [c["type"] for c in b["content"]])

    def test_single_tool_call_with_nested_arguments(self):
        self.script("</think>\n\nI will plan.\n" + call("TodoWrite", todos=json.dumps(TODOS)))
        status, b = self.post(ask("plan it", tools=TOOLS))
        self.assertEqual(status, 200, b)
        self.assertEqual(b["stop_reason"], "tool_use")
        self.assertEqual([c["type"] for c in b["content"]], ["text", "tool_use"])
        use = b["content"][1]
        self.assertEqual((use["name"], use["input"]), ("TodoWrite", {"todos": TODOS}))
        self.assertTrue(use["id"].startswith("toolu_"), use["id"])

    def test_parallel_tool_calls_have_unique_ids(self):
        self.script("</think>\n\n" + call("Bash", command="ls -la") + "\n" + call("Read", file_path="/tmp/a.txt", limit="20"))
        status, b = self.post(ask("look", tools=TOOLS))
        self.assertEqual(status, 200, b)
        uses = [c for c in b["content"] if c["type"] == "tool_use"]
        self.assertEqual([(u["name"], u["input"]) for u in uses],
                         [("Bash", {"command": "ls -la"}), ("Read", {"file_path": "/tmp/a.txt", "limit": 20})])
        ids = [u["id"] for u in uses]
        self.assertEqual(len(set(ids)), 2)
        self.assertTrue(all(i.startswith("toolu_") for i in ids), ids)

    def test_tool_choice_any_tool_and_none(self):
        self.script("</think>\n\n" + call("Bash", command="pwd"))
        for choice in ({"type": "any"}, {"type": "tool", "name": "Bash"}, {"type": "auto"}):
            status, b = self.post(ask("where am I", tools=TOOLS, tool_choice=choice))
            self.assertEqual((status, b["stop_reason"]), (200, "tool_use"), (choice, b))
        status, b = self.post(ask("where am I", tools=TOOLS, tool_choice={"type": "none"}))
        self.assertEqual(status, 200, b)
        self.assertNotIn("tool_use", [c["type"] for c in b["content"]])
        self.assertNotIn("<tools>", self.prompt())

    def test_multi_turn_tool_results_with_is_error(self):
        self.script("</think>\n\nThe command failed, the file is short.")
        status, b = self.post({"model": "m", "max_tokens": 256, "system": SYSTEM, "tools": TOOLS, "messages": [
            {"role": "user", "content": "run it and read it"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "Running."},
                {"type": "tool_use", "id": "toolu_01", "name": "Bash", "input": {"command": "make"}},
                {"type": "tool_use", "id": "toolu_02", "name": "Read", "input": {"file_path": "README"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_02", "content": [{"type": "text", "text": "README_BODY"}]},
                {"type": "tool_result", "tool_use_id": "toolu_01", "is_error": True,
                 "content": "<tool_use_error>make: no rule</tool_use_error>"}]}]})
        self.assertEqual(status, 200, b)
        self.assertEqual(b["content"], [{"type": "text", "text": "The command failed, the file is short."}])
        prompt = self.prompt()
        self.assertIn("Error: <tool_use_error>make: no rule</tool_use_error>", prompt)
        self.assertLess(prompt.index("make: no rule"), prompt.index("README_BODY"), "results in the order of the calls")

    def test_stop_sequences(self):
        self.script("</think>\n\nalpha beta END gamma")
        status, b = self.post(ask(stop_sequences=["END"]))
        self.assertEqual(status, 200, b)
        self.assertEqual((b["stop_reason"], b["stop_sequence"]), ("stop_sequence", "END"))
        self.assertEqual(b["content"][0]["text"].rstrip(), "alpha beta")

    def test_max_tokens(self):
        self.script("</think>\n\n" + "word " * 50)
        status, b = self.post(ask(max_tokens=5, thinking={"type": "disabled"}))
        self.assertEqual(status, 200, b)
        self.assertEqual(b["stop_reason"], "max_tokens")
        self.assertEqual(b["usage"]["output_tokens"], 5)
        self.assertEqual(self.engine.last_max_new, 5)


class Usage(Harness):
    KW = {"reused": 40}

    def test_cache_read_and_creation_tokens(self):
        status, b = self.post({"model": "m", "max_tokens": 32, "system": SYSTEM,
                               "messages": [{"role": "user", "content": "hello there"}]})
        self.assertEqual(status, 200, b)
        u = b["usage"]
        self.assertEqual(u["cache_read_input_tokens"], 40)
        self.assertEqual(u["input_tokens"], 1)
        self.assertEqual(u["input_tokens"] + u["cache_creation_input_tokens"] + u["cache_read_input_tokens"],
                         len(self.engine.last_prompt))
        self.assertEqual(u["output_tokens"], self.engine.sent)

    def test_streamed_usage_matches(self):
        events = self.events({"model": "m", "max_tokens": 32, "messages": [{"role": "user", "content": "hello there"}]})
        start, delta = events[0]["message"]["usage"], next(e for e in events if e["type"] == "message_delta")["usage"]
        self.assertEqual(start["input_tokens"], len(self.engine.last_prompt))
        self.assertEqual(delta["cache_read_input_tokens"], 40)
        self.assertEqual(delta["input_tokens"] + delta["cache_creation_input_tokens"] + delta["cache_read_input_tokens"],
                         len(self.engine.last_prompt))


# ------------------------------------------------------------------------------------------------ streams
class Streaming(Harness):
    def test_text_stream_order_and_frames(self):
        events = self.assert_lifecycle(self.events(ask()))
        self.assertEqual(events[0]["message"]["content"], [])
        self.assertIsNone(events[0]["message"]["stop_reason"])
        self.assertEqual(self.blocks(events), [{"type": "text", "text": "hello"}])
        self.assertEqual(events[-2]["delta"], {"stop_reason": "end_turn", "stop_sequence": None})

    def test_thinking_text_and_tool_use_in_one_answer(self):
        args = {"command": "grep -rn \"needle\" src/ | head -n 5", "timeout": 30000}
        self.script("I should search.\n</think>\n\nSearching now.\n" +
                    call("Bash", command=args["command"], timeout=str(args["timeout"])))
        events = self.assert_lifecycle(self.events(ask("find it", system=SYSTEM, tools=TOOLS,
                                                       thinking={"type": "enabled", "budget_tokens": 31999})))
        starts = [e["content_block"] for e in events if e["type"] == "content_block_start"]
        self.assertEqual([s["type"] for s in starts], ["thinking", "text", "tool_use"])
        self.assertEqual(starts[2]["input"], {})
        self.assertTrue(starts[2]["id"].startswith("toolu_"))
        kinds = {e["index"]: set() for e in events if e["type"] == "content_block_start"}
        for e in events:
            if e["type"] == "content_block_delta":
                kinds[e["index"]].add(e["delta"]["type"])
        self.assertEqual(kinds, {0: {"thinking_delta", "signature_delta"}, 1: {"text_delta"}, 2: {"input_json_delta"}})
        pieces = [e["delta"]["partial_json"] for e in events if e.get("delta", {}).get("type") == "input_json_delta"]
        self.assertEqual(json.loads("".join(pieces)), args, pieces)
        blocks = self.blocks(events)
        self.assertEqual(blocks[0]["thinking"].strip(), "I should search.")
        self.assertEqual(blocks[1]["text"].strip(), "Searching now.")
        self.assertEqual(blocks[2]["input"], args)
        self.assertEqual(events[-2]["delta"]["stop_reason"], "tool_use")

    def test_parallel_streamed_calls_reassemble_exactly(self):
        self.script("</think>\n\n" + call("TodoWrite", todos=json.dumps(TODOS)) + "\n" + call("Read", file_path="ä/ö.txt"))
        events = self.assert_lifecycle(self.events(ask("go", tools=TOOLS)))
        uses = [b for b in self.blocks(events) if b["type"] == "tool_use"]
        self.assertEqual([(u["name"], u["input"]) for u in uses],
                         [("TodoWrite", {"todos": TODOS}), ("Read", {"file_path": "ä/ö.txt"})])
        self.assertEqual(len({u["id"] for u in uses}), 2)
        by_index = {}
        for e in events:
            if e.get("delta", {}).get("type") == "input_json_delta":
                by_index.setdefault(e["index"], []).append(e["delta"]["partial_json"])
        self.assertEqual([json.loads("".join(p)) for p in by_index.values()], [u["input"] for u in uses])

    def test_stop_sequence_and_max_tokens_streamed(self):
        self.script("</think>\n\nalpha beta END gamma")
        events = self.assert_lifecycle(self.events(ask(stop_sequences=["END"])))
        self.assertEqual(events[-2]["delta"], {"stop_reason": "stop_sequence", "stop_sequence": "END"})
        self.assertNotIn("gamma", json.dumps(events))
        self.script("</think>\n\n" + "word " * 50)
        events = self.assert_lifecycle(self.events(ask(max_tokens=4, thinking={"type": "disabled"})))
        self.assertEqual(events[-2]["delta"]["stop_reason"], "max_tokens")
        self.assertEqual(events[-2]["usage"]["output_tokens"], 4)

    def test_every_data_frame_is_json_with_its_event_name(self):
        raw = self.stream(ask())
        for name, data in sse_frames(raw):
            self.assertIsNotNone(name, data)
            self.assertEqual(json.loads(data)["type"], name)


class Pings(Harness):
    SCRIPT = "</think>\n\n" + "tick " * 6
    KW = {"beat_every": 3}

    def test_heartbeats_are_ping_events_not_comments(self):
        frames = sse_frames(self.stream(ask()))
        self.assertNotIn(None, [n for n, _ in frames], "a bare comment frame on the Anthropic stream")
        pings = [i for i, (n, _) in enumerate(frames) if n == "ping"]
        self.assertGreaterEqual(len(pings), 1)
        self.assertTrue(all(json.loads(frames[i][1]) == {"type": "ping"} for i in pings))
        self.assertGreater(pings[0], 0, "a ping before message_start")
        self.assertEqual(frames[0][0], "message_start")
        self.assert_lifecycle([json.loads(d) for _, d in frames])

    def test_a_whole_answer_ignores_the_heartbeats(self):
        status, b = self.post(ask())
        self.assertEqual(status, 200, b)
        self.assertEqual(b["content"], [{"type": "text", "text": "tick " * 6}])


# ------------------------------------------------------------------------------------------------ ids and the prompt cache
class ToolIdsKeepTheWrittenValues(Harness):
    """A call the server wrote comes back with its toolu_ id; the prompt must spell its values as the model wrote them
    (frontend.WrittenCalls), else a hybrid model reads the conversation again."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.svc.template = ChatTemplate(QWEN4)

    def test_the_toolu_id_finds_the_written_values(self):
        tools = [{"name": "Bash", "input_schema": {"type": "object", "properties": {
            "command": {"type": "string"}, "run_in_background": {"type": "boolean"}, "timeout": {"type": "number"}}}}]
        self.script("</think>\n\n" + call("Bash", command="ls", run_in_background="True", timeout="1.50"))
        status, b = self.post(ask("ls", tools=tools, thinking={"type": "disabled"}))
        self.assertEqual(status, 200, b)
        use = next(c for c in b["content"] if c["type"] == "tool_use")
        self.assertTrue(use["id"].startswith("toolu_"))
        self.assertEqual(use["input"], {"command": "ls", "run_in_background": True, "timeout": 1.5})
        self.script("</think>\n\ndone")

        def follow_up(tool_id):
            status, b = self.post({"model": "m", "max_tokens": 16, "tools": tools, "thinking": {"type": "disabled"},
                                   "messages": [{"role": "user", "content": "ls"},
                                                {"role": "assistant", "content": [{**use, "id": tool_id}]},
                                                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_id,
                                                                              "content": "a b"}]}]})
            self.assertEqual(status, 200, b)
            return self.prompt()

        prompt = follow_up(use["id"])
        self.assertIn("<parameter=run_in_background>\nTrue\n</parameter>", prompt)
        self.assertIn("<parameter=timeout>\n1.50\n</parameter>", prompt)
        prompt = follow_up("toolu_someone_else")             # not the server's own call: the template's spelling
        self.assertIn("<parameter=run_in_background>\ntrue\n</parameter>", prompt)


# ------------------------------------------------------------------------------------------------ count_tokens
class CountTokens(Harness):
    def test_counts_the_prompt_messages_reads(self):
        body = {"model": "m", "system": SYSTEM, "tools": TOOLS, "messages": [{"role": "user", "content": "count me"}]}
        calls = self.engine.calls
        status, c = self.post(body, path="/v1/messages/count_tokens")
        self.assertEqual(status, 200, c)
        self.assertEqual(list(c), ["input_tokens"])
        self.assertEqual(self.engine.calls, calls, "count_tokens ran the model")
        status, b = self.post({**body, "max_tokens": 8})
        self.assertEqual(status, 200, b)
        self.assertEqual(c["input_tokens"], len(self.engine.last_prompt))

    def test_count_tokens_errors_use_the_anthropic_envelope(self):
        status, b = self.post({"model": "m", "messages": 5}, path="/v1/messages/count_tokens")
        self.assertEqual(status, 400)
        self.assertEqual((b["type"], b["error"]["type"]), ("error", "invalid_request_error"))


# ------------------------------------------------------------------------------------------------ keys and errors
class AuthAndErrors(Harness):
    def assert_error(self, status, body, code, kind):
        self.assertEqual(status, code, body)
        self.assertEqual(body["type"], "error", body)
        self.assertEqual(body["error"]["type"], kind, body)
        self.assertIsInstance(body["error"]["message"], str)
        self.assertTrue(body["request_id"].startswith("req_"))

    def test_x_api_key_and_bearer(self):
        self.svc.api_key = "sk-local-test"
        status, b = self.post(ask())
        self.assert_error(status, b, 401, "authentication_error")
        status, b = self.post(ask(), headers={"x-api-key": "wrong"})
        self.assert_error(status, b, 401, "authentication_error")
        for headers in ({"x-api-key": "sk-local-test"}, {"Authorization": "Bearer sk-local-test"}):
            status, b = self.post(ask(), headers=headers)
            self.assertEqual((status, b["type"]), (200, "message"), headers)
        status, c = self.post({"model": "m", "messages": [{"role": "user", "content": "x"}]},
                              path="/v1/messages/count_tokens", headers={"x-api-key": "sk-local-test"})
        self.assertEqual(status, 200, c)

    def test_any_anthropic_version_is_accepted(self):
        for version in ("2023-06-01", "2099-01-01"):
            status, b = self.post(ask(), headers={"anthropic-version": version})
            self.assertEqual(status, 200, b)

    def test_malformed_payloads_are_400(self):
        for raw in (b"{not json", b"[1, 2]"):
            status, _, text = self.request("/v1/messages", None, raw_body=raw)
            self.assert_error(status, json.loads(text), 400, "invalid_request_error")
        for bad in ({"model": "m", "max_tokens": 8, "messages": 5},
                    {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": 7}]},
                    {"model": "m", "max_tokens": 8, "system": 3, "messages": [{"role": "user", "content": "x"}]},
                    ask(max_tokens="many"), ask(stop_sequences="END"), ask(temperature="hot"),
                    ask(tools=[{"name": "f", "input_schema": "x"}]),
                    {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": [
                        {"type": "thinking", "thinking": 5}]}]}):
            status, b = self.post(bad)
            self.assert_error(status, b, 400, "invalid_request_error")

    def test_unknown_model_is_404_when_strict(self):
        self.svc.strict_model = True
        try:
            status, b = self.post(ask() | {"model": "no-such-model-xyz"})
        finally:
            self.svc.strict_model = False
        self.assert_error(status, b, 404, "not_found_error")

    def test_429_500_and_503(self):
        with mock.patch.object(self.svc, "load", side_effect=QueueWaitExpired("the queue wait expired")):
            status, b = self.post(ask())
        self.assert_error(status, b, 429, "rate_limit_error")
        with mock.patch.object(self.svc, "load", side_effect=RuntimeError("boom")):
            status, b = self.post(ask())
        self.assert_error(status, b, 500, "api_error")
        with mock.patch.object(self.svc, "load", side_effect=GpuBusy("the GPU is busy", retry_after=3)):
            status, headers, raw = self.request("/v1/messages", ask())
        self.assert_error(status, json.loads(raw), 503, "server_error")
        self.assertEqual(headers.get("Retry-After"), "3")

    def test_an_error_after_the_stream_began_is_an_error_event(self):
        def broken(*a, **k):
            yield "message_start", {"type": "message_start", "message": {"id": "msg_x", "type": "message", "role": "assistant",
                                                                        "model": "m", "content": [], "stop_reason": None,
                                                                        "stop_sequence": None, "usage": {"input_tokens": 1,
                                                                                                         "output_tokens": 0}}}
            raise ValueError("the engine said ERR")
        with mock.patch("serve.server.anthropic_events", broken):
            frames = sse_frames(self.stream(ask()))
        self.assertEqual([n for n, _ in frames], ["message_start", "error"])
        self.assertEqual(json.loads(frames[1][1]), {"type": "error", "error": {"type": "api_error",
                                                                               "message": "the engine said ERR"}})


class ClientAbort(Harness):
    SCRIPT = "</think>\n\n" + "slow " * 400
    KW = {"delay_s": 0.01}

    def wait_done(self):
        deadline = time.monotonic() + 15
        while self.engine.cancelled is None and time.monotonic() < deadline:
            time.sleep(0.05)

    def test_a_stream_that_is_closed_cancels_the_engine(self):
        self.engine.cancelled, self.engine.started = None, threading.Event()
        s = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        body = json.dumps(ask(max_tokens=4000, stream=True, thinking={"type": "disabled"})).encode()
        s.sendall(b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  b"anthropic-version: 2023-06-01\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        got = b""
        while b"text_delta" not in got:
            got += s.recv(4096)
        s.close()
        self.wait_done()
        self.assertTrue(self.engine.cancelled, "the engine was not told to stop")
        self.assertLess(self.engine.sent, 2000, "the engine wrote the whole answer for nobody")

    def test_a_whole_request_that_is_dropped_cancels_the_engine(self):
        self.engine.cancelled, self.engine.started = None, threading.Event()
        s = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        body = json.dumps(ask(max_tokens=4000, thinking={"type": "disabled"})).encode()
        s.sendall(b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        self.assertTrue(self.engine.started.wait(10))
        s.close()
        self.wait_done()
        self.assertTrue(self.engine.cancelled)
        self.assertLess(self.engine.sent, 2000)


# ------------------------------------------------------------------------------------------------ a coding agent turn
class ClaudeCodeShapes(Harness):
    """The request Claude Code sends (the shape of its own turns), and the official SDK reading the answer."""

    def claude_code_turn(self, **extra):
        return {"model": "claude-sonnet-4-5-20250929", "max_tokens": 32000, "stream": True,
                "system": SYSTEM, "tools": TOOLS, "metadata": {"user_id": "user_x_account__session_y"},
                "thinking": {"type": "enabled", "budget_tokens": 31999},
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "<system-reminder>ctx</system-reminder>"},
                                                 {"type": "text", "text": "fix the build", "cache_control": {"type": "ephemeral"}}]},
                    {"role": "assistant", "content": [
                        {"type": "thinking", "thinking": "Look first.", "signature": "sig"},
                        {"type": "tool_use", "id": "toolu_01A", "name": "Bash", "input": {"command": "make"}}]},
                    {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_01A", "is_error": True,
                         "content": [{"type": "text", "text": "make: *** [all] Error 2"}],
                         "cache_control": {"type": "ephemeral"}}]}], **extra}

    def test_a_claude_code_turn_streams_thinking_text_and_a_tool_call(self):
        self.script("The build fails; read the Makefile.\n</think>\n\nReading it.\n" + call("Read", file_path="Makefile"))
        status, headers, raw = self.request("/v1/messages?beta=true", self.claude_code_turn())
        self.assertEqual(status, 200, raw)
        events = self.assert_lifecycle([json.loads(d) for n, d in sse_frames(raw) if n])
        blocks = self.blocks(events)
        self.assertEqual([b["type"] for b in blocks], ["thinking", "text", "tool_use"])
        self.assertEqual(blocks[2]["input"], {"file_path": "Makefile"})
        self.assertEqual(events[-2]["delta"]["stop_reason"], "tool_use")
        prompt = self.prompt()
        self.assertIn("Error: make: *** [all] Error 2", prompt)
        self.assertIn("Look first.", prompt)
        self.assertNotIn("cache_control", prompt)

    @unittest.skipIf(anthropic is None, "the anthropic package is not installed")
    def test_the_official_sdk_streams_and_counts(self):
        self.script("Plan.\n</think>\n\nOn it.\n" + call("TodoWrite", todos=json.dumps(TODOS)))
        client = anthropic.Anthropic(base_url=self.base, api_key="unused", max_retries=0)
        turn = {k: v for k, v in self.claude_code_turn().items() if k != "stream"}
        with contextlib.redirect_stdout(io.StringIO()):
            with client.messages.stream(**turn) as stream:
                seen = [e.type for e in stream]
                final = stream.get_final_message()
            count = client.messages.count_tokens(**{k: turn[k] for k in ("model", "system", "tools", "messages")})
        self.assertIn("message_start", seen)
        self.assertEqual([b.type for b in final.content], ["thinking", "text", "tool_use"])
        self.assertEqual(final.content[2].input, {"todos": TODOS})
        self.assertTrue(final.content[2].id.startswith("toolu_"))
        self.assertEqual(final.stop_reason, "tool_use")
        self.assertGreater(count.input_tokens, 0)

    @unittest.skipIf(anthropic is None, "the anthropic package is not installed")
    def test_the_official_sdk_reads_errors_and_keys(self):
        client = anthropic.Anthropic(base_url=self.base, api_key="wrong", max_retries=0)
        self.svc.api_key = "right"
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(anthropic.AuthenticationError):
                client.messages.create(**ask())
            ok = anthropic.Anthropic(base_url=self.base, api_key="right", max_retries=0).messages.create(**ask())
            with self.assertRaises(anthropic.BadRequestError):
                anthropic.Anthropic(base_url=self.base, api_key="right", max_retries=0).messages.create(
                    model="m", max_tokens=8, messages=[{"role": "user", "content": 7}])
        self.assertEqual(ok.content[0].text, "hello")


class ClaudeCodePings(Harness):
    SCRIPT = "</think>\n\n" + "tick " * 6
    KW = {"beat_every": 2}

    @unittest.skipIf(anthropic is None, "the anthropic package is not installed")
    def test_the_official_sdk_reads_a_stream_with_pings(self):
        client = anthropic.Anthropic(base_url=self.base, api_key="unused", max_retries=0)
        with contextlib.redirect_stdout(io.StringIO()):
            with client.messages.stream(**ask()) as stream:
                text = "".join(stream.text_stream)
        self.assertEqual(text, "tick " * 6)


if __name__ == "__main__":
    unittest.main()
