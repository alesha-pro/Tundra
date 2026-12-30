# SPDX-License-Identifier: MIT
"""The opt-in agent mode (serve/agent_template.py): the default is untouched, the clock keeps the prompt cache of every
model family, the working rules follow the tools, and the levels reach all three APIs.

No GPU and no model: a mock engine writes scripted text, the clock is fixed, and the prompts are the real chat
templates in this repository. Muse-Glimmer's template is not in the repository, so a short one of the same shape
stands in for it.

    python -m pytest serve/test_agent_template.py
"""
from __future__ import annotations

import contextlib
import hashlib
import http.client
import importlib.util
import io
import json
import re
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

import modular_flags as mf  # noqa: E402
from serve import agent_template as A  # noqa: E402
from serve import modular_env  # noqa: E402
from serve.frontend import ChatTemplate, use_family  # noqa: E402
from serve.server import ByteTokenizer, EngineDied, EngineNonFinite, MockEngine, Service, serve  # noqa: E402

START = datetime(2026, 3, 4, 5, 6, 7, tzinfo=timezone.utc)
CLOCK_1 = "Current time: 2026-03-04 05:06:07 Wednesday (UTC)\nAgent step: 1\n"

MUSE = """\
{{- bos_token -}}
{%- for m in messages -%}
{%- if m.role == 'assistant' -%}
{%- if m.reasoning_content -%}<|start|>assistant to=self<|message|>{{ m.reasoning_content | trim }}<|eom|>{%- endif -%}
{%- for c in m.tool_calls or [] -%}
<|start|>assistant to={{ c.function.name }}<|message|><atem:function_calls>
<atem:invoke name="{{ c.function.name }}">
{% for k, v in c.function.arguments.items() %}<atem:parameter name="{{ k }}">{{ v }}</atem:parameter>
{% endfor %}</atem:invoke>
</atem:function_calls><|eot|>
{%- else -%}<|start|>assistant to=user<|message|>{{ m.content }}<|eot|>{%- endfor -%}
{%- elif m.role == 'tool' -%}<|start|>tool {{ m.name }}<|message|>{{ m.content }}<|eot|>
{%- else -%}<|start|>{{ m.role }}<|message|>{{ m.content }}
{%- if m.role == 'system' and tools %}

Reasoning strength: {{ reasoning_effort }}. {{ tools | tojson }}{%- endif -%}<|eot|>
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<|start|>assistant{%- endif -%}
"""

#: name: (family of Service.set_family, template, the engine's mark, end of a turn, the opener the model writes itself)
FAMILIES = {
    "Flash-Next": (None, "serve/chat_template.jinja", None, "<|im_end|>", ""),
    "Qwen4": ("qwen4", "tests/data/qwen4/chat_template.jinja", None, "<|im_end|>", ""),
    "DeepSeek-V4-Flash": ("deepseek41", "serve/fixtures/deepseek41/chat_template.jinja", None, "<｜end▁of▁sentence｜>", ""),
    "Hy4.1-Flash": ("hy4", "tests/data/hy4/chat_template.jinja", "hy4_engine", "<｜hy_end:opensource｜>", ""),
    "Hy4.1-Flash GGUF": ("hy4-flash", "serve/fixtures/hy4_flash/chat_template.jinja", None, "<｜hy_end:6124c78e｜>", ""),
    "Inkling-2-Mini": ("inkling2", "tests/data/inkling/chat_template.jinja", "inkling_engine",
                       "<|content_model_end_sampling|>", "<|message_model|><|content_thinking|>"),
    "Mistral 5 Nano": ("nemochonk", "tests/data/nemochonk/chat_template.jinja", "nemochonk_engine", "</s>", "[THINK]"),
    "Ling": ("ling32", "tests/data/ling32/chat_template.jinja", "ling32_engine", "<|role_end|>", ""),
    "Muse-Glimmer": ("muse", None, "muse_engine", "<|eot|>", " to=self<|message|>"),
}


def openai_tool(name):
    return {"type": "function", "function": {"name": name, "description": name, "parameters": {
        "type": "object", "properties": {"command": {"type": "string"}}}}}


def anthropic_tool(name):
    return {"name": name, "description": name, "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}}


CLAUDE_CODE = ("Bash", "BashOutput", "KillShell", "Read", "Edit", "MultiEdit", "Write", "NotebookEdit", "Glob", "Grep", "TodoWrite",
               "WebFetch", "WebSearch", "Task")
OPENCODE = ("bash", "read", "edit", "write", "glob", "grep", "list", "webfetch", "todowrite", "task")


class Engine(MockEngine):
    """The mock engine that keeps every prompt it was given."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.prompts = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        self.sampling = dict(sampling or {})
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class Server:
    """One family served over HTTP. Every request reads a clock that moved on by 61 seconds."""

    def __init__(self, name="Flash-Next", **settings):
        family, path, mark, self.end, self.opener = FAMILIES[name]
        self.tmp = tempfile.TemporaryDirectory()
        if path is None:
            path = Path(self.tmp.name) / "muse.jinja"
            path.write_text(MUSE, encoding="utf-8")
        self.tok = ByteTokenizer()
        self.engine = Engine(self.tok, "", max_context=65536)
        if mark:
            setattr(self.engine, mark, True)
        with contextlib.redirect_stdout(io.StringIO()):
            self.svc = Service(self.engine, self.tok, ChatTemplate(TERMINAL / path))
            self.svc.set_family(family)
        self.svc.agent = A.Settings(**settings)
        self.time = START
        self.svc.agent_now = self.tick
        self.httpd = serve(self.svc, port=0)

    def tick(self):
        now, self.time = self.time, self.time + timedelta(seconds=61)
        return now

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()
        use_family(None)

    def script(self, *texts):
        self.engine.scripts = [self.tok.encode(t, parse_special=True) for t in texts]
        self.engine.script, self.engine.turns = self.engine.scripts[0], 0

    def raw(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=60)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                c.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                r = c.getresponse()
                return r.status, r.read().decode()
        finally:
            c.close()

    def post(self, path, body):
        status, text = self.raw(path, body)
        assert status == 200, text
        return json.loads(text)

    def chat(self, body):
        return self.post("/v1/chat/completions", body)["choices"][0]["message"]

    def prompt(self, at=-1) -> str:
        return self.tok.decode(self.engine.prompts[at])

    def native(self, body, answer) -> str:
        """What the model writes for `answer` in its template's own form, without the thinking opener and the end."""
        saved, self.svc.agent = self.svc.agent, A.OFF
        try:
            kept = {**body, "chat_template_kwargs": {"preserve_thinking": True}}
            before = self.svc.tok.decode(self.post("/tokenize", body)["tokens"])
            after = self.svc.tok.decode(self.post("/tokenize", {**kept, "messages": [
                *body["messages"], {"role": "assistant", **answer}, follow(answer, "NEXT")]})["tokens"])
        finally:
            self.svc.agent = saved
        assert after.startswith(before), (before[-200:], after[len(before) - 40:])
        text = after[len(before):].partition(self.end)[0]
        assert text.startswith(self.opener), text
        return text[len(self.opener):]


def follow(answer, text):
    calls = answer.get("tool_calls")
    return {"role": "tool", "tool_call_id": calls[0]["id"], "content": text} if calls else {"role": "user", "content": text}


def bash_call(at):
    return [{"id": f"call_{at}", "type": "function", "function": {"name": "Bash", "arguments": json.dumps({"command": f"ls {at}"})}}]


def body_of(**extra):
    return {"tools": [openai_tool("Bash")], "messages": [{"role": "system", "content": "House rules."},
                                                         {"role": "user", "content": "List the files."}], **extra}


# --------------------------------------------------------------------------------------------- default off
#: SHA-256 of what `parity()` collects, taken on cbae35cad (and the same on 735c6c378) by the same function, without this feature.
BASE_PARITY = "e9005fe5c1434436162f68ffac020c36871c8f26ff1c8258d09c1321c2ec27db"


def parity(names=tuple(FAMILIES)) -> str:
    """Prompts and payloads of every family and API without the agent mode, as one hash. Ids and times are cut out."""
    out = []
    for name in names:
        with Server(name) as s:
            for effort in (None, "none", "minimal", "low", "high", "bogus"):
                extra = {} if effort is None else {"reasoning_effort": effort}
                for stream in (False, True):
                    s.script(s.opener + "Plan.\n</think>\n\nDone.")
                    history = body_of(**extra, stream=stream)
                    history["messages"] += [{"role": "assistant", "content": "Ok.", "reasoning_content": CLOCK_1 + "Old plan."},
                                            {"role": "user", "content": "Go on."}]
                    turns = [("/v1/chat/completions", history), ("/tokenize", history),
                             ("/v1/responses", {"input": "Hello", "stream": stream, **({"reasoning": {"effort": effort}} if effort else {})}),
                             ("/v1/messages", {"max_tokens": 4096, "system": "House rules.", "messages": [{"role": "user", "content": "Hello"}],
                                               "tools": [anthropic_tool("Bash")], "stream": stream, **extra}),
                             ("/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "Hello"}]})]
                    for path, body in turns:
                        before = len(s.engine.prompts)
                        status, text = s.raw(path, body)
                        text = re.sub(r'"(id|created|created_at|item_id|call_id|system_fingerprint|completed_at)": ("[^"]*"|[\d.]+)', r'"\1": 0', text)
                        text = re.sub(r'"timings": \{[^{}]*\}|"[a-z_]*(?:_ms|_s|per_second)": [\d.e-]+', "", text)
                        out.append(json.dumps([name, path, status, text, [s.tok.decode(p) for p in s.engine.prompts[before:]]]))
    return hashlib.sha256("\n".join(out).encode()).hexdigest()


class DefaultOffTests(unittest.TestCase):
    def test_prompts_and_payloads_are_those_of_the_base(self):
        self.assertEqual(parity(), BASE_PARITY)

    def test_an_unused_plan_leaves_the_request_alone(self):
        for body in ({}, {"reasoning_effort": "minimal"}, {"reasoning_effort": "bogus"}, {"agent_template": None, "clock_inject": "maybe"},
                     {"chat_template_kwargs": {"agent_template": "off", "clock_inject": 0, "reasoning_effort": "brainstorm"}}):
            for api in ("openai", "responses", "anthropic"):
                made, plan = A.plan(body, api)
                self.assertIs(made, body)
                self.assertIsNone(plan)

    def test_a_switch_that_says_off_gives_the_base_prompt(self):
        with Server() as s:
            s.script("x</think>y")
            for extra in ({}, {"agent_template": False}, {"clock_inject": "off"}, {"agent_template": "nonsense"}):
                s.chat(body_of(**extra))
            self.assertEqual(len({s.prompt(i) for i in range(4)}), 1)

    def test_a_mode_word_without_the_agent_mode_is_refused_as_before(self):
        with Server() as s:
            self.assertEqual(s.raw("/v1/chat/completions", body_of(reasoning_effort="brainstorm"))[0], 400)


# --------------------------------------------------------------------------------------------- the clock
class ClockTests(unittest.TestCase):
    def test_the_block(self):
        self.assertEqual(A.clock_text(1, START), CLOCK_1)
        east = datetime(2026, 3, 5, 1, 6, 7, tzinfo=timezone(timedelta(hours=20)))
        self.assertEqual(A.clock_text(1, east), CLOCK_1)
        self.assertEqual(A.clock_text(1, START.replace(tzinfo=None)), CLOCK_1)
        self.assertRegex(A.clock_text(7), r"\ACurrent time: \d{4}-\d\d-\d\d \d\d:\d\d:\d\d \w+day \(UTC\)\nAgent step: 7\n\Z")
        self.assertEqual(A.step_of(A.clock_text(12, START) + "text"), 12)
        self.assertIsNone(A.step_of("Agent step: 12"))

    def loop(self, s, *, tools, turns=3, echo=lambda reasoning: reasoning, think=True):
        """An agent loop with thinking. Returns, for each turn, (the prompt, what the model wrote, the message)."""
        body, seen = body_of(reasoning_effort="high"), []
        if not tools:
            body.pop("tools")
        for k in range(1, turns + 1):
            answer = {"reasoning_content": f"Plan {k}.", "content": "" if tools else f"Answer {k}."}
            if tools:
                answer["tool_calls"] = bash_call(k)
            written = s.native(body_of(reasoning_effort="high"), answer)
            if think is not True:                           # nothing is written between the clock and the end of the thinking
                self.assertTrue(written.startswith(f"Plan {k}."), written)
                written = written[len(f"Plan {k}."):]
                written = written if think == "blank" else written.lstrip("\n")
            s.script(written)
            got = s.chat(body)
            seen.append((s.prompt(), written, got))
            back = {"role": "assistant", "content": got.get("content") or "", "reasoning_content": echo(got.get("reasoning_content"))}
            if back["reasoning_content"] is None:
                back.pop("reasoning_content")
            if got.get("tool_calls"):
                back["tool_calls"] = got["tool_calls"]
            body["messages"] = [*body["messages"], back, follow(back, f"Result {k}.")]
        return seen

    def check(self, s, seen, *, whole=True):
        for k, (prompt, written, got) in enumerate(seen, 1):
            clock = A.clock_text(k, START + timedelta(seconds=61 * (k - 1)))
            self.assertTrue(prompt.endswith(s.opener + clock), prompt[-200:])
            self.assertEqual(prompt.count("Current time:"), k)
            self.assertNotIn("Query:", prompt)
            self.assertTrue(got["reasoning_content"].startswith(clock), got)
            if k < len(seen):
                following = seen[k][0]
                cached = prompt + (written if whole else "")
                self.assertTrue(following.startswith(cached), (cached[-300:], following[len(prompt) - 100:len(prompt) + 300]))
                self.assertGreater(len(following), len(cached))

    def test_each_turn_extends_the_cached_prompt_in_every_family(self):
        for name in FAMILIES:
            for tools in (True, False):
                with self.subTest(family=name, tools=tools), Server(name, clock=True) as s:
                    self.check(s, self.loop(s, tools=tools))

    def test_with_the_working_rules_too(self):
        for name in FAMILIES:
            with self.subTest(family=name), Server(name, template=True) as s:
                seen = self.loop(s, tools=True)
                self.check(s, seen)
                for prompt, _, _ in seen:
                    self.assertEqual(prompt.count("# Working rules"), 1)
                    self.assertLess(prompt.index("# Working rules"), prompt.index("Current time:"))

    def test_the_clock_is_not_in_the_system_message(self):
        for settings in ({"clock": True}, {"template": True}):
            for effort in ("high", "none"):
                with self.subTest(settings=settings, effort=effort), Server(**settings) as s:
                    s.script("x</think>y")
                    s.chat(body_of(reasoning_effort=effort))
                    system = s.prompt().partition("<|im_end|>")[0]
                    self.assertIn("House rules.", system)
                    self.assertNotIn("Current time", system)

    def test_a_client_that_trims_the_reasoning_keeps_the_prefix(self):
        for name in FAMILIES:
            with self.subTest(family=name), Server(name, clock=True) as s:
                self.check(s, self.loop(s, tools=True, echo=lambda r: "\n" + r.strip()))

    def test_a_client_that_drops_the_reasoning_gets_it_restored(self):
        for name in FAMILIES:
            with self.subTest(family=name), Server(name, clock=True) as s:
                self.check(s, self.loop(s, tools=True, echo=lambda r: None))

    def test_a_turn_that_closes_the_thinking_at_once_keeps_the_prefix(self):
        """The model writes nothing after the clock: no newline may appear between it and the end of the thinking."""
        for name in FAMILIES:
            for tools in (True, False):
                for echo in (lambda r: r, lambda r: r.strip(), lambda r: None):
                    with self.subTest(family=name, tools=tools), Server(name, clock=True) as s:
                        self.check(s, self.loop(s, tools=tools, echo=echo, think=False))

    def test_a_blank_line_after_the_clock_is_the_models_own(self):
        with Server(clock=True) as s:
            for echo in (lambda r: r, lambda r: None):
                s.time = START
                self.check(s, self.loop(s, tools=True, echo=echo, think="blank"))

    def test_a_repeated_call_gets_the_reasoning_of_its_own_step(self):
        with Server(clock=True) as s:
            call = "\n</think>\n\n<tool_call>\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
            body = body_of()
            for k in (1, 2, 3, 4, 5):
                s.script(f"Plan {k}." + call)
                got = s.chat(body)
                back = {"role": "assistant", "content": "", "tool_calls": got["tool_calls"]}
                body["messages"] = [*body["messages"], back, follow(back, "The same result.")]
            for k in (1, 2, 3, 4):
                self.assertTrue(s.prompt(k).startswith(s.prompt(k - 1) + f"Plan {k}." + call))

    def test_reasoning_that_is_only_the_clock(self):
        text = A.clock_text(1, START)
        for sent in (text, text.strip()):
            hidden, restore = A.hide_clocks([{"role": "assistant", "content": "a", "reasoning_content": sent}])
            self.assertNotIn("Current time", hidden[0]["reasoning_content"])
            self.assertEqual(restore("<think>" + hidden[0]["reasoning_content"].strip() + "</think>"), f"<think>{text}</think>")
        plain = [{"role": "user", "content": text}, {"role": "assistant", "reasoning_content": "I see " + text}]
        self.assertIs(A.hide_clocks(plain)[0], plain)

    def test_without_thinking_the_reminder_ends_the_last_message(self):
        for name in FAMILIES:
            if name == "Muse-Glimmer":
                continue                                    # its template has no way to switch the thinking off
            with self.subTest(family=name), Server(name, clock=True) as s:
                body = body_of(reasoning_effort="none")
                prompts, plain = [], []
                for k in (1, 2, 3):
                    s.script("Fine.")
                    got = s.chat(body)
                    self.assertFalse(got.get("reasoning_content"))
                    prompts.append(s.prompt())
                    s.svc.agent = A.OFF
                    s.chat(body)
                    plain.append(s.prompt())
                    s.svc.agent = A.Settings(clock=True)
                    clock = A.clock_text(k, START + timedelta(seconds=61 * (k - 1))).rstrip("\n")
                    self.assertEqual(prompts[-1].count("Current time:"), 1)
                    # The base prompt, plus the reminder right after the last message's text.
                    self.assertEqual(prompts[-1].replace("\n\n" + clock, ""), plain[-1])
                    shared = prompts[-1].index("\n\n" + clock)
                    self.assertEqual(prompts[-1][:shared], plain[-1][:shared])
                    body["messages"] = [*body["messages"], {"role": "assistant", "content": f"Answer {k}."}, {"role": "user", "content": f"More {k}."}]
                for k in (0, 1):                            # the system message and all earlier turns stay in the cache
                    kept = prompts[k][:prompts[k].index("\n\nCurrent time:")]
                    self.assertIn("House rules.", kept)
                    self.assertTrue(prompts[k + 1].startswith(kept))

    def test_a_template_without_a_think_token_gets_the_reminder(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plain.jinja"
            path.write_text("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n")
            tok = ByteTokenizer()
            svc = Service(MockEngine(tok, "x"), tok, ChatTemplate(path))
            svc.agent_now = lambda: START
            ids = svc.prepare([{"role": "user", "content": "Hi"}], None, {A.CLOCK_KEY: True})[0]
            self.assertEqual(tok.decode(ids), "<|im_start|>user\nHi\n\n" + CLOCK_1.strip() + "<|im_end|>\n<|im_start|>assistant")
            self.assertIsNone(svc.embeddings.seed)

    def test_the_callers_messages_are_not_changed(self):
        messages = [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]
        out = A.with_reminder(messages, CLOCK_1)
        self.assertEqual(messages, [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}])
        self.assertEqual(out[0]["content"][-1]["text"], "\n\n" + CLOCK_1.strip())

    def test_a_continued_reply_gets_no_clock(self):
        with Server(template=True) as s:
            s.script(" more")
            s.chat({**body_of(continue_final_message=True, add_generation_prompt=False),
                    "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Well"}]})
            self.assertNotIn("Current time", s.prompt())

    def test_the_request_can_still_drop_earlier_reasoning(self):
        self.assertEqual(A.keep_reasoning({"preserve_thinking": False}), {"preserve_thinking": False})
        self.assertIs(A.keep_reasoning({}, drop_switch=True)["drop_thinking"], False)
        self.assertIs(A.keep_reasoning({"preserve_thinking": False}, drop_switch=True)["drop_thinking"], True)

    def test_the_seed_never_reaches_a_raw_completion(self):
        with Server(clock=True) as s:
            s.script("x</think>y")
            s.chat(body_of())
            s.script("plain")
            got = s.post("/v1/completions", {"prompt": "Once"})
            self.assertEqual((got["choices"][0]["text"], s.prompt()), ("plain", "Once"))


# --------------------------------------------------------------------------------------------- the rules
class RulesTests(unittest.TestCase):
    def test_tools_are_read_from_their_names(self):
        everything = {"shell", "write", "web"}
        cases = [(CLAUDE_CODE, everything), (OPENCODE, everything), (("Read", "Glob", "Grep", "LS", "TodoWrite"), set()), ((), set()),
                 (("BashOutput", "KillShell"), set()), (("exec_command", "apply_patch"), {"shell", "write"}),
                 (("run_shell_command", "write_file", "google_web_search"), everything), (("str_replace_based_edit_tool",), {"write"}),
                 (("mcp__filesystem__write_file",), {"write"}), (("mcp__github__create_or_update_file",), set()),
                 (("mcp__exa__web_search",), {"web"}), (("get_weather", "update_plan", "send_message"), set())]
        for names, want in cases:
            for shape in (openai_tool, anthropic_tool):
                with self.subTest(names=names, shape=shape.__name__):
                    self.assertEqual(A.capabilities([shape(n) for n in names]), want)
        for name in ("search", "Search", "fetch", "mcp__codebase__search", "mcp__github__search", "mcp__git__fetch"):
            self.assertEqual(A.capabilities([{"name": name, "description": "Search the code", "input_schema": {}}]), set(), name)
        for tool in ({"name": "search", "description": "Search the web."}, {"name": "mcp__exa__search"}, {"name": "mcp__brave-search__search"},
                     {"name": "fetch", "parameters": {"type": "object", "properties": {"url": {"type": "string"}}}}):
            self.assertEqual(A.capabilities([tool]), {"web"}, tool)
        self.assertEqual(A.capabilities([{"type": "web_search_20250305"}, {"type": "bash_20250124", "name": "bash"}, None]), {"web", "shell"})

    def test_a_missing_tool_is_never_made_up(self):
        text = A.rules("medium", [])
        for line in ("Shell: not available. Never claim", "File changes: not available.", "Web: not available. Never make up"):
            self.assertIn(line, text)
        text = A.rules("medium", [openai_tool(n) for n in OPENCODE])
        self.assertNotIn("not available", text)
        self.assertIn("Run the code or the tests before you say that something works", text)

    def test_every_level(self):
        self.assertEqual(len({A.rules(e) for e in A.EFFORTS}), len(A.EFFORTS))
        for effort, words in {"none": "without a reasoning phase", "low": "brief", "medium": "Balance", "high": "edge cases",
                              "xhigh": "ledger of verified facts", "max": "counterexamples", "chat": "not a coding task",
                              "brainstorm": "tradeoffs and risks"}.items():
            self.assertIn(words, A.rules(effort))
        self.assertIn("in a notes file", A.rules("xhigh", [openai_tool("write")]))
        self.assertIn("in your thinking", A.rules("xhigh", [openai_tool("bash")]))

    def test_the_rules_are_short_and_stable(self):
        for effort in A.EFFORTS:
            text = A.rules(effort, [openai_tool(n) for n in CLAUDE_CODE], clock=True)
            self.assertLess(len(text), 1500)
            self.assertEqual(text, A.rules(effort, [anthropic_tool(n) for n in CLAUDE_CODE], clock=True))
            self.assertNotRegex(text, r"\d{4}|[\u2013\u2014]")

    def test_they_follow_the_clients_system_text(self):
        got, inserted = A.with_rules([{"role": "system", "content": "Mine.\n"}, {"role": "user", "content": "Hi"}], "RULES")
        self.assertEqual((got[0]["content"], len(got), inserted), ("Mine.\n\nRULES", 2, False))
        got, inserted = A.with_rules([{"role": "user", "content": "Hi"}], "RULES")
        self.assertEqual((got[0], inserted), ({"role": "system", "content": "RULES"}, True))
        plan = A.Plan(template=True)
        for sent, want in (({"messages": 1}, {"messages": 2}), ({"message": 0, "chars": 1}, {"message": 1, "chars": 1}), ({"tokens": 5}, {"tokens": 5})):
            self.assertEqual(plan.apply([{"role": "user", "content": "Hi"}], None, {}, {"strata_prefix": sent})[2]["strata_prefix"], want)


# --------------------------------------------------------------------------------------------- the levels
class EffortTests(unittest.TestCase):
    ON = A.Settings(template=True)

    def level(self, body, api="openai", settings=ON, default=None, **kw):
        made, plan = A.plan(body, api, settings, default, **kw)
        return made, plan.effort

    def test_words(self):
        self.assertEqual([A.effort_word(w) for w in ("minimal", "none", "off", False, " HIGH ", "auto", "", None, "bogus", 7)],
                         ["low", "none", "none", "none", "high", None, None, None, None, None])
        self.assertEqual([A.native_effort(w) for w in A.EFFORTS],
                         ["none", "low", "medium", "high", "xhigh", "max", "low", "medium"])

    def test_every_word_reaches_every_api(self):
        for word in (*A.EFFORTS, "minimal"):
            want = A.effort_word(word)
            for api in ("openai", "responses", "anthropic"):
                for body in ({"reasoning_effort": word}, {"chat_template_kwargs": {"reasoning_effort": word}}):
                    made, effort = self.level(body, api)
                    self.assertEqual(effort, want)
                    native = A.native_effort(want)
                    if api == "openai":
                        self.assertEqual(made["reasoning_effort"], native)
                    elif api == "responses":
                        self.assertEqual(made["reasoning"]["effort"], native)
                    else:
                        self.assertEqual(made.get("thinking") if native == "none" else made["output_config"],
                                         {"type": "disabled"} if native == "none" else {"effort": native})

    def test_what_decides(self):
        self.assertEqual(self.level({})[1], "medium")
        self.assertEqual(self.level({"reasoning_effort": "bogus"}), ({"reasoning_effort": "medium"}, "medium"))
        self.assertEqual(self.level({"reasoning_effort": "bogus"}, default="high")[1], "high")
        self.assertEqual(self.level({"reasoning_effort": "low"}, default="high")[1], "low")
        self.assertEqual(self.level({"reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "max"}})[1], "max")
        self.assertEqual(self.level({"reasoning_effort": "max", "chat_template_kwargs": {"enable_thinking": False}})[1], "none")
        self.assertEqual(self.level({"reasoning": {"effort": "xhigh"}}, "responses")[1], "xhigh")
        self.assertEqual(self.level({"output_config": {"effort": "max"}}, "anthropic")[1], "max")
        self.assertEqual(self.level({"thinking": {"type": "disabled"}, "output_config": {"effort": "max"}}, "anthropic")[1], "none")
        self.assertEqual(self.level({}, "anthropic", think_unasked=False)[1], "none")
        for api in ("openai", "responses", "anthropic"):
            self.assertEqual(self.level({"enable_thinking": False, "reasoning_effort": "high"}, api)[1], "none")
        on = {"chat_template_kwargs": {"enable_thinking": True}}
        self.assertEqual(self.level({**on, "reasoning_effort": "none"}), ({"chat_template_kwargs": {}, "reasoning_effort": "none"}, "none"))
        self.assertEqual(self.level(on, default="none"), ({**on, "reasoning_effort": "medium"}, "medium"))
        budget = {"thinking": {"type": "enabled", "budget_tokens": 1024}}
        self.assertEqual(self.level(budget, "anthropic", budget_level=lambda n: "low"), (budget, "low"))
        self.assertEqual(self.level({"reasoning_effort": 70}), ({"reasoning_effort": 70}, "medium"))     # DeepSeek's number stays

    def test_a_request_switches_the_mode(self):
        for on in ({"agent_template": True}, {"chat_template_kwargs": {"agent_template": "on"}}):
            plan = A.plan(on, "openai")[1]
            self.assertTrue(plan.template and plan.clock)
        self.assertEqual(A.plan({"agent_template": "off", "clock_inject": 1}, "openai", self.ON)[1], A.Plan(clock=True))
        self.assertFalse(A.plan({"clock_inject": False}, "openai", self.ON)[1].clock)
        self.assertFalse(A.plan({}, "openai", A.Settings(True, False))[1].clock)
        self.assertIsNone(A.plan({"agent_template": False}, "openai", self.ON)[1])

    def test_every_level_renders_in_every_family(self):
        for name in FAMILIES:
            with self.subTest(family=name), Server(name, template=True) as s:
                for word in (*A.EFFORTS, "minimal", "bogus"):
                    s.script("x")
                    s.chat(body_of(reasoning_effort=word))
                    want = A.effort_word(word) or "medium"
                    self.assertIn(f"# {'Mode' if want in A.MODES else 'Effort'}: {want}\n", s.prompt())
                    seeded = s.prompt().endswith(CLOCK_1[-14:])
                    self.assertEqual(seeded, want != "none" or name == "Muse-Glimmer", (word, s.prompt()[-200:]))


# --------------------------------------------------------------------------------------------- the three APIs
class ApiTests(unittest.TestCase):
    TEXT = "Look first.\n</think>\n\nDone."

    def deltas(self, raw, pick):
        out = []
        for line in raw.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                got = pick(json.loads(line[6:]))
                if got:
                    out.append(got)
        return "".join(out)

    def test_openai_whole_and_streamed(self):
        with Server(template=True) as s:
            for stream in (False, True):
                s.time = START
                s.script(self.TEXT)
                body = body_of(reasoning_effort="high", stream=stream)
                if stream:
                    raw = s.raw("/v1/chat/completions", body)[1]
                    got = {k: self.deltas(raw, lambda e: e["choices"] and e["choices"][0]["delta"].get(k)) for k in ("reasoning_content", "content")}
                else:
                    got = s.chat(body)
                self.assertEqual(got["reasoning_content"].strip(), CLOCK_1 + "Look first.")
                self.assertEqual(got["content"], "Done.")
                self.assertTrue(s.prompt().endswith("<think>\n" + CLOCK_1))

    def test_logprobs_stay_with_their_text(self):
        with Server(clock=True) as s:
            s.script(self.TEXT)
            got = s.post("/v1/chat/completions", body_of(logprobs=True, top_logprobs=0))["choices"][0]
            self.assertTrue(got["message"]["reasoning_content"].startswith(CLOCK_1))
            self.assertNotIn("Current time", json.dumps(got.get("logprobs")))

    def test_anthropic_whole_and_streamed_and_counted(self):
        with Server(template=True) as s:
            body = {"max_tokens": 4096, "messages": [{"role": "user", "content": "Hi"}], "tools": [anthropic_tool(n) for n in CLAUDE_CODE],
                    "output_config": {"effort": "max"}}
            s.script(self.TEXT)
            blocks = s.post("/v1/messages", body)["content"]
            self.assertEqual([b["type"] for b in blocks], ["thinking", "text"])
            self.assertEqual(blocks[0]["thinking"].strip(), CLOCK_1 + "Look first.")
            first = s.prompt()
            self.assertIn("# Effort: max", first)
            self.assertNotIn("not available", first)
            self.assertEqual(s.post("/v1/messages/count_tokens", {k: v for k, v in body.items() if k != "max_tokens"})["input_tokens"],
                             len(s.engine.prompts[-1]))
            follow_up = {**body, "messages": [*body["messages"], {"role": "assistant", "content": blocks}, {"role": "user", "content": "And now?"}]}
            s.script(self.TEXT)
            raw = s.raw("/v1/messages", {**follow_up, "stream": True})[1]
            self.assertTrue(s.prompt().startswith(first + self.TEXT), s.prompt()[len(first) - 200:])
            thinking = self.deltas(raw, lambda e: e.get("delta", {}).get("thinking"))
            self.assertRegex(thinking, r"\ACurrent time: 2026-03-04 05:\d\d:\d\d Wednesday \(UTC\)\nAgent step: 2\nLook first\.")

    def test_anthropic_deferred_tools_count_as_present(self):
        with Server(template=True) as s:
            s.script(self.TEXT)
            s.post("/v1/messages", {"max_tokens": 64, "messages": [{"role": "user", "content": "Hi"}],
                                    "tools": [anthropic_tool("Bash"), {**anthropic_tool("WebSearch"), "defer_loading": True}]})
            self.assertIn("Web: available", s.prompt())
            self.assertIn("Shell: available", s.prompt())

    def test_responses_whole_and_streamed(self):
        with Server(template=True) as s:
            for stream in (False, True):
                s.time = START
                s.script(self.TEXT)
                body = {"input": "Hi", "reasoning": {"effort": "brainstorm"}, "stream": stream}
                if stream:
                    text = self.deltas(s.raw("/v1/responses", body)[1], lambda e: "reasoning" in e["type"] and e.get("delta"))
                else:
                    got = s.post("/v1/responses", body)
                    self.assertEqual(got["reasoning"]["effort"], "brainstorm")
                    text = json.loads(json.dumps(got["output"][0]))["content"][0]["text"]
                self.assertEqual(text.strip(), CLOCK_1 + "Look first.")
                self.assertIn("# Mode: brainstorm", s.prompt())

    def test_tokenize_counts_the_prompt_the_model_reads(self):
        with Server(template=True) as s:
            s.script(self.TEXT)
            s.chat(body_of())
            self.assertEqual(s.post("/tokenize", body_of())["count"], len(s.engine.prompts[-1]))

    def test_tokenize_counts_a_forced_call(self):
        for name in FAMILIES:
            for effort in ("high", "none"):
                if (name, effort) == ("Muse-Glimmer", "none"):
                    continue                                # its template has no way to switch the thinking off
                with self.subTest(family=name, effort=effort), Server(name, clock=True) as s:
                    body = body_of(tool_choice="required", reasoning_effort=effort)
                    s.script("x")
                    s.raw("/v1/chat/completions", body)
                    s.time = START
                    self.assertEqual(s.tok.decode(s.post("/tokenize", body)["tokens"]), s.prompt(0))

    def test_a_count_leaves_no_clock_behind(self):
        with Server(clock=True) as s:
            svc, messages = s.svc, [{"role": "user", "content": "Hi"}]
            svc.encode_prompt(messages, None, {A.CLOCK_KEY: True}, store=False)
            self.assertIsNone(getattr(svc.embeddings, "seed", None))
            svc.prepare(messages, None, {A.CLOCK_KEY: True}, 64)
            kept = svc.embeddings.seed
            self.assertIn("05:07:08", kept)
            svc.encode_prompt(messages, None, {A.CLOCK_KEY: True}, store=False)
            with mock.patch.object(svc.prompts, "encode", side_effect=RuntimeError("no")), self.assertRaises(RuntimeError):
                svc.encode_prompt([{"role": "user", "content": "Other"}], None, {A.CLOCK_KEY: True}, store=False)
            self.assertEqual(svc.embeddings.seed, kept)

    def test_none_wins_over_a_leftover_enable_thinking(self):
        for name in FAMILIES:
            if name == "Muse-Glimmer":
                continue
            for extra in ({"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": True}}, {"enable_thinking": False}):
                with self.subTest(family=name, extra=extra), Server(name, template=True) as s:
                    s.script("Done.")
                    self.assertFalse(s.chat(body_of(**extra)).get("reasoning_content"))
                    self.assertIn("# Effort: none", s.prompt())
                    self.assertFalse(s.prompt().endswith("Agent step: 1\n"))

    def test_none_switches_the_thinking_off(self):
        with Server(template=True) as s:
            s.script("Done.")
            got = s.chat(body_of(reasoning_effort="none"))
            self.assertEqual((got["content"], got.get("reasoning_content")), ("Done.", None))
            self.assertIn("Agent step: 1<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", s.prompt())

    def test_a_forced_call_waits_for_the_thinking(self):
        with Server(clock=True) as s:
            s.script("Look.\n</think>", "\nls\n</parameter>\n</function>\n</tool_call>")
            s.chat(body_of(tool_choice={"type": "function", "function": {"name": "Bash"}}))
            self.assertTrue(s.prompt(0).endswith("<think>\n" + CLOCK_1))
        with Server("Inkling-2-Mini", clock=True) as s:
            s.script('{"name":"Bash","args":{"command":"ls"}}<|end_message|>')
            s.chat(body_of(tool_choice="required"))
            self.assertIn("\n\n" + CLOCK_1.strip() + "<|end_message|>", s.prompt())


# --------------------------------------------------------------------------------------------- the clock on the wire
class StreamTests(unittest.TestCase):
    """The clock is in the prompt before the engine reads it, but the client hears nothing before the first token."""

    TEXT = "Look first.\n</think>\n\nDone."
    ROUTES = {"/v1/chat/completions": body_of(stream=True),
              "/v1/responses": {"input": "Hi", "stream": True, "reasoning": {"effort": "high"}},
              "/v1/messages": {"max_tokens": 4096, "stream": True, "messages": [{"role": "user", "content": "Hi"}],
                               "output_config": {"effort": "high"}}}

    def test_a_prompt_that_fails_sends_no_reasoning(self):
        def fail(error):
            def generate(ids, max_new, sampling, cancel, embeddings=None):
                yield None                                  # the prompt is being read
                if error is not None:
                    raise error
                cancel.set()
            return generate
        for path, body in self.ROUTES.items():
            for error in (EngineDied("the engine ended"), ValueError("the prompt is too long"), EngineNonFinite("non-finite logits"), None):
                with self.subTest(path=path, error=type(error).__name__), Server(template=True) as s:
                    s.engine.generate = fail(error)
                    self.assertNotIn("Current time", s.raw(path, body)[1])

    def test_a_pass_sent_again_carries_the_clock_once(self):
        with Server(clock=True) as s:
            s.script(self.TEXT)
            whole, calls = s.engine.generate, []

            def generate(*a, **k):
                calls.append(1)
                if len(calls) == 1:
                    raise EngineNonFinite("non-finite logits")
                yield from whole(*a, **k)
            s.engine.generate = generate
            text = s.raw("/v1/chat/completions", self.ROUTES["/v1/chat/completions"])[1]
            self.assertEqual((len(calls), text.count("Current time")), (2, 1))

    def test_nothing_is_sent_before_the_first_token(self):
        for path, body in self.ROUTES.items():
            with self.subTest(path=path), Server(template=True) as s:
                reading, read, seen = threading.Event(), threading.Event(), []
                s.script(self.TEXT)
                whole = s.engine.generate

                def generate(*a, **k):
                    yield None
                    reading.set()
                    read.wait(30)
                    yield from whole(*a, **k)
                s.engine.generate = generate
                c = http.client.HTTPConnection("127.0.0.1", s.httpd.server_address[1], timeout=30)

                def client():
                    with contextlib.redirect_stdout(io.StringIO()):
                        c.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                        for line in c.getresponse():
                            seen.append((read.is_set(), line.decode()))
                t = threading.Thread(target=client)
                t.start()
                self.assertTrue(reading.wait(30))
                t.join(0.3)                                 # time for a chunk that should not be there
                read.set()
                t.join(30)
                c.close()
                clock = [after for after, line in seen if "Current time" in line]
                self.assertTrue(clock and all(clock), seen[:6])

    def test_the_events_start_after_the_engine(self):
        with Server(clock=True) as s:
            order, whole = [], s.engine.generate
            s.script(self.TEXT)

            def generate(*a, **k):
                order.append("prompt")
                for t in whole(*a, **k):
                    order.append("token")
                    yield t
            s.engine.generate = generate
            ids, thinking, max_new = s.svc.prepare([{"role": "user", "content": "Hi"}], None, {A.CLOCK_KEY: True}, 64)[:3]
            with contextlib.redirect_stdout(io.StringIO()):
                for kind, ev in s.svc.run(ids, thinking, None, max_new, {}, threading.Event()):
                    if kind == "event":
                        order.append(ev.text)
            self.assertEqual(order[:4], ["prompt", "token", CLOCK_1, "L"])

    def test_the_clock_takes_no_logprobs(self):
        with Server(clock=True) as s:
            s.script(self.TEXT)
            whole = s.engine.generate

            def generate(ids, max_new, sampling, cancel, embeddings=None):
                from collections import deque
                s.engine.lp_lines = type("Lines", (deque,), {})()
                s.engine.lp_lines.owner = cancel
                for t in whole(ids, max_new, sampling, cancel, embeddings):
                    s.engine.lp_lines.append((t, f"{t} -0.5"))
                    yield t
            s.engine.generate = generate
            raw = s.raw("/v1/chat/completions", body_of(stream=True, logprobs=True, top_logprobs=0))[1]
            chunks = [json.loads(line[6:])["choices"][0] for line in raw.splitlines() if line.startswith("data: {")]
            checked = 0
            for c in chunks:
                for key in ("reasoning_content", "content"):
                    text = c["delta"].get(key)
                    if text and text != CLOCK_1:
                        self.assertEqual("".join(e["token"] for e in c["logprobs"][key]), text)
                        checked += 1
                    elif text:
                        self.assertFalse(c.get("logprobs"))
            self.assertGreater(checked, 5)


# --------------------------------------------------------------------------------------------- the flags
class FlagTests(unittest.TestCase):
    def test_flags_and_variables(self):
        cases = [([], {}, {}), (["--agent-template", "on"], {}, {"template": True, "clock": None, "effort": None}),
                 (["--agent-mode=on", "--clock-inject", "off"], {}, {"template": True, "clock": False, "effort": None}),
                 (["--clock-inject", "on"], {}, {"template": False, "clock": True, "effort": None}),
                 (["--clock-inject", "off"], {}, {}), (["--agent-template", "off"], {"TUNDRA_AGENT_TEMPLATE": "1"}, {}),
                 ([], {"TUNDRA_AGENT_TEMPLATE": "0", "TUNDRA_CLOCK_INJECT": "0", "TUNDRA_REASONING_EFFORT": "auto"}, {}),
                 ([], {"TUNDRA_AGENT_TEMPLATE": "1", "TUNDRA_REASONING_EFFORT": "brainstorm"}, {"template": True, "clock": None, "effort": "brainstorm"}),
                 (["--reasoning-effort", "minimal"], {}, {"template": False, "clock": None, "effort": "low"})]
        for argv, environ, want in cases:
            with self.subTest(argv=argv, environ=environ):
                config, rest = mf.parse(argv, environ)
                self.assertEqual((config.agent(), rest), (want, []))
                self.assertEqual(mf.parse([], config.to_env())[0], config)
                self.assertEqual(mf.parse(config.to_argv(), {})[0], config)
                self.assertEqual(config.engine_settings(), [])
        for argv in (["--agent-template", "maybe"], ["--reasoning-effort", "bogus"], ["--reasoning-effort", "chat"],
                     ["--no-thinking", "--reasoning-effort", "high"], ["--clock-inject"]):
            with self.assertRaises(mf.ModularFlagError, msg=argv):
                mf.parse(argv, {})

    def test_the_engine_never_sees_them(self):
        cfg = {"exe": "tundra", "arch": "qwen4", "args": ["--model", "m.gguf"], "tokenizer": "t"}
        environ = {"TUNDRA_AGENT_TEMPLATE": "1", "TUNDRA_CLOCK_INJECT": "0", "TUNDRA_REASONING_EFFORT": "chat"}
        got = modular_env.apply(cfg, environ)
        self.assertEqual(got["args"], cfg["args"])
        self.assertEqual({k: v for k, v in got.items() if k != modular_env.MARK}, cfg)
        self.assertEqual(modular_env.agent_settings(got), A.Settings(True, False, "chat"))
        self.assertEqual(modular_env.agent_argv(got), ["--agent-template", "on", "--clock-inject", "off", "--reasoning-effort", "chat"])
        self.assertEqual(modular_env.scrub(dict(environ, PATH="x")), {"PATH": "x"})
        self.assertIs(modular_env.apply(cfg, {}), cfg)
        self.assertEqual(modular_env.agent_settings(cfg), A.OFF)


# --------------------------------------------------------------------------------------------- Glimmer SM86
SM86 = TERMINAL.parent / "engine/src/glimmer/sm86"


@unittest.skipUnless((SM86 / "glimmer_serve.py").is_file(), "the Glimmer SM86 frontend is not in this tree")
class GlimmerFrontendTests(unittest.TestCase):
    """The Glimmer SM86 runner has a frontend of its own. It loads the same module and gives the same guarantees."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(SM86))
        cls.addClassCleanup(sys.path.remove, str(SM86))
        spec = importlib.util.spec_from_file_location("glimmer_serve_under_test", SM86 / "glimmer_serve.py")
        cls.front = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.front)

    def turn(self, request, settings, default="low"):
        """(prompt text, the parser's message after `Plan.` and an answer) as Runner.complete builds them."""
        from jinja2 import Environment
        front = self.front
        fmt = front.ChatFormat.__new__(front.ChatFormat)
        fmt.bos, fmt.template = "<bos>", Environment(trim_blocks=True, lstrip_blocks=True).from_string(MUSE)
        fmt.tok = mock.Mock(encode=lambda text, add_special_tokens: mock.Mock(ids=text))
        runner = front.Runner.__new__(front.Runner)
        runner.format, runner.vision = fmt, None
        runner.args = mock.Mock(agent=settings, agent_effort=default, reasoning_effort="low", max_tokens=16, capacity=1, no_prompt_cache=False)
        seen, channels = {}, front.Channels

        def record(policy, emit):
            seen["channels"] = channels(policy, emit)
            return seen["channels"]
        encode = fmt.encode
        fmt.encode = lambda *a, **k: seen.setdefault("prompt", encode(*a, **k))
        with self.assertRaisesRegex(ValueError, "capacity"):
            runner.complete(request)
        if settings is None or not seen["prompt"].endswith("\n"):      # no clock at the end: nothing for the parser to continue
            return seen["prompt"], None
        got = front.Policy({})
        got.prefix = seen["prompt"].rpartition("<|start|>assistant")[2]
        parser = record(got, lambda delta: None)
        parser.feed("Plan.<|eom|><|start|>assistant to=user<|message|>Done.<|eot|>")
        return seen["prompt"], parser.finish()[0]

    def test_off_is_the_same_request(self):
        request = {"messages": [{"role": "user", "content": "Hi"}]}
        self.assertEqual(self.front.agent_request(request, None, "low"), (request, None, None))
        self.assertIs(self.front.agent_request(request, None, "low")[0], request)
        self.assertTrue(self.turn(request, None)[0].endswith("Hi<|eot|><|start|>assistant"))

    def test_a_switch_that_says_off_leaves_the_history_alone(self):
        messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Yes", "reasoning_content": CLOCK_1.strip()},
                    {"role": "user", "content": "And?"}]
        plain = self.turn({"messages": messages}, None)[0]
        for extra in ({"clock_inject": "off"}, {"agent_template": False}, {"chat_template_kwargs": {"clock_inject": False}}):
            self.assertIsNone(self.front.agent_request({"messages": messages, **extra}, None, "low")[2])
            self.assertEqual(self.turn({"messages": messages, **extra}, None)[0], plain)
        layer = self.front.agent_layer()                    # the rules without the clock: earlier clocks are plain text too
        rules = self.turn({"messages": messages, "clock_inject": "off"}, layer.Settings(True))[0]
        self.assertIn("Agent step: 1<|eom|>", rules)

    def test_a_top_level_switch_turns_the_thinking_off(self):
        layer = self.front.agent_layer()
        prompt = self.turn({"messages": [{"role": "user", "content": "Hi"}], "enable_thinking": False}, layer.Settings(True))[0]
        self.assertIn("# Effort: none", prompt)
        self.assertTrue(prompt.endswith("<|start|>assistant to=user<|message|>"))

    def test_the_cached_prompt_grows(self):
        layer = self.front.agent_layer()
        with mock.patch.object(layer, "utc_now", side_effect=[START, START + timedelta(seconds=61)]):
            request = {"messages": [{"role": "system", "content": "House rules."}, {"role": "user", "content": "Hi"}]}
            first, message = self.turn(request, layer.Settings(True))
            self.assertTrue(first.endswith(" to=self<|message|>" + CLOCK_1))
            self.assertEqual(message["reasoning_content"], CLOCK_1 + "Plan.")
            second, _ = self.turn({"messages": [*request["messages"], message, {"role": "user", "content": "And?"}]}, layer.Settings(True))
            self.assertTrue(second.startswith(first + "Plan.<|eom|><|start|>assistant to=user<|message|>Done.<|eot|>"))
            self.assertTrue(second.endswith("Agent step: 2\n"))

    def test_levels(self):
        layer = self.front.agent_layer()
        for word, native in (("none", "low"), ("minimal", "low"), ("max", "xhigh"), ("brainstorm", "medium"), ("chat", "low"), ("bogus", "high")):
            request, plan, _ = self.front.agent_request({"messages": [], "reasoning_effort": word}, layer.Settings(True), "high")
            self.assertEqual((request["reasoning_effort"], request.get("enable_thinking")), (native, False if word == "none" else None))
        prompt = self.turn({"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "none"}, layer.Settings(True))[0]
        self.assertRegex(prompt, r"Hi\n\nCurrent time: [^\n]+\nAgent step: 1<\|eot\|><\|start\|>assistant to=user<\|message\|>\Z")


if __name__ == "__main__":
    unittest.main()
