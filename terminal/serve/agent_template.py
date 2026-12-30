# SPDX-License-Identifier: MIT
"""Opt-in agent mode: a clock, a short set of working rules and effort modes, for every model family.

Three settings, all off by default. A request that uses none of them is rendered, streamed and answered exactly as
without this module.

    --agent-template on    TUNDRA_AGENT_TEMPLATE=1    the working rules (below) in the system message
    --clock-inject on      TUNDRA_CLOCK_INJECT=1      the clock; on with --agent-template unless set off
    --reasoning-effort L   TUNDRA_REASONING_EFFORT=L  the level of requests that name none

A request can carry `agent_template`, `clock_inject` and `reasoning_effort` itself, at its top level or in
`chat_template_kwargs`.

The clock is two lines:

    Current time: 2026-03-04 05:06:07 Wednesday (UTC)
    Agent step: 3

It never goes into the system message, because a changing system message would make the engine read the whole
conversation again on every step. There are two places for it:

* Thinking on: right after the model's think-start token. The model goes on from there, so the clock is the start of
  its reasoning, and the client gets it as the start of `reasoning_content`. When the client sends that reasoning
  back, the next prompt has the same bytes at the same place and the cached conversation matches.
* No thinking, or a template without a think token: at the end of the last user or tool message. The next step
  renders that message without the clock, so only this tail is read again.

The working rules depend only on the tools and the effort level, so they stay the same for a whole session.

Background: work on temporal awareness of language models shows that a model without a clock guesses the time badly,
and work on dialectical self-reflection motivates the answer, objection, revision pass of the `max` level. The idea
of a clock inside the thinking that keeps the prefix cache is known from other agent stacks. The code and the prompt
text here were written for Tundra.

Standard library only: the Glimmer SM86 frontend loads this file by its path.
"""
from __future__ import annotations

import re
import secrets
from dataclasses import dataclass
from datetime import datetime, timezone

#: What a request or a flag may name. chat and brainstorm are modes of this layer, not levels of a model.
EFFORTS = ("none", "low", "medium", "high", "xhigh", "max", "chat", "brainstorm")
MODES = ("chat", "brainstorm")
DEFAULT_EFFORT = "medium"
_EFFORT_ALIASES = {"minimal": "low", "min": "low", "med": "medium", "maximum": "max",
                   "off": "none", "no_think": "none", "disabled": "none", "false": "none"}
#: The model's own level behind a mode. The other words go to the model family's own mapping unchanged.
_NATIVE = {"chat": "low", "brainstorm": "medium"}
#: The template kwarg that asks for a clock. No client can send it: a template variable has to be an identifier,
#: and `chat_template_kwargs` are read by name.
CLOCK_KEY = "tundra:clock"
#: The request fields this module reads.
FIELDS = ("agent_template", "clock_inject")

_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_CLOCK = re.compile(r"Current time: \d{4}-\d\d-\d\d \d\d:\d\d:\d\d (?:%s) \(UTC\)\nAgent step: (\d+)(?:\n|\Z)" % "|".join(_DAYS))
#: `<think>`, `<think:SUFFIX>`: a prompt that ends in one leaves the model inside its thinking.
_THINK_OPEN = re.compile(r"<think(?::[^<>\s]*)?>\s*\Z")


# ---------------------------------------------------------------------------------------------------- settings
def switch(value):
    """True, False, or None for a word that is neither."""
    if isinstance(value, bool):
        return value
    word = str(value).strip().lower() if isinstance(value, (str, int)) else ""
    return True if word in ("1", "on", "true", "yes") else False if word in ("0", "off", "false", "no") else None


def effort_word(value):
    """The canonical level, or None for anything this module does not know (`auto` and an empty value included)."""
    if value is False:
        return "none"
    word = value.strip().lower() if isinstance(value, str) else ""
    word = _EFFORT_ALIASES.get(word, word)
    return word if word in EFFORTS else None


def native_effort(word: str) -> str:
    """The level the model family is asked for."""
    return _NATIVE.get(word, word)


@dataclass(frozen=True)
class Settings:
    """What the server was started with."""

    template: bool = False
    clock: bool | None = None           # None: follows `template`
    effort: str | None = None


OFF = Settings()


@dataclass(frozen=True)
class Plan:
    """What one request gets."""

    template: bool = False
    clock: bool = False
    effort: str = DEFAULT_EFFORT
    defaulted: bool = False             # nobody named a level: not the request, not the server

    def apply(self, messages, tools, kwargs, req=None):
        """(messages, kwargs, req) with the working rules in the system message and the clock asked for."""
        if self.clock:
            kwargs = {**kwargs, CLOCK_KEY: True}
        if self.template:
            messages, inserted = with_rules(messages, rules(self.effort, tools, clock=self.clock))
            if inserted:
                req = _shift_prefix(req)
        return messages, kwargs, req


def _kwargs_of(req: dict) -> dict:
    ctk = req.get("chat_template_kwargs")
    return ctk if isinstance(ctk, dict) else {}


def _asked(req: dict, name: str):
    """The request's own switch: chat_template_kwargs first, as for the effort. An unknown word is no answer."""
    for source in (_kwargs_of(req), req):
        found = switch(source.get(name)) if name in source else None
        if found is not None:
            return found
    return None


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _named_effort(req: dict, api: str, budget_level):
    """(level or None, keep): the request's own level. `keep`: the request says it in the model's own terms (a number,
    a thinking budget), so its fields go to the model family untouched."""
    ctk = _kwargs_of(req)
    if req.get("enable_thinking") is False:
        return "none", False
    if api == "anthropic":
        thinking = req.get("thinking") if isinstance(req.get("thinking"), dict) else {}
        config = req.get("output_config") if isinstance(req.get("output_config"), dict) else {}
        if thinking.get("type") == "disabled" or ctk.get("enable_thinking") is False:
            return "none", False
        values = (config.get("effort"), ctk.get("reasoning_effort"), req.get("reasoning_effort"))
    else:
        reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
        if "enable_thinking" in ctk and not ctk["enable_thinking"]:
            return "none", False
        values = (ctk.get("reasoning_effort"), ctk.get("thinking_mode"), req.get("reasoning_effort"), reasoning.get("effort"))
    for value in values:
        if _number(value) and api != "anthropic":
            return None, True
        word = effort_word(value)
        if word:
            return word, False
    if api == "anthropic" and thinking.get("budget_tokens"):
        return effort_word(budget_level(thinking["budget_tokens"])) if budget_level else None, True
    return None, False


def plan(req: dict, api: str, settings: Settings = OFF, default=None, *, budget_level=None, think_unasked: bool = True):
    """(the request, its Plan or None). `api`: openai, responses or anthropic. `default`: the server's level for a
    request that names none. Without the working rules the request comes back as the same object: the levels keep the
    meaning, and the errors, they always had. With them, the level goes to the model family in the field `api` reads."""
    if not isinstance(req, dict):
        return req, None
    template, clock = _asked(req, "agent_template"), _asked(req, "clock_inject")
    template = settings.template if template is None else template
    if clock is None:
        clock = template if settings.clock is None else settings.clock
    if not template:
        return req, Plan(clock=True) if clock else None
    named, keep = _named_effort(req, api, budget_level)
    fallback = effort_word(default)
    if fallback is None and not think_unasked and api == "anthropic" and not req.get("thinking") \
            and not req.get("reasoning_budget_tokens"):
        fallback = "none"                       # this server thinks on /v1/messages only when it is asked to
    if fallback == "none" and api == "openai" and True in (req.get("enable_thinking"), _kwargs_of(req).get("enable_thinking")):
        fallback = None                         # the request asks for thinking and names no level
    effort = named or fallback or DEFAULT_EFFORT
    made = Plan(True, clock, effort, defaulted=not (named or fallback or keep))
    return req if keep else _with_effort(req, api, native_effort(effort)), made


def _with_effort(req: dict, api: str, native: str) -> dict:
    out = dict(req)
    gone = ("reasoning_effort", "thinking_mode", *FIELDS, *(("enable_thinking",) if native == "none" else ()))
    ctk = {k: v for k, v in _kwargs_of(req).items() if k not in gone}       # (a level says it all: Ling reads a leftover `true` over none)
    if "chat_template_kwargs" in out and isinstance(out["chat_template_kwargs"], dict):
        out["chat_template_kwargs"] = ctk
    if api == "anthropic":
        if native == "none":
            out["thinking"] = {"type": "disabled"}
        else:
            config = out.get("output_config")
            out["output_config"] = {**(config if isinstance(config, dict) else {}), "effort": native}
    elif api == "responses":
        reasoning = out.get("reasoning")
        out["reasoning"] = {**(reasoning if isinstance(reasoning, dict) else {}), "effort": native}
    else:
        out["reasoning_effort"] = native
    return out


def _shift_prefix(req):
    """`strata_prefix` counts the client's messages; the rules came in as a new first one."""
    spec = req.get("strata_prefix") if isinstance(req, dict) else None
    if not isinstance(spec, dict):
        return req
    moved = {k: v + 1 if k in ("messages", "message") and isinstance(v, int) and not isinstance(v, bool) else v
             for k, v in spec.items()}
    return {**req, "strata_prefix": moved}


# ------------------------------------------------------------------------------------------------------- clock
def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def clock_text(step: int, now: datetime | None = None) -> str:
    """The clock block, with its last newline. A time with a zone is turned into UTC; one without is UTC already."""
    now = now or utc_now()
    now = now.astimezone(timezone.utc) if now.tzinfo else now
    return f"Current time: {now:%Y-%m-%d %H:%M:%S} {_DAYS[now.weekday()]} (UTC)\nAgent step: {step}\n"


def step_of(reasoning) -> int | None:
    """The step number of the clock a reasoning text starts with, or None."""
    found = _CLOCK.match(reasoning.lstrip()) if isinstance(reasoning, str) else None
    return int(found[1]) if found else None


def only_clock(reasoning: str) -> bool:
    """Is a reasoning text the clock and nothing else but white space?"""
    found = _CLOCK.match(reasoning.lstrip())
    return bool(found) and not reasoning.lstrip()[found.end():].strip()


def agent_step(messages) -> int:
    """This reply's number: one more than the assistant turns before it."""
    return 1 + sum(isinstance(m, dict) and m.get("role") == "assistant" for m in messages)


def think_open(prompt: str) -> bool:
    """Does the prompt end inside an open thinking block?"""
    return _THINK_OPEN.search(prompt) is not None


def with_reminder(messages, text: str):
    """The messages with the clock at the end of the last one. The caller's list and messages stay as they are."""
    if not messages or not isinstance(messages[-1], dict) or messages[-1].get("role") == "assistant":
        return messages
    last, note = messages[-1], text.rstrip("\n")
    content = last.get("content")
    if isinstance(content, list):
        content = [*content, {"type": "text", "text": "\n\n" + note}]
    else:
        content = f"{content}\n\n{note}" if content else note
    return [*messages[:-1], {**last, "content": content}]


def hide_clocks(messages, keys=("reasoning_content",)):
    """(messages, restore): the clocks at the start of earlier reasoning, held back while a template renders.

    Templates trim the reasoning they write, and some clients trim it before they send it back. A clock that lost its
    last newline would move every byte after it. So a placeholder without white space takes its place, and
    `restore(prompt)` writes the clock back in full. When the model wrote nothing after the clock, a template that
    puts the end of the thinking on a line of its own adds a newline the model never wrote: the clock's own is that one."""
    held, bare, out, tag = {}, set(), [], secrets.token_hex(8)
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "assistant":
            for key in keys:
                text = m.get(key)
                found = _CLOCK.match(text.lstrip()) if isinstance(text, str) else None
                if found:
                    mark = f"\u2060clock-{tag}-{len(held)}\u2060"
                    held[mark] = found[0].rstrip("\n") + "\n"
                    rest = text.lstrip()[found.end():]
                    if not rest:
                        bare.add(mark)
                    m = {**m, key: mark + rest}
        out.append(m)

    def restore(prompt: str) -> str:
        for mark, text in held.items():
            prompt = (prompt.replace(mark + "\n", text) if mark in bare else prompt).replace(mark, text)
        return prompt
    return (out if held else messages), restore


def keep_reasoning(kwargs: dict, *, drop_switch: bool = False) -> dict:
    """The kwargs that make a template write earlier reasoning back, unless the request chose for itself.
    `drop_switch`: the template reads `drop_thinking` instead."""
    if any(k in kwargs for k in ("preserve_thinking", "preserve_reasoning", "preserved_thinking", "drop_thinking")):
        return {**kwargs, "drop_thinking": not kwargs["preserve_thinking"]} \
            if drop_switch and "preserve_thinking" in kwargs and "drop_thinking" not in kwargs else kwargs
    kept = {**kwargs, "preserve_thinking": True, "preserve_reasoning": True, "preserved_thinking": True}
    return {**kept, "drop_thinking": False} if drop_switch else kept


# ------------------------------------------------------------------------------------------------------- tools
_WORDS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")
_SHELL = {"bash", "shell", "sh", "zsh", "powershell", "pwsh", "terminal", "exec", "cmd", "python", "container.exec"}
_WRITE = {"write", "edit", "multiedit", "patch", "applypatch", "strreplace", "strreplaceeditor", "texteditor",
          "strreplacebasededittool", "strreplacebasedtool"}
_WEB = {"browser", "websearch", "webfetch"}
_MAYBE_WEB = {"fetch", "search"}        # a code search has the same name: the server's name, the description or a url argument decides
_ABOUT_WEB = re.compile(r"\b(?:web|internet|online|urls?|https?|websites?|web ?pages?)\b", re.I)
_RUN = {"run", "exec", "execute"}
_CHANGE = {"write", "edit", "create", "modify", "update", "append", "replace", "insert", "apply", "save"}
_TARGET = {"file", "files", "notebook", "patch", "diff", "editor"}
_NET = {"web", "browser", "internet", "url", "google", "bing", "brave", "tavily", "exa", "duckduckgo", "perplexity"}


def _tool_name(tool) -> str:
    if not isinstance(tool, dict):
        return ""
    inner = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    name = inner.get("name") or tool.get("type")
    return name if isinstance(name, str) else ""


def _about_web(tool) -> bool:
    inner = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    schema = next((s for s in (inner.get("parameters"), inner.get("input_schema")) if isinstance(s, dict)), {})
    fields = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    return bool(_ABOUT_WEB.search(str(inner.get("description") or "")) or {"url", "urls"} & set(fields))


def capabilities(tools) -> frozenset:
    """Which of shell, write and web the tools give, read from their names: Claude Code (`Bash`, `Edit`,
    `WebSearch`), OpenCode (`bash`, `edit`, `webfetch`), MCP (`mcp__server__tool`) and plain function names. A bare
    `search` or `fetch` is web only when something says so."""
    found = set()
    for tool in tools or ():
        name = _tool_name(tool)
        server, _, own = name[5:].rpartition("__") if name.startswith("mcp__") else ("", "", name)
        words, host = [w.lower() for w in _WORDS.findall(own)], {w.lower() for w in _WORDS.findall(server)}
        joined, have = "".join(words), set(words)
        if own.lower() in _SHELL or joined in _SHELL or have & {"bash", "shell", "powershell", "terminal"} and not \
                have & {"kill", "output", "stop", "status"} or have & _RUN and have & {"command", "cmd", "code", "script"}:
            found.add("shell")
        # A file tool of a remote service (a repository host, a drive) does not write to this project.
        local = not server or bool(host & {"file", "files", "filesystem", "fs", "editor"})
        if local and (joined in _WRITE or have & _CHANGE and have & _TARGET):
            found.add("write")
        if joined in _WEB or have & _NET or joined in _MAYBE_WEB and (host & _NET or _about_web(tool)):
            found.add("web")
    return frozenset(found)


# ------------------------------------------------------------------------------------------------------- rules
_CORE = """\
# Working rules
- Be concise and direct. No flattery and no filler.
- Keep verified facts apart from assumptions, and say which is which.
- Read the project's own rules first when there are any, and follow them.
- Ask before an action that cannot be undone, such as deleting data, publishing, sending or paying.
- Answer in the user's language, even after long tool output in English."""
_CLOCK_RULE = "- Each step carries a UTC clock and a step number. Use them for dates and elapsed time. Do not repeat them."

_TOOL_RULES = (
    ("shell",
     "- Shell: available. Run the code or the tests before you say that something works.",
     "- Shell: not available. Never claim that you ran a command, and never make up its output."),
    ("write",
     "- File changes: available. Check the changed file before you report it as done.",
     "- File changes: not available. Show the change as text, and never say that a file was saved."),
    ("web",
     "- Web: available. Look up facts that are recent or in doubt, and name the source.",
     "- Web: not available. Never make up search results, quotes or links. Say what remains unchecked."),
)

_LEVELS = {
    "none": "Answer directly, without a reasoning phase.",
    "low": "Take the shortest sound route. Keep thinking and answer brief.",
    "medium": "Balance depth and speed. Think through the parts that decide the result, and skip the rest.",
    "high": "Work through edge cases, ways it can fail, and every stated constraint before you answer.",
    "xhigh": "Keep a short ledger of verified facts and finished actions {where}. Look there before you work something "
             "out again, and continue from it when earlier context is gone.",
    "max": "Before you answer, do this in your thinking: restate the question, propose a solution, look hard for flaws "
           "and counterexamples, revise, then check the result against the original constraints. If no objection "
           "holds, do not invent one.",
    "chat": "This is a conversation, not a coding task. Reply naturally, at the length the message calls for.",
    "brainstorm": "First give clearly different options without judging them. Then compare their tradeoffs and risks, "
                  "and recommend one.",
}


def rules(effort: str = DEFAULT_EFFORT, tools=None, *, clock: bool = False) -> str:
    """The working rules for one level and one set of tools. The same input always gives the same text."""
    have = capabilities(tools)
    lines = [_CORE, *([_CLOCK_RULE] if clock else []), "", "# Tools",
             *(yes if name in have else no for name, yes, no in _TOOL_RULES), ""]
    where = "in a notes file" if "write" in have else "in your thinking"
    lines += [f"# {'Mode' if effort in MODES else 'Effort'}: {effort}", _LEVELS[effort].format(where=where)]
    return "\n".join(lines)


def with_rules(messages, text: str):
    """(messages, inserted): the rules after the client's own system text, or as a new first message."""
    first = messages[0] if messages and isinstance(messages[0], dict) else {}
    if first.get("role") not in ("system", "developer"):
        return [{"role": "system", "content": text}, *messages], True
    content = first.get("content")
    if isinstance(content, list):
        content = [*content, {"type": "text", "text": "\n\n" + text}]
    else:
        content = f"{content.rstrip()}\n\n{text}" if content else text
    return [{**first, "content": content}, *messages[1:]], False
