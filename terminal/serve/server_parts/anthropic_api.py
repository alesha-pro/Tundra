"""Moved unchanged out of serve/server.py (file split, cleanup step 5): the Anthropic part. `serve.server` imports these names back,
so every caller and test still reaches them as `serve.server.<name>`.  The small helpers of the Anthropic shape (tool_use
ids, the ping event, is_error results) live here too."""
from __future__ import annotations

import json

#: #8535: the signature of each thinking block on /v1/messages.  Strata does not check it when a client sends the block
#: back; it is not empty, so that strict clients (pi-ai) keep the block as thinking and do not send it back as text.
THINKING_SIGNATURE = "tundra"

#: Anthropic's keep-alive on a /v1/messages stream: a `ping` event, as the Anthropic API sends it (the SDKs skip it).
PING_FRAME = b'event: ping\ndata: {"type": "ping"}\n\n'

_CALL, _TOOLU = "call_", "toolu_"


def tool_use_id(call_id):
    """The id a tool_use block carries on /v1/messages: Anthropic's `toolu_` form of the server's `call_` id.  The rest
    of the id is kept, so call_id_of gives back the server's id when the client returns the block."""
    if isinstance(call_id, str) and call_id.startswith(_CALL):
        return _TOOLU + call_id[len(_CALL):]
    return call_id


def call_id_of(tool_use_id):
    """The server's id of a tool_use id a client sent back (tool_use.id, tool_result.tool_use_id): the inverse of
    tool_use_id, so the written values of the server's own calls are found again (frontend.WrittenCalls).  Ids of
    another form, a list or a missing one are returned as they are."""
    if isinstance(tool_use_id, str) and tool_use_id.startswith(_TOOLU):
        return _CALL + tool_use_id[len(_TOOLU):]
    return tool_use_id


def tool_error_content(content):
    """A tool_result with `"is_error": true`: its content with "Error: " in front, so the model reads that the call
    failed (the chat templates have no field for it).  The same rule as QEngine's server/core/routes_anthropic.py
    (Copyright (c) 2026 Krzysztof Jagus, MIT License)."""
    if content is None or content == "" or content == []:
        return "Error"
    if isinstance(content, str):
        return "Error: " + content
    if isinstance(content, list):
        return [{"type": "text", "text": "Error: "}] + content
    return content


def anthropic_collect(events) -> dict:
    msg, blocks = None, []
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    json_parts: list[str] | None = None

    def flush_open() -> None:
        if not blocks:
            return
        b = blocks[-1]
        if text_parts:
            b["text"] = (b.get("text") or "") + "".join(text_parts)
            text_parts.clear()
        if thinking_parts:
            b["thinking"] = (b.get("thinking") or "") + "".join(thinking_parts)
            thinking_parts.clear()

    for item in events:
        if item is None:                           # a heartbeat
            continue
        name, e = item
        if name == "message_start":
            msg = e["message"]
        elif name == "content_block_start":
            flush_open()
            json_parts = None
            blocks.append(dict(e["content_block"]))
        elif name == "content_block_delta":
            d = e["delta"]
            dtype = d["type"]
            if dtype == "text_delta":
                text_parts.append(d["text"])
            elif dtype == "thinking_delta":
                thinking_parts.append(d["thinking"])
            elif dtype == "signature_delta":       # #8535: the thinking block's signature, sent before its stop
                blocks[-1]["signature"] = d["signature"]
            else:                                  # input_json_delta pieces: parsed when complete (O(N))
                if json_parts is None:
                    json_parts = []
                json_parts.append(d["partial_json"])
        elif name == "content_block_stop":
            flush_open()
            if blocks and json_parts is not None:
                b = blocks[-1]
                raw = "".join(json_parts)
                json_parts = None
                try:
                    b["input"] = json.loads(raw or "{}")
                except ValueError:                 # a call the output ended inside (#211): it has no input to give
                    blocks.pop()
        elif name == "message_delta":
            msg["stop_reason"] = e["delta"]["stop_reason"]
            msg["stop_sequence"] = e["delta"].get("stop_sequence")
            msg["usage"].update(e["usage"])
            if e.get("tundra_rejected_tool_calls"):
                msg["tundra_rejected_tool_calls"] = e["tundra_rejected_tool_calls"]
            if e.get("tundra_unread_tool_markup"):
                msg["tundra_unread_tool_markup"] = e["tundra_unread_tool_markup"]
    flush_open()
    for i in range(len(blocks) - 1):    # a turn with no </think>: the text is the answer; it is not also a thinking block
        a, b = blocks[i], blocks[i + 1]
        if a.get("type") == "thinking" and b.get("type") == "text" and a.get("thinking", "").strip() == b.get("text", "").strip():
            del blocks[i]
            break
    msg["content"] = blocks
    return msg
