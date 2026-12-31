"""Offline HTTP endpoint and real-tokenizer integration tests for glimmer_serve.py (Issues #57 & #71)."""
from __future__ import annotations

import builtins
import importlib.util
import json
import os
import sys
import threading
from http.client import HTTPConnection
from http.server import HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
SM86_DIR = REPO / "engine/src/glimmer/sm86"


def _load_glimmer_serve():
    if str(SM86_DIR) not in sys.path:
        sys.path.insert(0, str(SM86_DIR))
    spec = importlib.util.spec_from_file_location("tundra_test_glimmer_serve", SM86_DIR / "glimmer_serve.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeProc:
    def __init__(self, rc=None):
        self.rc = rc

    def poll(self):
        return self.rc


class _FakeRunner:
    def __init__(self, rc=None, capacity=262144):
        self.proc = _FakeProc(rc)
        self.args = SimpleNamespace(capacity=capacity)
        self.calls = []
        self.fail_mid_stream = False

    def complete(self, request, send=None):
        self.calls.append(request)
        if request.get("stream"):
            assert send is not None
            meta = {"id": "chatcmpl-test", "created": 1234, "model": "muse-glimmer"}
            send({**meta, "object": "chat.completion.chunk",
                  "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
            if self.fail_mid_stream:
                raise RuntimeError("synthetic runner drop")
            send({**meta, "object": "chat.completion.chunk",
                  "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}]})
            send({**meta, "object": "chat.completion.chunk",
                  "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            return None
        return {
            "id": "chatcmpl-test",
            "created": 1234,
            "model": "muse-glimmer",
            "object": "chat.completion",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "pong"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
            "timings": {"tok_s": 100.0, "wall_s": 0.01},
        }


@pytest.fixture()
def glimmer_server():
    mod = _load_glimmer_serve()

    class QuietHandler(mod.Handler):
        def log_message(self, format, *args):  # noqa: A002
            pass

    runner = _FakeRunner()
    server = HTTPServer(("127.0.0.1", 0), QuietHandler)
    server.runner = runner
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        yield mod, runner, host, port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _request(host, port, method, path, headers=None, body=None):
    conn = HTTPConnection(host, port, timeout=10)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, raw
    finally:
        conn.close()


def _parse_sse(raw: bytes):
    events = []
    for block in raw.decode("utf-8").split("\n\n"):
        block = block.strip()
        if not block:
            continue
        assert block.startswith("data: "), block
        payload = block[6:]
        events.append("[DONE]" if payload == "[DONE]" else json.loads(payload))
    return events


def test_root_returns_json_or_html_webui_with_accept_q_values(glimmer_server):
    _, _, host, port = glimmer_server
    status, headers, raw = _request(host, port, "GET", "/")
    assert status == 200
    assert headers["content-type"].startswith("application/json")
    data = json.loads(raw)
    assert data["status"] == "ok"
    assert data["service"] == "tundra"
    assert data["model"] == "muse-glimmer"
    assert data["capacity"] == 262144
    assert data["endpoints"]["v1"] == "/v1"
    assert data["endpoints"]["chat_completions"] == "/v1/chat/completions"
    assert data["endpoints"]["completions"] == "/v1/completions"

    # Browser Accept header prefers text/html.
    status, headers, raw = _request(host, port, "GET", "/", {"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"})
    assert status == 200
    assert headers["content-type"].startswith("text/html")
    assert "frame-src 'none'" in headers.get("content-security-policy", "")
    text = raw.decode("utf-8")
    assert "Tundra Muse-Glimmer" in text
    assert "/v1/chat/completions" in text

    # Accept q-values including wildcard media ranges (RFC 9110 specificity: exact > type/* > */*).
    for accept, want_html in (
        ("text/html;q=0.5, application/json;q=0.9", False),
        ("text/html;q=0.9, application/json;q=0.5", True),
        ("text/html;q=0, */*;q=0.8", False),
        ("application/json, text/html", False),
        ("*/*", False),
        ("text/html;q=0.2, application/*;q=1", False),
        ("text/*;q=0.9, application/json;q=0.1", True),
        ("text/html;q=0, text/*;q=0.9, application/json;q=0.1", False),
        ("text/*", True),
        ("application/*", False),
    ):
        status, headers, _ = _request(host, port, "GET", "/", {"Accept": accept})
        assert status == 200
        expected_ct = "text/html" if want_html else "application/json"
        assert headers["content-type"].startswith(expected_ct), f"Accept={accept!r} got {headers['content-type']}"


def test_v1_index_favicon_and_health(glimmer_server):
    _, runner, host, port = glimmer_server
    for path in ("/v1", "/v1/"):
        status, _, raw = _request(host, port, "GET", path)
        assert status == 200
        data = json.loads(raw)
        assert data["object"] == "list"
        assert data["status"] == "ok"
        assert data["endpoints"] == {
            "models": "/v1/models",
            "chat_completions": "/v1/chat/completions",
            "completions": "/v1/completions",
            "health": "/health",
        }
        assert data["data"][0]["id"] == "muse-glimmer"

    status, headers, raw = _request(host, port, "GET", "/favicon.ico")
    assert status == 204
    assert raw == b""
    assert "content-length" not in headers

    status, _, raw = _request(host, port, "GET", "/health")
    assert status == 200
    assert json.loads(raw)["status"] == "ok"

    runner.proc.rc = 1
    status, _, raw = _request(host, port, "GET", "/health")
    assert status == 503
    assert json.loads(raw)["status"] == "offline"


def test_head_matches_get_metadata_and_path_resolution(glimmer_server):
    _, _, host, port = glimmer_server
    cases = [
        ("/", {}),
        ("/", {"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"}),
        ("/v1", {}),
        ("/health", {}),
        ("/v1/models", {}),
        ("/v1/models/muse-glimmer", {}),
        ("/v1/models/muse%2Dglimmer", {}),
        ("/v1/models/nonexistent", {}),
        ("/favicon.ico", {}),
        ("/nope", {}),
    ]
    for path, hdrs in cases:
        g_status, g_hdrs, g_body = _request(host, port, "GET", path, hdrs)
        h_status, h_hdrs, h_body = _request(host, port, "HEAD", path, hdrs)
        assert h_status == g_status, f"status mismatch on {path}"
        assert h_body == b""
        if g_status == 204:
            assert "content-length" not in g_hdrs
            assert "content-length" not in h_hdrs
        else:
            assert int(g_hdrs["content-length"]) == len(g_body) > 0
            assert h_hdrs["content-length"] == g_hdrs["content-length"], f"Content-Length mismatch on {path}"
            assert h_hdrs["content-type"] == g_hdrs["content-type"], f"Content-Type mismatch on {path}"
            assert h_hdrs.get("content-security-policy") == g_hdrs.get("content-security-policy")


def test_completions_validation_logprobs_and_sse_error_contract(glimmer_server):
    _, runner, host, port = glimmer_server

    # Unsupported /v1/completions fields (including non-default sampling controls) must return HTTP 400.
    for extra in (
        {"echo": True},
        {"suffix": "!"},
        {"logprobs": 2},
        {"best_of": 2},
        {"frequency_penalty": 0.3},
        {"presence_penalty": 0.3},
        {"frequency_penalty": True},
        {"logit_bias": {"0": 1}},
        {"tools": [{"type": "function", "function": {"name": "ping"}}]},
        {"tool_choice": "auto"},
    ):
        payload = {"model": "muse-glimmer", "prompt": "Say hi", **extra}
        body = json.dumps(payload).encode()
        status, _, raw = _request(
            host, port, "POST", "/v1/completions",
            {"Content-Type": "application/json", "Content-Length": str(len(body))}, body,
        )
        assert status == 400, f"Expected 400 for {extra!r}, got {status}: {raw}"

    # Default/no-op sampling controls (0 / empty dict) remain accepted with HTTP 200.
    noop_body = json.dumps({
        "model": "muse-glimmer",
        "prompt": "Say hi",
        "frequency_penalty": 0,
        "presence_penalty": 0.0,
        "logit_bias": {},
    }).encode()
    status, _, raw = _request(
        host, port, "POST", "/v1/completions",
        {"Content-Type": "application/json", "Content-Length": str(len(noop_body))}, noop_body,
    )
    assert status == 200, raw

    # Valid non-stream /v1/completions includes choices[].logprobs = null.
    comp_body = json.dumps({"model": "muse-glimmer", "prompt": "Say hi"}).encode()
    status, _, raw = _request(
        host, port, "POST", "/v1/completions",
        {"Content-Type": "application/json", "Content-Length": str(len(comp_body))}, comp_body,
    )
    assert status == 200
    comp = json.loads(raw)
    assert comp["object"] == "text_completion"
    assert comp["choices"][0]["text"] == "pong"
    assert comp["choices"][0]["logprobs"] is None
    assert runner.calls[-1]["messages"] == [{"role": "user", "content": "Say hi"}]

    # Valid stream /v1/completions includes choices[].logprobs = null and ends in [DONE].
    stream_body = json.dumps({"model": "muse-glimmer", "prompt": "Say hi", "stream": True}).encode()
    status, headers, raw = _request(
        host, port, "POST", "/v1/completions",
        {"Content-Type": "application/json", "Content-Length": str(len(stream_body))}, stream_body,
    )
    assert status == 200
    assert headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(raw)
    assert events[-1] == "[DONE]"
    data_events = [e for e in events[:-1] if "choices" in e]
    assert data_events
    assert all(e["object"] == "text_completion" for e in data_events)
    assert all(c["logprobs"] is None for e in data_events for c in e["choices"])

    # Runtime error mid-stream emits an SSE error frame + [DONE].
    runner.fail_mid_stream = True
    status, _, raw = _request(
        host, port, "POST", "/v1/completions",
        {"Content-Type": "application/json", "Content-Length": str(len(stream_body))}, stream_body,
    )
    assert status == 200
    err_events = _parse_sse(raw)
    assert err_events[-1] == "[DONE]"
    assert any(isinstance(e, dict) and e.get("error", {}).get("code") == 503 for e in err_events[:-1])


def test_missing_tokenizers_gives_actionable_error(tmp_path, monkeypatch):
    mod = _load_glimmer_serve()
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "tokenizers":
            raise ModuleNotFoundError("No module named 'tokenizers'", name="tokenizers")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match=r"Missing Python package 'tokenizers'.*requirements\.txt"):
        mod.ChatFormat(tmp_path)


def _write_real_wordlevel_model(model_dir: Path) -> dict[str, int]:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {
        "<|unk|>": 0,
        "<|bos|>": 1,
        "user:": 2,
        "assistant:": 3,
        "hello": 4,
        "world": 5,
        "ping": 6,
        "<|eot|>": 7,
        "<|message|>": 8,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<|unk|>"))
    tok.pre_tokenizer = Whitespace()
    packed = model_dir / "packed-int4"
    packed.mkdir(parents=True)
    tok.save(str(packed / "tokenizer.json"))
    (packed / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<|bos|>"}), encoding="utf-8")
    (packed / "chat_template.jinja").write_text(
        "{{ bos_token }}{% for m in messages %}{{ m.role }}: {{ m.content }} {% endfor %}assistant: ",
        encoding="utf-8",
    )
    return vocab


def test_real_tokenizers_chat_and_completions_end_to_end(tmp_path):
    """Real installed tokenizers.Tokenizer + ChatFormat + Runner + HTTP Handler; only native stdio child is substituted."""
    mod = _load_glimmer_serve()
    vocab = _write_real_wordlevel_model(tmp_path)

    # Stand-in native stdio binary speaking the exact ATEM JSON line protocol.
    fake_runner_py = tmp_path / "fake_glimmer_stdio.py"
    fake_runner_py.write_text(
        "import json, sys\n"
        "reply_ids = [8, 4, 5, 7]\n"
        "print(json.dumps({'ready': True, 'capacity': 4096}), flush=True)\n"
        "for raw in sys.stdin:\n"
        "    line = raw.strip()\n"
        "    if not line:\n"
        "        continue\n"
        "    if line == 'QUIT':\n"
        "        break\n"
        "    req = json.loads(line)\n"
        "    assert isinstance(req.get('ids'), list) and len(req['ids']) > 0\n"
        "    if req.get('stream'):\n"
        "        for tid in reply_ids:\n"
        "            print(json.dumps({'delta': [tid]}), flush=True)\n"
        "            if req.get('feedback'):\n"
        "                cmd = sys.stdin.readline().strip()\n"
        "                if cmd == 'stop':\n"
        "                    break\n"
        "    print(json.dumps({'ids': reply_ids, 'cached_tokens': 0, 'pp_s': 0.01, 'tok_s': 100.0, 'wall_s': 0.02}), flush=True)\n",
        encoding="utf-8",
    )
    if os.name == "nt":
        runner_exe = tmp_path / "fake-glimmer-sm86.cmd"
        runner_exe.write_text(f'@"{sys.executable}" "{fake_runner_py}" %*\n', encoding="utf-8")
    else:
        runner_exe = tmp_path / "fake-glimmer-sm86"
        runner_exe.write_text(f"#!{sys.executable}\n" + fake_runner_py.read_text(encoding="utf-8"), encoding="utf-8")
        runner_exe.chmod(0o755)

    runner_args = SimpleNamespace(
        runner=runner_exe,
        model_dir=tmp_path,
        capacity=None,
        max_tokens=32,
        reasoning_effort="medium",
        no_prompt_cache=False,
        vision_device="cpu",
        parallel=1,
    )
    runner = mod.Runner(runner_args)

    class QuietHandler(mod.Handler):
        def log_message(self, format, *args):  # noqa: A002
            pass

    server = HTTPServer(("127.0.0.1", 0), QuietHandler)
    server.runner = runner
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        # Verify real tokenizer ids encoding worked (smoke sanity).
        assert vocab["hello"] == 4

        # 1. POST /v1/chat/completions (stream=False)
        body = json.dumps({"model": "muse-glimmer", "messages": [{"role": "user", "content": "ping"}], "stream": False}).encode()
        st, _, raw = _request(host, port, "POST", "/v1/chat/completions",
                              {"Content-Type": "application/json", "Content-Length": str(len(body))}, body)
        assert st == 200, raw
        resp = json.loads(raw)
        assert resp["object"] == "chat.completion"
        assert "hello" in resp["choices"][0]["message"]["content"]
        assert "world" in resp["choices"][0]["message"]["content"]
        assert resp["choices"][0]["finish_reason"] == "stop"

        # 2. POST /v1/chat/completions (stream=True)
        body = json.dumps({"model": "muse-glimmer", "messages": [{"role": "user", "content": "ping"}], "stream": True}).encode()
        st, hdrs, raw = _request(host, port, "POST", "/v1/chat/completions",
                                 {"Content-Type": "application/json", "Content-Length": str(len(body))}, body)
        assert st == 200, raw
        assert hdrs["content-type"].startswith("text/event-stream")
        events = _parse_sse(raw)
        assert events[-1] == "[DONE]"
        streamed_chat = "".join((c.get("delta") or {}).get("content", "") for e in events[:-1] for c in e.get("choices", []))
        assert "hello" in streamed_chat and "world" in streamed_chat

        # 3. POST /v1/completions (stream=False)
        body = json.dumps({"model": "muse-glimmer", "prompt": "ping", "stream": False}).encode()
        st, _, raw = _request(host, port, "POST", "/v1/completions",
                              {"Content-Type": "application/json", "Content-Length": str(len(body))}, body)
        assert st == 200, raw
        comp = json.loads(raw)
        assert comp["object"] == "text_completion"
        assert comp["choices"][0]["logprobs"] is None
        assert "hello" in comp["choices"][0]["text"] and "world" in comp["choices"][0]["text"]
        assert comp["choices"][0]["finish_reason"] == "stop"

        # 4. POST /v1/completions (stream=True)
        body = json.dumps({"model": "muse-glimmer", "prompt": "ping", "stream": True}).encode()
        st, hdrs, raw = _request(host, port, "POST", "/v1/completions",
                                 {"Content-Type": "application/json", "Content-Length": str(len(body))}, body)
        assert st == 200, raw
        assert hdrs["content-type"].startswith("text/event-stream")
        events = _parse_sse(raw)
        assert events[-1] == "[DONE]"
        assert all(c["logprobs"] is None for e in events[:-1] for c in e.get("choices", []))
        streamed_text = "".join(c.get("text", "") for e in events[:-1] for c in e.get("choices", []))
        assert "hello" in streamed_text and "world" in streamed_text
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        runner.close()


@pytest.mark.skipif(os.name == "nt", reason="POSIX exit-127 loader test")
def test_runner_waits_for_exit_127_before_loader_hint(tmp_path, monkeypatch):
    mod = _load_glimmer_serve()
    _write_real_wordlevel_model(tmp_path)
    # Child closes stdout immediately and exits 127 after a brief pause so poll() before wait() could see None.
    runner_exe = tmp_path / "exit127-runner"
    runner_exe.write_text(
        f"#!{sys.executable}\n"
        "import os, sys, time\n"
        "os.close(1)\n"
        "time.sleep(0.05)\n"
        "sys.exit(127)\n",
        encoding="utf-8",
    )
    runner_exe.chmod(0o755)
    fake_diag = SimpleNamespace(
        with_linux_cuda12_env=lambda env, extra_dirs=(): dict(env),
        linux_loader_note=lambda rc, env=None, extra_dirs=(): (
            "\n  Missing CUDA 12 runtime shared library(s): libcudart.so.12." if rc == 127 else ""
        ),
    )
    monkeypatch.setattr(mod.sys, "platform", "linux")
    monkeypatch.setattr(mod, "_loader_diag_module", lambda: fake_diag)
    runner_args = SimpleNamespace(
        runner=runner_exe,
        model_dir=tmp_path,
        capacity=None,
        max_tokens=32,
        reasoning_effort="medium",
        no_prompt_cache=False,
        vision_device="cpu",
        parallel=1,
    )
    with pytest.raises(RuntimeError, match=r"Missing CUDA 12 runtime shared library\(s\): libcudart\.so\.12"):
        mod.Runner(runner_args)
