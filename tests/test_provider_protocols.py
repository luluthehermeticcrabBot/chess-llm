"""Integration test: each user-provider protocol through litellm, against a
fake local HTTP server (stdlib http.server on 127.0.0.1, no external network).

The fake server speaks the four wire formats:
  openai-chat      POST /v1/chat/completions
  openai-responses POST /v1/responses
  anthropic        POST /v1/messages
  ollama           POST /api/chat
"""

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess_llm
from chess_llm import LLMPlayer
from model_config import ModelConfig

ENDPOINTS = {
    "/v1/chat/completions",
    "/v1/responses",
    "/v1/messages",
    "/api/chat",
}
MESSAGES = [{"role": "user", "content": "go"}]
TEXT_REPLY = "MOVE: e2e4"
FAKE_KEY = "sekrit"


# ── Response bodies ────────────────────────────────────────────────────────────

def _text_body(path, model):
    if path == "/v1/chat/completions":
        return {"id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": model,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": TEXT_REPLY}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
    if path == "/v1/responses":
        return {"id": "resp_1", "object": "response", "created_at": 0, "status": "completed",
                "model": model,
                "output": [{"type": "message", "id": "msg_1", "status": "completed",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": TEXT_REPLY,
                                         "annotations": []}]}],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}
    if path == "/v1/messages":
        return {"id": "msg_1", "type": "message", "role": "assistant", "model": model,
                "content": [{"type": "text", "text": TEXT_REPLY}],
                "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}}
    if path == "/api/chat":
        return {"model": model, "created_at": "2026-01-01T00:00:00Z",
                "message": {"role": "assistant", "content": TEXT_REPLY},
                "done": True, "done_reason": "stop",
                "prompt_eval_count": 1, "eval_count": 1}
    raise AssertionError(path)


def _tool_body(path, model):
    """make_move(move="e2e4") in each protocol's native tool-call format."""
    args = {"move": "e2e4"}
    if path == "/v1/chat/completions":
        return {"id": "chatcmpl-2", "object": "chat.completion", "created": 0, "model": model,
                "choices": [{"index": 0, "finish_reason": "tool_calls",
                             "message": {"role": "assistant", "content": None,
                                         "tool_calls": [{"id": "call_1", "type": "function",
                                                         "function": {"name": "make_move",
                                                                      "arguments": json.dumps(args)}}]}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
    if path == "/v1/responses":
        return {"id": "resp_2", "object": "response", "created_at": 0, "status": "completed",
                "model": model,
                "output": [{"type": "function_call", "id": "fc_1", "call_id": "call_1",
                            "name": "make_move", "arguments": json.dumps(args),
                            "status": "completed"}],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}
    if path == "/v1/messages":
        return {"id": "msg_2", "type": "message", "role": "assistant", "model": model,
                "content": [{"type": "tool_use", "id": "toolu_1", "name": "make_move",
                             "input": args}],
                "stop_reason": "tool_use", "usage": {"input_tokens": 1, "output_tokens": 1}}
    raise AssertionError(f"no tool-call body for {path}")


# ── Fake server ────────────────────────────────────────────────────────────────

class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep pytest output clean
        pass

    def _send(self, status, payload=None):
        body = json.dumps(payload or {}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw) if raw else {}
        except ValueError:
            body = {}
        fake = self.server.fake
        with fake.lock:
            fake.requests.append((self.path, self.headers, body))
            tool_mode = fake.tool_mode
        if self.path not in ENDPOINTS:
            # e.g. litellm's ollama model-info probe: not part of the protocol
            self._send(404, {"error": f"unknown path {self.path}"})
            return
        if tool_mode:
            payload = _tool_body(self.path, body.get("model", ""))
        else:
            payload = _text_body(self.path, body.get("model", ""))
        self._send(200, payload)


class FakeServer:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = []       # (path, headers, body)
        self.tool_mode = False
        self.httpd = HTTPServer(("127.0.0.1", 0), _Handler)
        self.httpd.fake = self
        self.port = self.httpd.server_port
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def chat_requests(self):
        """Requests to protocol endpoints only (probes like /api/show excluded)."""
        with self.lock:
            return [r for r in self.requests if r[0] in ENDPOINTS]

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture(scope="module")
def fake_server():
    srv = FakeServer()
    yield srv
    srv.close()


@pytest.fixture
def fake(fake_server, monkeypatch):
    """Per-test reset of recorded requests, plus provider config and env."""
    with fake_server.lock:
        fake_server.requests.clear()
        fake_server.tool_mode = False
    monkeypatch.setenv("FAKE_PROTO_KEY", FAKE_KEY)
    # Keep litellm/httpx from routing 127.0.0.1 through an HTTP proxy.
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    base = fake_server.base
    monkeypatch.setattr(ModelConfig, "_instance", ModelConfig({"providers": {
        # openai-chat: base WITH /v1, custom header, bearer key
        "fk-chat": {
            "base_url": f"{base}/v1",
            "protocol": "openai-chat",
            "api_key_env": "FAKE_PROTO_KEY",
            "headers": {"X-Title": "chess-llm"},
        },
        # openai-responses: base WITH /v1
        "fk-resp": {"base_url": f"{base}/v1", "protocol": "openai-responses"},
        # anthropic: base WITHOUT /v1 (litellm appends /v1/messages)
        "fk-anth": {
            "base_url": base,
            "protocol": "anthropic",
            "api_key_env": "FAKE_PROTO_KEY",
        },
        # ollama: base WITHOUT /v1 (litellm appends /api/chat)
        "fk-ollama": {"base_url": base, "protocol": "ollama"},
    }}))
    return fake_server


# ── Plain move text ────────────────────────────────────────────────────────────

CHAT_CASES = [
    ("fk-chat", "/v1/chat/completions"),
    ("fk-resp", "/v1/responses"),
    ("fk-anth", "/v1/messages"),
    ("fk-ollama", "/api/chat"),
]


@pytest.mark.parametrize("provider,path", CHAT_CASES)
def test_protocol_text_reply(fake, provider, path):
    result = chess_llm._call_llm(f"{provider}/m", "sys", MESSAGES, timeout=20)

    assert result["content"] == TEXT_REPLY
    hits = fake.chat_requests()
    assert len(hits) == 1, f"expected one request, got {[h[0] for h in hits]}"
    req_path, _headers, body = hits[0]
    assert req_path == path
    assert body["model"] == "m"


def test_openai_chat_sends_custom_header_and_bearer_key(fake):
    chess_llm._call_llm("fk-chat/m", "sys", MESSAGES, timeout=20)

    (_path, headers, _body), = fake.chat_requests()
    assert headers["X-Title"] == "chess-llm"
    assert headers["Authorization"] == f"Bearer {FAKE_KEY}"


def test_anthropic_sends_x_api_key(fake):
    chess_llm._call_llm("fk-anth/m", "sys", MESSAGES, timeout=20)

    (_path, headers, _body), = fake.chat_requests()
    assert headers["x-api-key"] == FAKE_KEY


# ── Tool calls ─────────────────────────────────────────────────────────────────

TOOL_CASES = [
    ("fk-chat", "/v1/chat/completions"),
    ("fk-resp", "/v1/responses"),
    ("fk-anth", "/v1/messages"),
]


@pytest.mark.parametrize("provider,path", TOOL_CASES)
def test_protocol_tool_call(fake, provider, path):
    fake.tool_mode = True

    result = chess_llm._call_llm(f"{provider}/m", "sys", MESSAGES,
                                 tools=LLMPlayer._TOOLS, timeout=20)

    assert result["tool_calls"] == [{"name": "make_move", "arguments": {"move": "e2e4"}}]
    (req_path, _headers, body), = fake.chat_requests()
    assert req_path == path
    assert "make_move" in json.dumps(body.get("tools"))
