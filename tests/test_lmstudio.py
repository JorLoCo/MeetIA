"""Cliente de LM Studio contra un servidor HTTP falso (sin red ni modelos reales)."""

from __future__ import annotations

import dataclasses
import json
import socket
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from meetia.ai.lmstudio import (
    DEFAULT_CONTEXT_TOKENS,
    LMSTUDIO_CONTEXT_TOKENS,
    LLMCancelled,
    LLMConfig,
    LLMError,
    LLMTruncated,
    chat_json,
    list_models,
    prepare_model,
)

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
MESSAGES = [{"role": "user", "content": "hola"}]

Handler = Callable[[BaseHTTPRequestHandler, dict], None]


def sse(handler: BaseHTTPRequestHandler, deltas: list[dict], delay: float = 0.0, finish: str = "stop") -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.end_headers()
    for index, delta in enumerate(deltas):
        last = index == len(deltas) - 1
        chunk = {"choices": [{"delta": delta, "finish_reason": finish if last else None}]}
        handler.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        handler.wfile.flush()
        time.sleep(delay)
    handler.wfile.write(b"data: [DONE]\n\n")


def reply(handler: BaseHTTPRequestHandler, data: object, status: int = 200) -> None:
    payload = json.dumps(data).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(payload)))
    handler.end_headers()
    handler.wfile.write(payload)


class FakeServer:
    def __init__(self) -> None:
        self.on_post: Handler = lambda h, body: sse(h, [{"content": '{"ok": true}'}])
        self.requests: list[dict] = []
        # Lo que responde la API propia de LM Studio (None: un LM Studio sin ella).
        self.models: list[dict] | None = [{"key": "m", "variants": ["m@q4_k_m"], "loaded_instances": []}]
        self.loads: list[dict] = []
        server = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # silencio en la salida de pytest
                pass

            def do_GET(self) -> None:
                if self.path == "/api/v1/models":
                    if server.models is None:
                        reply(self, {"error": "Unexpected endpoint"}, 404)
                    else:
                        reply(self, {"models": server.models})
                    return
                reply(self, {"data": [{"id": "qwen2.5-7b-instruct"}, {"id": "text-embedding-nomic"}]})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/v1/models/load":
                    server.loads.append(body)
                    reply(self, {"status": "loaded", "load_config": {"context_length": body["context_length"]}})
                    return
                server.requests.append(body)
                try:
                    server.on_post(self, body)
                except (ConnectionError, OSError):
                    pass  # el cliente cerró la conexión (cancelación)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.config = LLMConfig(base_url=f"http://127.0.0.1:{self.httpd.server_port}/v1", model="m")
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


@pytest.fixture
def server() -> Iterator[FakeServer]:
    fake = FakeServer()
    yield fake
    fake.httpd.shutdown()
    fake.httpd.server_close()


def test_streamed_json_is_assembled(server: FakeServer) -> None:
    server.on_post = lambda h, body: sse(h, [{"role": "assistant"}, {"content": '{"ok"'}, {"content": ": true}"}])
    assert chat_json(server.config, MESSAGES, SCHEMA, threading.Event()) == {"ok": True}
    request = server.requests[0]
    assert request["model"] == "m" and request["stream"] is True and request["temperature"] == 0
    assert request["response_format"]["json_schema"]["schema"] == SCHEMA


def test_reasoning_only_answer_explains_the_problem(server: FakeServer) -> None:
    server.on_post = lambda h, body: sse(h, [{"reasoning_content": "Thinking..."}] * 3, finish="length")
    with pytest.raises(LLMError, match="razonamiento"):
        chat_json(server.config, MESSAGES, SCHEMA, threading.Event())


def test_truncated_json_is_reported(server: FakeServer) -> None:
    server.on_post = lambda h, body: sse(h, [{"content": '{"ok": tr'}], finish="length")
    with pytest.raises(LLMTruncated, match="agotaron los tokens"):
        chat_json(server.config, MESSAGES, SCHEMA, threading.Event())


def test_http_error_message_is_extracted(server: FakeServer) -> None:
    def not_found(handler: BaseHTTPRequestHandler, body: dict) -> None:
        payload = json.dumps({"error": {"message": "Model 'm' not found"}}).encode()
        handler.send_response(404)
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)

    server.on_post = not_found
    with pytest.raises(LLMError, match="404: Model 'm' not found"):
        chat_json(server.config, MESSAGES, SCHEMA, threading.Event())


def test_server_not_running() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]  # puerto libre: nadie escucha al cerrarlo
    config = LLMConfig(base_url=f"http://127.0.0.1:{port}/v1", timeout_s=5)
    with pytest.raises(LLMError, match="No se pudo conectar con LM Studio"):
        chat_json(config, MESSAGES, SCHEMA, threading.Event())


def test_cancel_stops_reading_the_stream(server: FakeServer) -> None:
    server.on_post = lambda h, body: sse(h, [{"content": " "}] * 200, delay=0.02)
    cancel = threading.Event()
    threading.Timer(0.2, cancel.set).start()
    started = time.monotonic()
    with pytest.raises(LLMCancelled):
        chat_json(server.config, MESSAGES, SCHEMA, cancel)
    assert time.monotonic() - started < 2  # el flujo completo duraría 4 s


def test_list_models_skips_embeddings(server: FakeServer) -> None:
    assert list_models(server.config) == ["qwen2.5-7b-instruct"]


def test_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEETIA_LLM_URL", "http://otra:9999/v1/")
    monkeypatch.setenv("MEETIA_LLM_MODEL", "llama")
    assert LLMConfig.from_env() == LLMConfig(base_url="http://otra:9999/v1", model="llama")
    assert LLMConfig.from_env("elegido").model == "elegido"
    assert LLMConfig.from_env().context_tokens == DEFAULT_CONTEXT_TOKENS == 16384
    assert LLMConfig.from_env().api_url == "http://otra:9999/api/v1"


@pytest.mark.parametrize(("value", "context"), [("8192", 8192), ("1000", 4096), ("mucho", 16384)])
def test_context_from_env(monkeypatch: pytest.MonkeyPatch, value: str, context: int) -> None:
    monkeypatch.setenv("MEETIA_LLM_CONTEXT", value)
    assert LLMConfig.from_env().context_tokens == context


def test_model_not_loaded_is_loaded_with_the_configured_context(server: FakeServer) -> None:
    config = dataclasses.replace(server.config, context_tokens=8192)
    assert prepare_model(config) == 8192
    assert server.loads == [{"model": "m", "context_length": 8192, "echo_load_config": True}]


def test_loaded_model_is_used_as_it_is(server: FakeServer) -> None:
    server.models = [{"key": "otro", "loaded_instances": []},
                     {"key": "m", "loaded_instances": [{"id": "m", "config": {"context_length": 4096}}]}]
    assert prepare_model(server.config) == 4096
    assert server.loads == []


def test_model_can_be_named_by_its_variant(server: FakeServer) -> None:
    config = dataclasses.replace(server.config, model="m@q4_k_m")
    assert prepare_model(config) == 16384
    assert server.loads[0]["model"] == "m@q4_k_m"


def test_model_not_downloaded(server: FakeServer) -> None:
    server.models = [{"key": "otro", "loaded_instances": []}]
    with pytest.raises(LLMError, match="no está descargado"):
        prepare_model(server.config)


def test_older_lmstudio_loads_on_demand(server: FakeServer) -> None:
    server.models = None
    assert prepare_model(server.config) == LMSTUDIO_CONTEXT_TOKENS == 4096
    assert server.loads == []
