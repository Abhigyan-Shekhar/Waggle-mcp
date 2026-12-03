from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import anyio
import pytest

from waggle.config import AppConfig
from waggle.errors import AuthorizationError, ServiceUnavailableError
from waggle.protocol.mcp import http as mcp_http
from waggle.protocol.mcp.http import MCPHttpApp


class FakeMetrics:
    def increment(self, *args: Any, **kwargs: Any) -> None:
        pass

    def observe(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_gauge(self, *args: Any, **kwargs: Any) -> None:
        pass


class FakeTenantGraph:
    tenant_id = "tenant-a"

    def emit_audit_event(self, **kwargs: Any) -> None:
        pass


class FakeRootGraph:
    def __init__(self, scopes: set[str] | None = None) -> None:
        self.scopes = scopes or {"graph:read"}

    def authenticate_api_key(self, raw_api_key: str) -> Any:
        assert raw_api_key == "test-key"

        def require_scope(scope: str) -> None:
            if scope not in self.scopes:
                raise AuthorizationError(f"Missing test scope: {scope}")

        return SimpleNamespace(
            tenant_id="tenant-a",
            api_key_id="key-a",
            name="test key",
            require_scope=require_scope,
        )

    def for_tenant(self, tenant_id: str) -> FakeTenantGraph:
        assert tenant_id == "tenant-a"
        return FakeTenantGraph()


class FakeRateLimiter:
    async def check_rate(self, api_key_id: str, *, is_write: bool) -> None:
        pass

    @asynccontextmanager
    async def concurrency_slot(self, api_key_id: str):
        yield


def make_http_service(mcp_app: Any, scopes: set[str] | None = None) -> MCPHttpApp:
    config = AppConfig.from_env()
    config.request_timeout_seconds = 30
    service = MCPHttpApp.__new__(MCPHttpApp)
    service.config = config
    service.metrics = FakeMetrics()
    service._root_graph = FakeRootGraph(scopes)
    service.rate_limiter = FakeRateLimiter()
    service.ready = True
    service.draining = False
    service._mcp_app = mcp_app
    return service


async def call_mcp_asgi(
    service: MCPHttpApp,
    *,
    content_type: str = "application/json",
    body: bytes = b'{"method":"tools/call","params":{"name":"query_graph"}}',
    receive_override: Any | None = None,
) -> list[dict[str, Any]]:
    messages = [
        {
            "type": "http.request",
            "body": body,
            "more_body": False,
        }
    ]
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        if messages:
            return messages.pop(0)
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "headers": [
            (b"x-api-key", b"test-key"),
            (b"content-type", content_type.encode("ascii")),
        ],
        "client": ("127.0.0.1", 12345),
    }
    await service.mcp_asgi(scope, receive_override or receive, send)
    return sent


def test_mcp_asgi_does_not_send_error_response_after_stream_started() -> None:
    async def started_then_failed(scope: Any, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise ServiceUnavailableError("stream failed")

    sent = anyio.run(call_mcp_asgi, make_http_service(started_then_failed))

    response_starts = [message for message in sent if message["type"] == "http.response.start"]
    assert response_starts == [{"type": "http.response.start", "status": 200, "headers": []}]


def test_mcp_asgi_sends_error_response_before_stream_started() -> None:
    async def failed_before_start(scope: Any, receive: Any, send: Any) -> None:
        raise ServiceUnavailableError("not started")

    sent = anyio.run(call_mcp_asgi, make_http_service(failed_before_start))

    response_starts = [message for message in sent if message["type"] == "http.response.start"]
    assert len(response_starts) == 1
    assert response_starts[0]["status"] == 503


def test_mcp_asgi_rejects_unsupported_content_type_without_processing_body() -> None:
    app_called = False
    receive_calls = 0

    async def mcp_app(scope: Any, receive: Any, send: Any) -> None:
        nonlocal app_called
        app_called = True

    async def receive() -> dict[str, Any]:
        nonlocal receive_calls
        receive_calls += 1
        raise AssertionError("unsupported content types must be rejected before reading the body")

    sent = anyio.run(
        lambda: call_mcp_asgi(
            make_http_service(mcp_app),
            content_type="text/plain; charset=utf-8",
            receive_override=receive,
        )
    )

    assert app_called is False
    assert receive_calls == 0
    response_starts = [message for message in sent if message["type"] == "http.response.start"]
    assert response_starts[0]["status"] == 415
    response_body = next(message["body"] for message in sent if message["type"] == "http.response.body")
    assert b"unsupported_media_type" in response_body


def test_full_source_query_requires_transcript_read_scope() -> None:
    body = (
        b'{"method":"tools/call","params":{"name":"query_graph",'
        b'"arguments":{"query":"synthetic","include_source":true}}}'
    )
    app_called = False

    async def mcp_app(scope: Any, receive: Any, send: Any) -> None:
        nonlocal app_called
        app_called = True
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    denied = anyio.run(lambda: call_mcp_asgi(make_http_service(mcp_app), body=body))
    denied_status = next(message["status"] for message in denied if message["type"] == "http.response.start")
    assert denied_status == 403
    assert app_called is False

    authorized = anyio.run(
        lambda: call_mcp_asgi(
            make_http_service(mcp_app, {"graph:read", "transcript:read"}),
            body=body,
        )
    )
    authorized_status = next(
        message["status"] for message in authorized if message["type"] == "http.response.start"
    )
    assert authorized_status == 200
    assert app_called is True


def test_mcp_http_live_allowlist_excludes_testserver(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeServer:
        def streamable_http_app(self, **kwargs: Any) -> Any:
            captured.update(kwargs)

            async def app(scope: Any, receive: Any, send: Any) -> None:
                pass

            app.router = SimpleNamespace(lifespan_context=lambda app: None)
            return app

    def fake_build_waggle_server(**kwargs: Any) -> tuple[FakeServer, Any]:
        return FakeServer(), object()

    monkeypatch.setattr(mcp_http, "build_waggle_server", fake_build_waggle_server)
    config = AppConfig.from_env()
    config.api_key_environment = "live"

    MCPHttpApp(root_graph=object(), config=config, metrics=FakeMetrics())

    settings = captured["transport_security"]
    assert "testserver" not in settings.allowed_hosts
    assert "http://testserver" not in settings.allowed_origins
