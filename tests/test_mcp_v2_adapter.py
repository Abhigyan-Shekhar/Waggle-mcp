from __future__ import annotations

import json
import logging
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from typing import Any

import anyio
import mcp.types as types
import numpy as np
import pytest

from waggle.config import AppConfig
from waggle.graph import MemoryGraph
from waggle.logging_utils import JsonLogFormatter
from waggle.metrics import MetricsRegistry
from waggle.models import (
    EvidenceRecord,
    FusionHit,
    HybridHit,
    Node,
    NodeType,
    PrimeContextResult,
    ReplayHit,
    SubgraphResult,
)
from waggle.protocol.mcp.adapter import WagglemcpAdapter
from waggle.protocol.mcp.server import build_waggle_server
from waggle.serializer import serialize_subgraph
from waggle.tools.dispatcher import WaggleToolDispatcher
from waggle.tools.results import WaggleToolResult

SYNTHETIC_API_KEY = "sk-SYNTHETICVALUE0123456789abcdef"
SYNTHETIC_PASSWORD = "password=SYNTHETIC_PASSWORD_VALUE"


class FakeEmbeddingModel:
    model_name = "fake-model"
    model_id = "fake-model:deterministic-v1"
    warmup_status = "disabled"
    warmup_error = ""

    def embed(self, text: str) -> np.ndarray:
        vector = np.zeros(8, dtype=np.float32)
        for token in text.lower().split():
            vector[sum(ord(character) for character in token) % len(vector)] += 1.0
        norm = np.linalg.norm(vector)
        if norm == 0.0:
            return vector
        return vector / norm

    def to_bytes(self, embedding: np.ndarray) -> bytes:
        return embedding.astype(np.float32).tobytes()

    def from_bytes(self, data: bytes) -> np.ndarray:
        return np.frombuffer(data, dtype=np.float32)

    def cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        a_norm = np.linalg.norm(a)
        b_norm = np.linalg.norm(b)
        if a_norm == 0.0 or b_norm == 0.0:
            return 0.0
        return float(np.dot(a, b) / (a_norm * b_norm))


def make_adapter(tmp_path: Path) -> WagglemcpAdapter:
    config = AppConfig.from_env()
    config.startup_mode = "normal"
    graph = MemoryGraph(tmp_path / "mcp-v2.db", FakeEmbeddingModel(), tenant_id="test-tenant")
    dispatcher = WaggleToolDispatcher(graph=graph, config=config, metrics=MetricsRegistry())
    return WagglemcpAdapter(dispatcher=dispatcher)


def test_list_tools_uses_v2_snake_case_schema(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)

    result = anyio.run(adapter.on_list_tools, SimpleNamespace(request_id="r1", request=None), None)

    assert result.tools
    query_graph = next(tool for tool in result.tools if tool.name == "query_graph")
    assert query_graph.input_schema["type"] == "object"
    assert query_graph.input_schema["properties"]["include_source"]["default"] is False
    assert "include_source" not in query_graph.input_schema.get("required", [])
    dumped = query_graph.model_dump(mode="json", by_alias=False)
    assert "input_schema" in dumped
    assert "inputSchema" not in dumped


def test_list_tools_preserves_mcp_annotations(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)

    result = anyio.run(adapter.on_list_tools, SimpleNamespace(request_id="r1", request=None), None)

    tools = {tool.name: tool for tool in result.tools}
    assert tools["get_stats"].annotations.read_only_hint is True
    assert tools["query_graph"].annotations.read_only_hint is False
    assert tools["query_graph"].annotations.idempotent_hint is False
    assert tools["query_graph"].annotations.destructive_hint is False
    assert tools["store_node"].annotations.read_only_hint is False
    assert tools["delete_node"].annotations.destructive_hint is True


def test_query_graph_source_opt_in_schema_is_optional_and_disabled_by_default(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    query_graph = next(tool for tool in adapter._dispatcher.list_tools() if tool.name == "query_graph")

    assert query_graph.input_schema["properties"]["include_source"]["default"] is False
    assert "include_source" not in query_graph.input_schema.get("required", [])


def test_call_tool_validation_failure_returns_is_error(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)

    result = anyio.run(
        adapter.on_call_tool,
        SimpleNamespace(request_id="r1", request=None),
        types.CallToolRequestParams(name="query_graph", arguments={}),
    )

    assert result.is_error is True
    assert result.structured_content["error_code"] == "validation_failed"
    assert "query" in result.content[0].text


def test_query_graph_bounds_transcript_output_and_allows_explicit_source_opt_in(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    graph = adapter._dispatcher._graph
    tail = "SYNTHETIC_SOURCE_TAIL_SENTINEL"
    source_text = "AURELIA retrieval marker " + ("ordinary context " * 35) + tail
    graph.observe_conversation(
        user_message=source_text,
        assistant_response="I recorded the AURELIA retrieval marker.",
        project="alpha",
        session_id="source-session",
    )

    for mode in ("verbatim", "hybrid"):
        result = _call_tool(
            adapter,
            "query_graph",
            {"query": "AURELIA retrieval marker", "project": "alpha", "retrieval_mode": mode},
        )
        response_text = result.content[0].text + json.dumps(result.structured_content, sort_keys=True)

        assert result.is_error is False
        assert tail not in response_text
        assert "source-session" in response_text
        replay_hits = result.structured_content["replay_hits"]
        assert replay_hits
        assert all(len(hit["transcript_text"]) <= 280 for hit in replay_hits)
        assert all(len(hit["transcript_snippet"]) <= 280 for hit in replay_hits)
        for hit in result.structured_content["hybrid_hits"]:
            if hit["source"] in {"transcript", "both"}:
                assert len(hit["content"]) <= 400

    full_source = _call_tool(
        adapter,
        "query_graph",
        {
            "query": "AURELIA retrieval marker",
            "project": "alpha",
            "retrieval_mode": "verbatim",
            "include_source": True,
        },
    )
    assert full_source.is_error is False
    assert tail in json.dumps(full_source.structured_content, sort_keys=True)
    assert tail in full_source.content[0].text


def test_query_and_prime_context_payloads_bound_nested_source_fields(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    graph = adapter._dispatcher._graph
    source_text = "SYNTHETIC_SOURCE_START " + ("evidence context " * 30) + "SYNTHETIC_SOURCE_END"
    node = Node(
        label=source_text,
        content=source_text,
        node_type=NodeType.FACT,
        source_prompt=source_text,
        metadata={"nested_source": {"excerpt": source_text}},
        tags=[source_text],
        evidence_records=[EvidenceRecord(source_text=source_text, session_id="source-session", turn_index=3)],
    )
    replay_hit = ReplayHit(
        session_id="source-session",
        turn_index=3,
        transcript_text=source_text,
        transcript_snippet=source_text[:280],
    )
    subgraph = SubgraphResult(
        nodes=[node],
        replay_hits=[replay_hit],
        fusion_hits=[FusionHit(content=source_text, source_lane="replay")],
        hybrid_hits=[
            HybridHit(
                content=source_text,
                source="transcript",
                reasoning_from_reranker=source_text,
            )
        ],
        retrieval_mode="hybrid",
    )
    payload = adapter._dispatcher._subgraph_payload(subgraph)
    encoded_payload = json.dumps(payload, sort_keys=True)

    assert "SYNTHETIC_SOURCE_END" not in encoded_payload
    assert payload["nodes"][0]["source_prompt"] == source_text[:280]
    assert payload["nodes"][0]["evidence_records"][0]["source_text"] == source_text[:280]
    assert payload["nodes"][0]["label"] == source_text[:400]
    assert payload["nodes"][0]["content"] == source_text[:400]
    assert payload["nodes"][0]["tags"] == [source_text[:400]]
    assert payload["nodes"][0]["metadata"]["nested_source"]["excerpt"] == source_text[:400]
    assert payload["replay_hits"][0]["session_id"] == "source-session"
    assert len(payload["fusion_hits"][0]["content"]) <= 400
    assert len(payload["hybrid_hits"][0]["content"]) <= 400
    assert len(payload["hybrid_hits"][0]["reasoning_from_reranker"]) <= 400
    full_payload = adapter._dispatcher._subgraph_payload(subgraph, include_source=True)
    assert "SYNTHETIC_SOURCE_END" in json.dumps(full_payload, sort_keys=True)
    assert full_payload["nodes"][0]["metadata"]["nested_source"]["excerpt"] == source_text
    text_payload = serialize_subgraph(
        SubgraphResult(
            nodes=[node],
            replay_hits=[replay_hit],
            fusion_hits=[FusionHit(content=source_text, source_lane="replay")],
            retrieval_mode="graph",
        )
    )
    assert "SYNTHETIC_SOURCE_END" not in text_payload
    assert "SYNTHETIC_SOURCE_END" not in serialize_subgraph(subgraph)
    full_text_payload = serialize_subgraph(
        SubgraphResult(
            nodes=[node],
            replay_hits=[replay_hit],
            fusion_hits=[FusionHit(content=source_text, source_lane="replay")],
            retrieval_mode="graph",
        ),
        include_source=True,
    )
    assert "SYNTHETIC_SOURCE_END" in full_text_payload

    prime_result = PrimeContextResult(
        project="alpha",
        summary=f"Recent transcript excerpts\n{source_text[:280]}",
        nodes=[node],
        replay_hits=[replay_hit],
    )
    graph.prime_context = lambda **kwargs: prime_result  # type: ignore[method-assign]
    prime = _call_tool(adapter, "prime_context", {"project": "alpha"})
    prime_payload = json.dumps(prime.structured_content, sort_keys=True)

    assert prime.is_error is False
    assert "SYNTHETIC_SOURCE_END" not in prime.content[0].text + prime_payload
    assert prime.structured_content["replay_hits"][0]["session_id"] == "source-session"
    assert len(prime.structured_content["replay_hits"][0]["transcript_text"]) <= 280


def test_alias_defaults_are_applied_before_schema_validation(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)

    result = anyio.run(
        adapter.on_call_tool,
        SimpleNamespace(request_id="r1", request=None),
        types.CallToolRequestParams(name="query_abhi", arguments={}),
    )

    assert result.is_error is True
    assert result.structured_content["error_code"] == "validation_failed"
    assert "input_path" in result.content[0].text


def _call_tool(adapter: WagglemcpAdapter, name: str, arguments: dict[str, Any]) -> types.CallToolResult:
    return anyio.run(
        adapter.on_call_tool,
        SimpleNamespace(request_id="r-sensitive", request=None),
        types.CallToolRequestParams(name=name, arguments=arguments),
    )


def _assert_sensitive_values_absent(
    result: types.CallToolResult,
    records: list[logging.LogRecord],
    *sensitive_values: str,
) -> None:
    formatter = JsonLogFormatter()
    encoded_records = [json.dumps(record.__dict__, default=str) + formatter.format(record) for record in records]
    response = result.content[0].text + json.dumps(result.structured_content, sort_keys=True)

    for value in sensitive_values:
        assert value not in response
        assert all(value not in encoded_record for encoded_record in encoded_records)

    assert result.is_error is True
    assert result.structured_content["error_code"] == "validation_failed"
    assert records
    assert all(record.exc_info is None for record in records)
    assert all(record.exc_text is None for record in records)
    assert all(record.stack_info is None for record in records)


def test_schema_enum_rejection_does_not_log_or_return_synthetic_api_key(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    adapter = make_adapter(tmp_path)
    caplog.set_level(logging.WARNING, logger="waggle.tools.dispatcher")

    result = _call_tool(
        adapter,
        "store_node",
        {"label": "Safe label", "content": "Safe content", "node_type": SYNTHETIC_API_KEY},
    )
    records = [record for record in caplog.records if record.name == "waggle.tools.dispatcher"]

    _assert_sensitive_values_absent(result, records, SYNTHETIC_API_KEY)
    assert "enum constraint failed" in result.content[0].text
    assert records[0].getMessage() == "tool_call_rejected code=validation_failed"


def test_malformed_content_mapping_does_not_log_or_return_synthetic_credentials(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    adapter = make_adapter(tmp_path)
    caplog.set_level(logging.WARNING, logger="waggle.tools.dispatcher")
    malformed_content = {"api_key": SYNTHETIC_API_KEY, "password": SYNTHETIC_PASSWORD}

    result = _call_tool(
        adapter,
        "store_node",
        {"label": "Safe label", "content": malformed_content, "node_type": "note"},
    )
    records = [record for record in caplog.records if record.name == "waggle.tools.dispatcher"]

    _assert_sensitive_values_absent(result, records, SYNTHETIC_API_KEY, SYNTHETIC_PASSWORD)
    assert "type constraint failed" in result.content[0].text


def test_schema_password_rejection_does_not_retain_traceback(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    adapter = make_adapter(tmp_path)
    caplog.set_level(logging.WARNING, logger="waggle.tools.dispatcher")

    result = _call_tool(
        adapter,
        "store_node",
        {
            "label": "Safe label",
            "content": "Safe content",
            "node_type": SYNTHETIC_PASSWORD,
        },
    )
    records = [record for record in caplog.records if record.name == "waggle.tools.dispatcher"]

    _assert_sensitive_values_absent(result, records, SYNTHETIC_PASSWORD)
    assert "enum constraint failed" in result.content[0].text


def test_unexpected_dispatch_errors_keep_traceback_logging(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = make_adapter(tmp_path)
    caplog.set_level(logging.ERROR, logger="waggle.tools.dispatcher")

    def fail_add_node(**kwargs: Any) -> None:
        del kwargs
        raise RuntimeError("synthetic backend failure")

    monkeypatch.setattr(adapter.graph, "add_node", fail_add_node)
    result = _call_tool(
        adapter,
        "store_node",
        {"label": "Safe label", "content": "Safe content", "node_type": "note"},
    )
    records = [record for record in caplog.records if record.name == "waggle.tools.dispatcher"]

    assert result.is_error is True
    assert "synthetic backend failure" in result.content[0].text
    assert len(records) == 1
    assert records[0].getMessage() == "tool_call_failed"
    assert records[0].exc_info is not None
    assert isinstance(records[0].exc_info[1], RuntimeError)
    assert "synthetic backend failure" in JsonLogFormatter().format(records[0])


def test_concurrent_http_calls_keep_tenant_graph_request_local(tmp_path: Path) -> None:
    config = AppConfig.from_env()
    config.startup_mode = "normal"
    root_graph = MemoryGraph(tmp_path / "mcp-v2-tenants.db", FakeEmbeddingModel(), tenant_id="root")
    dispatcher = WaggleToolDispatcher(graph=root_graph, config=config, metrics=MetricsRegistry())
    adapter = WagglemcpAdapter(dispatcher=dispatcher)
    barrier = Barrier(2)

    def fake_call_tool(
        name: str,
        arguments: dict[str, Any],
        context: Any,
        graph_override: Any | None = None,
    ) -> WaggleToolResult:
        del name, arguments, context
        barrier.wait(timeout=5)
        graph = graph_override or dispatcher._graph
        tenant_id = getattr(graph, "tenant_id", "")
        return WaggleToolResult(text=tenant_id, structured={"tenant_id": tenant_id}, is_error=False)

    dispatcher.call_tool = fake_call_tool  # type: ignore[method-assign]

    def make_ctx(tenant_id: str) -> SimpleNamespace:
        state = SimpleNamespace(tenant_id=tenant_id, request_id=f"req-{tenant_id}", api_key_id=f"key-{tenant_id}")
        return SimpleNamespace(request=SimpleNamespace(state=state))

    async def call_for_tenant(tenant_id: str) -> str:
        result = await adapter.on_call_tool(
            make_ctx(tenant_id),
            types.CallToolRequestParams(name="query_graph", arguments={"query": "hello"}),
        )
        return str(result.structured_content["tenant_id"])

    async def run_concurrently() -> tuple[str, str]:
        results: dict[str, str] = {}

        async with anyio.create_task_group() as task_group:

            async def worker(tenant_id: str) -> None:
                results[tenant_id] = await call_for_tenant(tenant_id)

            task_group.start_soon(worker, "tenant-a")
            task_group.start_soon(worker, "tenant-b")

        return results["tenant-a"], results["tenant-b"]

    assert anyio.run(run_concurrently) == ("tenant-a", "tenant-b")
    assert dispatcher._graph is root_graph


def test_build_waggle_server_does_not_import_legacy_server_compat(tmp_path: Path) -> None:
    config = AppConfig.from_env()
    config.startup_mode = "normal"
    graph = MemoryGraph(tmp_path / "mcp-v2-server.db", FakeEmbeddingModel(), tenant_id="test-tenant")

    server, adapter = build_waggle_server(graph=graph, config=config)

    assert type(server).__name__ == "Server"
    assert isinstance(adapter, WagglemcpAdapter)
    assert hasattr(server, "streamable_http_app")
