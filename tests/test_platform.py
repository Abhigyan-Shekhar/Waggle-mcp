from __future__ import annotations

import asyncio
import base64
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from starlette.testclient import TestClient

import waggle
import waggle.graph as sqlite_graph
from waggle.auth import hash_api_key, verify_api_key
from waggle.config import AppConfig
from waggle.errors import (
    AuthenticationError,
    RateLimitExceededError,
    ValidationFailure,
)
from waggle.graph import MemoryGraph
from waggle.metrics import MetricsRegistry
from waggle.models import NodeType
from waggle.rate_limit import RateLimiter
from waggle.server import WaggleServer, create_http_application


class FakeEmbeddingModel:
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


def make_graph(tmp_path: Path, tenant_id: str = "local-default") -> MemoryGraph:
    return MemoryGraph(tmp_path / "memory.db", FakeEmbeddingModel(), tenant_id=tenant_id)


def make_http_config(tmp_path: Path, **overrides: object) -> AppConfig:
    config = AppConfig(
        backend="neo4j",
        transport="http",
        model_name="fake-model",
        db_path=str(tmp_path / "memory.db"),
        default_tenant_id="local-default",
        http_host="127.0.0.1",
        http_port=8080,
        log_level="INFO",
        rate_limit_rpm=10,
        write_rate_limit_rpm=5,
        max_concurrent_requests=2,
        max_payload_bytes=1024 * 1024,
        request_timeout_seconds=30,
        export_dir=None,
        neo4j_uri="bolt://localhost:7687",
        neo4j_username="neo4j",
        neo4j_password="secret",
        neo4j_database="neo4j",
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def insert_transcript_record(
    graph: MemoryGraph, *, project: str, session_id: str, role: str, turn_index: int, text: str
) -> None:
    with graph._lock, graph._connect() as connection:
        graph._store_transcript_record(
            connection,
            agent_id="codex",
            project=project,
            session_id=session_id,
            observed_at=datetime(2026, 5, 1, tzinfo=UTC),
            turn_index=turn_index,
            role=role,
            transcript_text=text,
            metadata={},
            message_identity=f"{session_id}:{turn_index}:{role}",
        )


def test_api_key_hashing_round_trip() -> None:
    hashed = hash_api_key("secret-token")
    assert hashed != "secret-token"
    assert verify_api_key("secret-token", hashed) is True
    assert verify_api_key("wrong-token", hashed) is False


def test_api_key_record_tracks_prefix_and_last_used(tmp_path: Path) -> None:
    graph = make_graph(tmp_path)

    created = graph.create_api_key("tenant-http", "http-test", created_by="ops@example.com")
    assert created.record.prefix.startswith("sk_test_")
    assert created.record.created_by == "ops@example.com"

    authenticated = graph.authenticate_api_key(created.raw_api_key)

    assert authenticated.prefix == created.record.prefix
    assert authenticated.last_used_at is not None


@pytest.mark.parametrize("has_public_prefix", [False, True])
def test_legacy_api_key_is_hardened_before_first_use(tmp_path: Path, has_public_prefix: bool) -> None:
    raw_key = "sk_test_12345678.legacy-test-token"
    # A verifier written by releases preceding Argon2id.
    old_hash = "V-JSB9ifRS2GB2f0ifIyyMiQUUn7XCuZUVjVNa2pJms="
    with make_graph(tmp_path) as graph:
        issued = graph.create_api_key("legacy", "old", scopes=["graph:read"])
        with graph._lock, graph._connect() as connection:
            connection.execute(
                "UPDATE api_keys SET key_hash = ?, prefix = ? WHERE api_key_id = ?",
                (old_hash, "sk_test_12345678" if has_public_prefix else old_hash[:16], issued.record.api_key_id),
            )

    with make_graph(tmp_path) as graph:
        wrapped = graph.list_api_keys("legacy")[0]
        assert wrapped.key_hash.startswith("bcrypt_sha256$")
        assert old_hash[:16] not in wrapped.prefix
        assert verify_api_key(raw_key, wrapped.key_hash)
        with pytest.raises(AuthenticationError):
            graph.authenticate_api_key("sk_test_12345678.incorrect")
        authenticated = graph.authenticate_api_key(raw_key)
        assert authenticated.api_key_id == issued.record.api_key_id
        assert authenticated.scopes == ["graph:read"]
        assert authenticated.key_hash.startswith("$argon2id$")
        assert graph.list_api_keys("legacy")[0].key_hash == authenticated.key_hash

    with make_graph(tmp_path) as graph:
        assert graph.authenticate_api_key(raw_key).api_key_id == issued.record.api_key_id


@pytest.mark.parametrize("lookup_name", ["matching_api_key", "prefixless_api_key_hash"])
def test_concurrent_first_logins_find_the_promoted_api_key(tmp_path: Path, monkeypatch, lookup_name: str) -> None:
    raw_key = "sk_test_12345678.legacy-test-token"
    old_hash = "V-JSB9ifRS2GB2f0ifIyyMiQUUn7XCuZUVjVNa2pJms="
    with make_graph(tmp_path) as setup:
        issued = setup.create_api_key("legacy", scopes=["graph:read"])
        with setup._connect() as connection:
            connection.execute(
                "UPDATE api_keys SET key_hash = ?, prefix = '' WHERE api_key_id = ?",
                (old_hash, issued.record.api_key_id),
            )

    with make_graph(tmp_path) as reader, make_graph(tmp_path) as peer:
        lookup = getattr(sqlite_graph, lookup_name)
        peer_logins = []

        def lookup_then_promote(*args):
            result = lookup(*args)
            monkeypatch.setattr(sqlite_graph, lookup_name, lookup)
            peer_logins.append(peer.authenticate_api_key(raw_key))
            return result

        # The independent connection commits after the public lookup has missed,
        # or just before the original login consults the legacy hash index.
        monkeypatch.setattr(sqlite_graph, lookup_name, lookup_then_promote)
        authenticated = reader.authenticate_api_key(raw_key)
        assert authenticated.api_key_id == peer_logins[0].api_key_id == issued.record.api_key_id
        assert authenticated.key_hash == peer_logins[0].key_hash
        assert authenticated.prefix == "sk_test_12345678"
        assert authenticated.scopes == ["graph:read"]


def test_prefixless_api_keys_use_one_indexed_bcrypt_lookup(tmp_path: Path, monkeypatch) -> None:
    from unittest.mock import Mock

    from waggle.auth import prefixless_api_key_hash

    # These historical tokens are fully opaque; no part can become a display prefix.
    first = "fixture-historical-opaque-first"
    second = "fixture-historical-opaque-second"
    fixtures = [
        ("tenant-a", "cU94a1WaE5JFgO_e2DUtHrAv-TY-eenv0VLGQKqzcpg="),
        ("tenant-b", "bRd_9qwi_XCNb_uM8QG8x7xanCv-1S9aj-CkQOid-LU="),
    ]
    with make_graph(tmp_path) as graph:
        for tenant, old_hash in [*fixtures, ("corrupt", "!" * 44)]:
            issued = graph.create_api_key(tenant)
            with graph._connect() as connection:
                connection.execute(
                    "UPDATE api_keys SET key_hash = ?, prefix = '' WHERE api_key_id = ?",
                    (old_hash, issued.record.api_key_id),
                )

    lookup = Mock(wraps=prefixless_api_key_hash)
    monkeypatch.setattr("waggle.graph.prefixless_api_key_hash", lookup)
    with make_graph(tmp_path) as graph:
        for raw, (tenant, _) in zip((first, second), fixtures, strict=True):
            record = graph.authenticate_api_key(raw)
            assert record.tenant_id == tenant
            assert record.prefix == ""
            assert record.key_hash.startswith("bcrypt_sha256$")
        with pytest.raises(AuthenticationError):
            graph.authenticate_api_key("different-fixture")
        assert lookup.call_count == 3


def test_api_key_prefix_collisions_do_not_select_the_wrong_tenant(tmp_path: Path, monkeypatch) -> None:
    keys = iter(["sk_test_12345678.first", "sk_test_12345678.second"])
    monkeypatch.setattr("waggle.graph.generate_api_key", lambda environment: next(keys))
    with make_graph(tmp_path) as graph:
        first = graph.create_api_key("one")
        second = graph.create_api_key("two")
        assert graph.authenticate_api_key(second.raw_api_key).tenant_id == "two"
        graph.revoke_api_key(first.record.api_key_id)
        with pytest.raises(AuthenticationError):
            graph.authenticate_api_key(first.raw_api_key)
        assert graph.authenticate_api_key(second.raw_api_key).api_key_id == second.record.api_key_id


def test_expired_api_key_is_rejected(tmp_path: Path) -> None:
    graph = make_graph(tmp_path)
    created = graph.create_api_key(
        "tenant-http",
        "expired-test",
        expires_at=datetime.now(UTC) - timedelta(days=1),
    )

    with pytest.raises(AuthenticationError, match="expired"):
        graph.authenticate_api_key(created.raw_api_key)


def test_retention_policy_and_prune_delete_old_records(tmp_path: Path) -> None:
    graph = make_graph(tmp_path)
    graph.ensure_tenant("tenant-http", "Tenant HTTP")
    tenant_graph = graph.for_tenant("tenant-http")
    old_time = datetime(2026, 1, 1, tzinfo=UTC)
    new_time = datetime(2026, 5, 1, tzinfo=UTC)

    old_node = tenant_graph.add_node(
        label="Old decision",
        content="Should be pruned",
        node_type=NodeType.DECISION,
    )
    fresh_node = tenant_graph.add_node(
        label="Fresh decision",
        content="Should remain",
        node_type=NodeType.DECISION,
    )

    with tenant_graph._lock, tenant_graph._connect() as connection:
        connection.execute(
            "UPDATE nodes SET created_at = ?, updated_at = ? WHERE id = ?",
            (old_time.isoformat(), old_time.isoformat(), old_node.node.id),
        )
        connection.execute(
            "UPDATE nodes SET created_at = ?, updated_at = ? WHERE id = ?",
            (new_time.isoformat(), new_time.isoformat(), fresh_node.node.id),
        )
        tenant_graph._store_transcript_record(
            connection,
            agent_id="codex",
            project="MCP",
            session_id="session-old",
            observed_at=old_time,
            turn_index=0,
            role="user",
            transcript_text="Old transcript",
            metadata={},
            message_identity="old:0:user",
        )
        tenant_graph._store_transcript_record(
            connection,
            agent_id="codex",
            project="MCP",
            session_id="session-new",
            observed_at=new_time,
            turn_index=0,
            role="user",
            transcript_text="Fresh transcript",
            metadata={},
            message_identity="new:0:user",
        )

    policy = tenant_graph.update_retention_policy(enabled=True, retention_days=30, prune_interval_hours=12)
    assert policy.enabled is True
    assert policy.retention_days == 30
    assert policy.prune_interval_hours == 12

    run = tenant_graph.prune_retention(now=datetime(2026, 5, 6, tzinfo=UTC))

    assert run.status == "completed"
    assert run.deleted_nodes == 1
    assert run.deleted_transcripts == 1

    with tenant_graph._lock, tenant_graph._connect() as connection:
        rows = connection.execute("SELECT label FROM nodes ORDER BY label ASC").fetchall()
    assert {row["label"] for row in rows} == {"Fresh decision"}

    transcripts = tenant_graph.list_transcript_records()
    assert [record.transcript_text for record in transcripts] == ["Fresh transcript"]

    runs = tenant_graph.list_retention_runs(limit=5)
    assert runs[0].run_id == run.run_id
    prune_events = tenant_graph.list_audit_events(limit=5, event_type="retention.prune.completed")
    assert prune_events[0].metadata["deleted_nodes"] == 1


def test_node_write_and_export_emit_audit_events(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, tenant_id="tenant-http")
    created = graph.add_node(
        label="Audit fact",
        content="Track this write",
        node_type=NodeType.FACT,
        project="MCP",
        session_id="session-1",
    )

    export_result = graph.export_graph_backup()
    events = graph.list_audit_events(limit=10)
    event_types = [event.event_type for event in events]

    assert created.created is True
    assert "graph.node.created" in event_types
    assert "export.created" in event_types
    export_events = [event for event in events if event.resource_id == export_result.output_path]
    assert export_events[0].metadata["format"] == "backup"


def test_app_config_disables_hybrid_rerank_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WAGGLE_HYBRID_RERANK_ENABLED", raising=False)
    monkeypatch.delenv("WAGGLE_HYBRID_RERANK_MODEL", raising=False)

    config = AppConfig.from_env()

    assert config.hybrid_rerank_enabled is False
    assert config.hybrid_rerank_model == "claude-3-5-sonnet-latest"


def test_app_config_invalid_http_port_raises_validation_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WAGGLE_HTTP_PORT", "abc")

    with pytest.raises(
        ValidationFailure,
        match="WAGGLE_HTTP_PORT must be an integer",
    ):
        AppConfig.from_env()


def test_app_config_invalid_dedup_threshold_raises_validation_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WAGGLE_DEDUP_THRESHOLD", "abc")

    with pytest.raises(
        ValidationFailure,
        match="WAGGLE_DEDUP_THRESHOLD must be a float",
    ):
        AppConfig.from_env()


def test_waggle_unknown_lazy_export_raises_attribute_error() -> None:
    def access_missing_export() -> object:
        return waggle.definitely_missing_export

    with pytest.raises(AttributeError):
        access_missing_export()
    assert hasattr(waggle, "definitely_missing_export") is False


def test_rate_limiter_enforces_request_and_concurrency_limits() -> None:
    limiter = RateLimiter(requests_per_minute=1, write_requests_per_minute=1, max_concurrent_requests=1)

    async def exercise() -> None:
        await limiter.check_rate("tenant-a", is_write=False)
        with pytest.raises(RateLimitExceededError):
            await limiter.check_rate("tenant-a", is_write=False)

        async with limiter.concurrency_slot("tenant-a"):
            with pytest.raises(RateLimitExceededError):
                async with limiter.concurrency_slot("tenant-a"):
                    pass

    asyncio.run(exercise())


def test_tenant_scoping_isolated_within_same_sqlite_database(tmp_path: Path) -> None:
    root = make_graph(tmp_path)
    tenant_a = root.for_tenant("tenant-a")
    tenant_b = root.for_tenant("tenant-b")

    tenant_a.add_node(
        label="Tenant A Project",
        content="Tenant A stores isolated memory",
        node_type=NodeType.ENTITY,
    )

    assert tenant_a.get_stats().total_nodes == 1
    assert tenant_b.get_stats().total_nodes == 0
    assert tenant_b.query(query="isolated memory", max_nodes=5, max_depth=1).nodes == []


def test_backup_round_trip_preserves_schema_and_tenant_metadata(tmp_path: Path) -> None:
    source = make_graph(tmp_path / "source", tenant_id="tenant-source")
    source.add_node(
        label="Tenant Source Node",
        content="Backup metadata should include tenant identity.",
        node_type=NodeType.NOTE,
    )

    backup = source.export_graph_backup(output_path=tmp_path / "source" / "backup.json")
    target = make_graph(tmp_path / "target", tenant_id="tenant-target")
    imported = target.import_graph_backup(input_path=backup.output_path)

    assert backup.tenant_id == "tenant-source"
    assert backup.schema_version >= 2
    assert imported.tenant_id == "tenant-target"
    assert imported.schema_version >= 2
    assert target.get_stats().total_nodes == 1


def test_http_app_health_auth_and_metrics(tmp_path: Path) -> None:
    graph = make_graph(tmp_path)
    app_server = WaggleServer(graph=graph, config=make_http_config(tmp_path))
    created = graph.create_api_key("tenant-http", "http-test")
    app = create_http_application(app_server, app_server.config)

    with TestClient(app) as client:
        compatibility_health = client.get("/health")
        assert compatibility_health.status_code == 200
        assert compatibility_health.json() == {"status": "ready"}
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 200

        missing = client.post("/mcp", json={})
        assert missing.status_code == 401
        invalid = client.post("/mcp", json={}, headers={"X-API-Key": "bad-key"})
        assert invalid.status_code == 401

        valid = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": "1", "method": "tools/list", "params": {}},
            headers={"X-API-Key": created.raw_api_key, "accept": "application/json, text/event-stream"},
        )
        assert valid.status_code == 200
        events = [
            json.loads(line[5:]) for line in valid.text.splitlines() if line.startswith("data:") and line[5:].strip()
        ]
        assert any(tool["name"] == "store_node" for event in events for tool in event["result"]["tools"])

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "waggle_http_requests_total" in metrics.text
        assert "waggle_ready" in metrics.text

    audit_events = graph.for_tenant("tenant-http").list_audit_events(limit=10, event_type="api_key.used")
    assert audit_events[0].api_key_id == created.record.api_key_id


def test_http_graph_snapshot_requires_api_key_before_route_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = make_graph(tmp_path)
    config = make_http_config(tmp_path)

    async def run_until_cancelled(*_args: object, **_kwargs: object) -> None:
        await asyncio.Event().wait()

    app_server = SimpleNamespace(
        graph=graph,
        _root_graph=graph,
        config=config,
        metrics=MetricsRegistry(),
        server=SimpleNamespace(run=run_until_cancelled),
        initialization_options=lambda: None,
        validate_startup=lambda: None,
    )
    app = create_http_application(app_server, app_server.config)

    def fail_if_called(**_kwargs: object) -> dict[str, object]:
        raise AssertionError("protected graph route continued without authentication")

    monkeypatch.setattr(graph, "get_graph_snapshot", fail_if_called)

    with TestClient(app) as client:
        response = client.get("/api/graph")

    assert response.status_code == 401
    assert response.json()["error"] == "authentication_failed"


def test_http_app_rate_limit_and_payload_limit(tmp_path: Path) -> None:
    graph = make_graph(tmp_path)
    config = make_http_config(tmp_path, rate_limit_rpm=1, max_payload_bytes=256)
    app_server = WaggleServer(graph=graph, config=config)
    created = graph.create_api_key("tenant-http", "http-test")
    app = create_http_application(app_server, config)

    with TestClient(app) as client:
        too_large = client.post(
            "/mcp",
            content=b"x" * 512,
            headers={"X-API-Key": created.raw_api_key},
        )
        assert too_large.status_code == 413

        first = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": "1", "method": "tools/list", "params": {}},
            headers={"X-API-Key": created.raw_api_key, "accept": "application/json, text/event-stream"},
        )
        second = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": "2", "method": "tools/list", "params": {}},
            headers={"X-API-Key": created.raw_api_key, "accept": "application/json, text/event-stream"},
        )

        assert first.status_code == 200
        assert second.status_code == 429


def test_http_admin_endpoints_require_admin_scope_when_key_present(tmp_path: Path) -> None:
    graph = make_graph(tmp_path)
    app_server = WaggleServer(graph=graph, config=make_http_config(tmp_path))
    scoped_key = graph.create_api_key("tenant-http", "reader", scopes=["graph:read"])
    app = create_http_application(app_server, app_server.config)

    with TestClient(app) as client:
        denied = client.get(
            "/api/admin/audit-events",
            params={"tenant_id": "tenant-http"},
            headers={"X-API-Key": scoped_key.raw_api_key},
        )
        assert denied.status_code == 403


def test_mcp_write_requires_graph_write_scope(tmp_path: Path) -> None:
    graph = make_graph(tmp_path)
    app_server = WaggleServer(graph=graph, config=make_http_config(tmp_path))
    read_only_key = graph.create_api_key("tenant-http", "reader", scopes=["graph:read"])
    app = create_http_application(app_server, app_server.config)

    with TestClient(app) as client:
        denied = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": "1",
                "method": "tools/call",
                "params": {
                    "name": "store_node",
                    "arguments": {
                        "label": "Scoped",
                        "content": "Should fail without write scope",
                        "node_type": "note",
                    },
                },
            },
            headers={"X-API-Key": read_only_key.raw_api_key, "accept": "application/json, text/event-stream"},
        )
        assert denied.status_code == 403


def test_http_graph_delete_edge_requires_graph_write_scope(tmp_path: Path) -> None:
    """Regression test for #46: graph_delete_edge mutates the graph and must require graph:write."""
    graph = make_graph(tmp_path)
    app_server = WaggleServer(graph=graph, config=make_http_config(tmp_path))
    read_only_key = graph.create_api_key("tenant-http", "reader", scopes=["graph:read"])
    app = create_http_application(app_server, app_server.config)

    with TestClient(app) as client:
        denied = client.delete(
            "/api/graph/edges/any-edge-id",
            headers={"X-API-Key": read_only_key.raw_api_key},
        )
        assert denied.status_code == 403


def test_http_graph_editor_routes_and_crud(tmp_path: Path) -> None:
    graph = make_graph(tmp_path)
    graph.tenant_id = "tenant-http"
    insert_transcript_record(
        graph,
        project="studio",
        session_id="sess-a",
        role="user",
        turn_index=0,
        text="Need transcript provenance in the UI.",
    )
    insert_transcript_record(
        graph,
        project="studio",
        session_id="sess-a",
        role="assistant",
        turn_index=1,
        text="Stored transcript provenance as memory.",
    )
    app_server = WaggleServer(graph=graph, config=make_http_config(tmp_path))
    created = graph.create_api_key("tenant-http", "http-test")
    headers = {"X-API-Key": created.raw_api_key}
    app = create_http_application(app_server, app_server.config)

    with TestClient(app) as client:
        editor = client.get("/graph")
        assert editor.status_code == 200
        assert "Waggle Graph Studio" in editor.text
        assert "window.__WAGGLE_GRAPH_CONFIG__" in editor.text
        viewer = client.get("/graph?mode=view")
        assert viewer.status_code == 200
        assert '"mode": "view"' in viewer.text
        asset = client.get("/graph-assets/app.js")
        assert asset.status_code == 200
        assert "javascript" in asset.headers["content-type"]

        created_node = client.post(
            "/api/graph/nodes",
            json={
                "label": "HTTP Node",
                "content": "Created through the graph editor API.",
                "node_type": "note",
                "project": "studio",
            },
            headers=headers,
        )
        assert created_node.status_code == 200
        node_id = created_node.json()["id"]

        snapshot = client.get("/api/graph", params={"project": "studio"}, headers=headers)
        assert snapshot.status_code == 200
        assert len(snapshot.json()["nodes"]) == 1

        abhi_preview = client.get("/api/graph/abhi", params={"project": "studio"}, headers=headers)
        assert abhi_preview.status_code == 200
        assert "schema" in abhi_preview.json()
        assert abhi_preview.json()["validation"]["valid"] is True

        saved_ui = client.patch(
            "/api/graph/ui",
            json={
                "project": "studio",
                "positions": {node_id: {"x": 140, "y": 280}},
                "zoom": 1.1,
                "viewport": {"center_x": 140, "center_y": 280},
                "selected_nodes": [node_id],
            },
            headers=headers,
        )
        assert saved_ui.status_code == 200
        assert saved_ui.json()["positions"][node_id] == {"x": 140, "y": 280}

        restored = client.post(
            "/api/graph/restore",
            json={
                "project": "studio",
                "nodes": [
                    {
                        "id": node_id,
                        "label": "HTTP Node Restored",
                        "content": "Restored through snapshot replay.",
                        "node_type": "note",
                        "tags": ["restored"],
                        "project": "studio",
                    }
                ],
                "edges": [],
                "ui": {"positions": {node_id: {"x": 220, "y": 120}}, "selected_nodes": [node_id]},
            },
            headers=headers,
        )
        assert restored.status_code == 200
        assert restored.json()["nodes"][0]["label"] == "HTTP Node Restored"

        updated_node = client.patch(
            f"/api/graph/nodes/{node_id}",
            json={"label": "HTTP Node Updated", "content": "Edited in browser."}, headers=headers)
        assert updated_node.status_code == 200
        assert updated_node.json()["label"] == "HTTP Node Updated"

        second_node = client.post(
            "/api/graph/nodes",
            json={
                "label": "HTTP Node 2",
                "content": "Second node",
                "node_type": "note",
                "project": "studio",
            },
            headers=headers,
        )
        second_id = second_node.json()["id"]

        created_edge = client.post(
            "/api/graph/edges",
            json={
                "source_id": node_id,
                "target_id": second_id,
                "relationship": "relates_to",
                "weight": 1.0,
            },
            headers=headers,
        )
        assert created_edge.status_code == 200
        edge_id = created_edge.json()["id"]

        updated_edge = client.patch(
            f"/api/graph/edges/{edge_id}",
            json={
                "source_id": node_id,
                "target_id": second_id,
                "relationship": "depends_on",
                "weight": 0.5,
            },
            headers=headers,
        )
        assert updated_edge.status_code == 200
        assert updated_edge.json()["relationship"] == "depends_on"

        query_result = client.post(
            "/api/graph/query",
            json={"project": "studio", "query": "FIND nodes WHERE type='note' AND content CONTAINS 'browser'"}, headers=headers
        )
        assert query_result.status_code == 200
        assert len(query_result.json()["nodes"]) == 1

        transcripts = client.get("/api/graph/transcripts", params={"project": "studio"}, headers=headers)
        assert transcripts.status_code == 200
        assert transcripts.json()["records"]

        transcript_search = client.get("/api/graph/transcripts", params={"project": "studio", "query": "provenance"}, headers=headers)
        assert transcript_search.status_code == 200
        assert transcript_search.json()["hits"]

        retrieval_debug = client.post(
            "/api/graph/retrieval-debug",
            json={"project": "studio", "query": "browser provenance", "max_nodes": 4, "max_depth": 1}, headers=headers
        )
        assert retrieval_debug.status_code == 200
        assert "fusion_hits" in retrieval_debug.json()

        diff_result = client.get("/api/graph/diff", params={"since": "24h"}, headers=headers)
        assert diff_result.status_code == 200
        assert len(diff_result.json()["added_nodes"]) >= 2

        exported_abhi = client.get("/api/graph/export", params={"format": "abhi", "project": "studio"}, headers=headers)
        assert exported_abhi.status_code == 200
        assert exported_abhi.content.startswith(b"WGL\x01")
        assert exported_abhi.headers["content-disposition"] == 'attachment; filename="waggle-memory.abhi"'
        exported_abhi_b64 = base64.b64encode(exported_abhi.content).decode("ascii")

        import_preview = client.post(
            "/api/graph/abhi/preview-import",
            json={"format": "abhi", "content_base64": exported_abhi_b64}, headers=headers
        )
        assert import_preview.status_code == 200
        assert import_preview.json()["validation"]["valid"] is True
        assert import_preview.json()["snapshot"]["nodes"]

        abhi_diff = client.post(
            "/api/graph/abhi/diff",
            json={"content_a_base64": exported_abhi_b64, "content_b_base64": exported_abhi_b64}, headers=headers
        )
        assert abhi_diff.status_code == 200
        assert "diff" in abhi_diff.json()

        deleted_edge = client.delete(f"/api/graph/edges/{edge_id}", headers=headers)
        assert deleted_edge.status_code == 200

        deleted_node = client.delete(f"/api/graph/nodes/{second_id}", headers=headers)
        assert deleted_node.status_code == 200

    audit_events = graph.list_audit_events(limit=50)
    event_types = {event.event_type for event in audit_events}
    assert "graph.snapshot.read" in event_types
    assert "record.read" in event_types
    assert "graph.query.executed" in event_types
    assert "graph.diff.read" in event_types
    assert "export.downloaded" in event_types


def test_http_admin_retention_and_audit_endpoints(tmp_path: Path) -> None:
    graph = make_graph(tmp_path)
    app_server = WaggleServer(graph=graph, config=make_http_config(tmp_path, backend="sqlite", transport="http"))
    created = graph.create_api_key("workspace-a", "http-admin-test")
    headers = {"X-API-Key": created.raw_api_key}
    app = create_http_application(app_server, app_server.config)

    with TestClient(app) as client:
        update = client.put(
            "/api/admin/retention",
            json={
                "tenant_id": "workspace-a",
                "enabled": True,
                "retention_days": 90,
                "prune_interval_hours": 24,
            },
            headers=headers,
        )
        assert update.status_code == 200
        assert update.json()["enabled"] is True

        status = client.get("/api/admin/retention", params={"tenant_id": "workspace-a"}, headers=headers)
        assert status.status_code == 200
        assert status.json()["retention_days"] == 90

        prune = client.post("/api/admin/retention/prune", json={"tenant_id": "workspace-a", "batch_size": 1000}, headers=headers)
        assert prune.status_code == 200
        assert prune.json()["status"] in {"completed", "skipped"}

        runs = client.get("/api/admin/retention/runs", params={"tenant_id": "workspace-a", "limit": 10}, headers=headers)
        assert runs.status_code == 200
        assert runs.json()

        audit = client.get(
            "/api/admin/audit-events", params={"tenant_id": "workspace-a", "type": "retention.policy.updated"}, headers=headers)
        assert audit.status_code == 200
        assert audit.json()[0]["event_type"] == "retention.policy.updated"


def test_graph_create_edge_rejects_invalid_weight(tmp_path: Path) -> None:
    graph = make_graph(tmp_path)
    app_server = WaggleServer(graph=graph, config=make_http_config(tmp_path))
    created = graph.create_api_key("tenant-http", "http-test")
    app = create_http_application(app_server, app_server.config)

    source = graph.for_tenant("tenant-http").add_node(
        label="Source",
        content="source node",
        node_type="fact",
    )
    target = graph.for_tenant("tenant-http").add_node(
        label="Target",
        content="target node",
        node_type="fact",
    )

    with TestClient(app) as client:
        headers = {"X-API-Key": created.raw_api_key}

        resp = client.post(
            "/api/graph/edges",
            json={
                "source_id": source.node.id,
                "target_id": target.node.id,
                "relationship": "relates_to",
                "weight": 1.5,
            },
            headers=headers,
        )
        assert resp.status_code == 400
        assert "numeric" in resp.json()["message"].lower()

        resp = client.post(
            "/api/graph/edges",
            json={
                "source_id": source.node.id,
                "target_id": target.node.id,
                "relationship": "relates_to",
                "weight": -0.5,
            },
            headers=headers,
        )
        assert resp.status_code == 400
        assert "numeric" in resp.json()["message"].lower()

        resp = client.post(
            "/api/graph/edges",
            json={
                "source_id": source.node.id,
                "target_id": target.node.id,
                "relationship": "relates_to",
                "weight": "bad",
            },
            headers=headers,
        )
        assert resp.status_code == 400
        assert "numeric" in resp.json()["message"].lower()

        resp = client.post(
            "/api/graph/edges",
            json={
                "source_id": source.node.id,
                "target_id": target.node.id,
                "relationship": "relates_to",
                "weight": 0.5,
            },
            headers=headers,
        )
        assert resp.status_code == 200


def test_graph_update_edge_rejects_invalid_weight(tmp_path: Path) -> None:
    graph = make_graph(tmp_path)
    app_server = WaggleServer(graph=graph, config=make_http_config(tmp_path))
    created = graph.create_api_key("tenant-http", "http-test")
    app = create_http_application(app_server, app_server.config)

    source = graph.for_tenant("tenant-http").add_node(
        label="Source",
        content="source node",
        node_type="fact",
    )
    target = graph.for_tenant("tenant-http").add_node(
        label="Target",
        content="target node",
        node_type="fact",
    )

    edge = graph.for_tenant("tenant-http").add_edge(
        source_id=source.node.id,
        target_id=target.node.id,
        relationship="relates_to",
        weight=0.5,
    )

    with TestClient(app) as client:
        headers = {"X-API-Key": created.raw_api_key}

        resp = client.patch(
            f"/api/graph/edges/{edge.id}",
            json={"weight": 1.5},
            headers=headers,
        )
        assert resp.status_code == 400
        assert "numeric" in resp.json()["message"].lower()

        resp = client.patch(
            f"/api/graph/edges/{edge.id}",
            json={"weight": -0.1},
            headers=headers,
        )
        assert resp.status_code == 400
        assert "numeric" in resp.json()["message"].lower()

        resp = client.patch(
            f"/api/graph/edges/{edge.id}",
            json={"weight": "bad"},
            headers=headers,
        )
        assert resp.status_code == 400
        assert "numeric" in resp.json()["message"].lower()

        resp = client.patch(
            f"/api/graph/edges/{edge.id}",
            json={"weight": 0.8},
            headers=headers,
        )
        assert resp.status_code == 200


def test_new_validation_and_audit_safety(tmp_path: Path) -> None:
    config = make_http_config(tmp_path)
    config.db_path = str(tmp_path / "memory_safety.db")
    graph = MemoryGraph(config.db_path, FakeEmbeddingModel())
    server = WaggleServer(graph)
    app = create_http_application(server, config)

    # 1. API key setup
    created = graph.create_api_key(
        "local-default",
        name="test-safety-key",
        scopes=["admin:write", "admin:read", "graph:write", "graph:read"],
    )
    headers = {"X-API-Key": created.raw_api_key}

    with TestClient(app) as client:
        # Check Issue 1: Persisting raw search text in audit metadata
        # We query transcripts and retrieve debug to verify that the query is not in the audit logs
        # First, query transcripts with query text
        resp = client.get(
            "/api/graph/transcripts",
            params={"project": "studio", "query": "sensitive raw query"},
            headers=headers,
        )
        assert resp.status_code == 200

        # Run retrieve debug
        resp = client.post(
            "/api/graph/retrieval-debug",
            json={
                "project": "studio",
                "agent_id": "test-agent",
                "session_id": "test-session",
                "query": "sensitive retrieval query",
            },
            headers=headers,
        )
        assert resp.status_code == 200

        # Execute abhi query
        resp = client.post(
            "/api/graph/query",
            json={
                "project": "studio",
                "agent_id": "test-agent",
                "session_id": "test-session",
                "query": "sensitive abhi query",
                "query_id": "q-1",
            },
            headers=headers,
        )
        assert resp.status_code == 200

        # Query audit events to ensure "sensitive" query text does NOT appear in audit logs
        events_resp = client.get(
            "/api/admin/audit-events",
            params={"tenant_id": "local-default", "limit": 100},
            headers=headers,
        )
        assert events_resp.status_code == 200
        events = events_resp.json()
        for event in events:
            meta_str = str(event.get("metadata", ""))
            assert "sensitive" not in meta_str
            # Verify we have "query_length" in metadata instead of "query"
            if event.get("event_type") in {"record.read", "graph.query.executed"}:
                meta = event.get("metadata", {})
                if ("mode" in meta and meta["mode"] == "hybrid") or event.get("resource_type") in {
                    "retrieval_debug",
                    "abhi_query",
                }:
                    assert "query_length" in meta
                    assert "query" not in meta

        # Check Issue 2: graph_restore pre-validation
        # Send an invalid node_type and check that the graph has not been mutated
        # First, add a node to the graph
        n = graph.for_tenant("local-default").add_node(
            label="Valid Node",
            content="Initial content",
            node_type="fact",
            project="studio",
        )
        node_id = n.node.id

        # Post invalid restore
        resp = client.post(
            "/api/graph/restore",
            json={
                "project": "studio",
                "nodes": [
                    {
                        "id": "new-node",
                        "label": "Invalid node type",
                        "content": "some content",
                        "node_type": "invalid_type_here",
                        "project": "studio",
                    }
                ],
                "edges": [],
            },
            headers=headers,
        )
        assert resp.status_code == 400
        # Check that the original node still exists (not deleted by partial restore)
        snapshot_resp = client.get("/api/graph", params={"project": "studio"}, headers=headers)
        assert len(snapshot_resp.json()["nodes"]) == 1
        assert snapshot_resp.json()["nodes"][0]["id"] == node_id

        # Post invalid weight restore
        resp = client.post(
            "/api/graph/restore",
            json={
                "project": "studio",
                "nodes": [
                    {
                        "id": node_id,
                        "label": "Valid Node",
                        "content": "Initial content",
                        "node_type": "fact",
                        "project": "studio",
                    }
                ],
                "edges": [
                    {
                        "id": "edge-1",
                        "source_id": node_id,
                        "target_id": node_id,
                        "relationship": "self",
                        "weight": "not a float",
                    }
                ],
            },
            headers=headers,
        )
        assert resp.status_code == 400
        # Original node still exists
        snapshot_resp = client.get("/api/graph", params={"project": "studio"}, headers=headers)
        assert len(snapshot_resp.json()["nodes"]) == 1

        # Check Issue 3: graph_import and graph_import_preview check scope first
        # Call with a read-only key, should return 403 Forbidden on import (which requires graph:write)
        read_only_key = graph.create_api_key(
            "local-default",
            name="read-only-key",
            scopes=["graph:read"],
        )
        resp = client.post(
            "/api/graph/import",
            json={"format": "json", "content": "invalid json body {["},
            headers={"X-API-Key": read_only_key.raw_api_key},
        )
        assert resp.status_code == 403

        # Call preview import (which requires graph:read) with an invalid key, should return 401/403
        resp = client.post(
            "/api/graph/abhi/preview-import",
            json={"format": "json", "content": "invalid json body {["},
            headers={"X-API-Key": "invalid-api-key"},
        )
        assert resp.status_code in {401, 403}

        # Check Issue 4: ValueError in admin retention endpoints
        # Verify limit and batch_size invalid inputs return 400 ValidationFailure
        resp = client.post(
            "/api/admin/retention/prune",
            json={"batch_size": "not-an-int"},
            headers=headers,
        )
        assert resp.status_code == 400
        assert "batch_size must be an integer" in resp.json()["message"]

        resp = client.get(
            "/api/admin/retention/runs",
            params={"limit": "invalid-limit"},
            headers=headers,
        )
        assert resp.status_code == 400
        assert "limit query parameter must be an integer" in resp.json()["message"]

        resp = client.get(
            "/api/admin/audit-events",
            params={"limit": "invalid-limit"},
            headers=headers,
        )
        assert resp.status_code == 400
        assert "limit query parameter must be an integer" in resp.json()["message"]


def test_new_safety_features_regression(tmp_path: Path) -> None:
    config = make_http_config(tmp_path)
    config.max_payload_bytes = 2000
    config.db_path = str(tmp_path / "safety_regression.db")
    graph = MemoryGraph(config.db_path, FakeEmbeddingModel())
    server = WaggleServer(graph)
    app = create_http_application(server, config)

    created = graph.create_api_key(
        "local-default",
        name="test-safety-key",
        scopes=["admin:write", "admin:read", "graph:write", "graph:read"],
    )
    headers = {"X-API-Key": created.raw_api_key}

    with TestClient(app) as client:
        # 1. Test malformed Base64 payload in graph/import
        resp = client.post(
            "/api/graph/import",
            json={"format": "abhi", "content_base64": "!!!invalid_base64!!!"},
            headers=headers,
        )
        assert resp.status_code == 400
        assert "must be valid base64" in resp.json()["message"]

        # 2. Test graph_restore validation failure: invalid relationship
        resp = client.post(
            "/api/graph/restore",
            json={
                "project": "studio",
                "nodes": [
                    {
                        "id": "node-1",
                        "label": "Node 1",
                        "content": "Content 1",
                        "node_type": "fact",
                        "project": "studio",
                    }
                ],
                "edges": [
                    {
                        "id": "edge-1",
                        "source_id": "node-1",
                        "target_id": "node-1",
                        "relationship": "INVALID_RELATIONSHIP_TYPE",
                    }
                ],
            },
            headers=headers,
        )
        assert resp.status_code == 400
        assert "relationship must be one of" in resp.json()["message"]

        # 3. Test graph_restore validation failure: non-existent node
        resp = client.post(
            "/api/graph/restore",
            json={
                "project": "studio",
                "nodes": [
                    {
                        "id": "node-1",
                        "label": "Node 1",
                        "content": "Content 1",
                        "node_type": "fact",
                        "project": "studio",
                    }
                ],
                "edges": [
                    {
                        "id": "edge-1",
                        "source_id": "node-1",
                        "target_id": "node-2",
                        "relationship": "depends_on",
                    }
                ],
            },
            headers=headers,
        )
        assert resp.status_code == 400
        assert "does not exist in desired nodes" in resp.json()["message"]

        # 4. Test body size limit for chunked/streamed body exceeding max_payload_bytes
        def gen():
            yield b'{"format": "json", "content": "'
            yield b"x" * 2100
            yield b'"}'

        resp = client.post(
            "/api/graph/import",
            content=gen(),
            headers={**headers, "Content-Type": "application/json"},
        )
        assert resp.status_code == 413

        # 5. Test graph_save_ui validation failure: invalid positions
        resp = client.patch(
            "/api/graph/ui",
            json={
                "project": "studio",
                "positions": "invalid-positions-type-not-dict",
            },
            headers=headers,
        )
        assert resp.status_code == 400
        assert "positions must be a dictionary" in resp.json()["message"]

        resp = client.patch(
            "/api/graph/ui",
            json={
                "project": "studio",
                "positions": {"node-1": {"x": "not-a-float", "y": 10.0}},
            },
            headers=headers,
        )
        assert resp.status_code == 400
        assert "must be float numbers" in resp.json()["message"]

        # 6. Test graph_restore validation failure: invalid viewport in ui
        resp = client.post(
            "/api/graph/restore",
            json={"project": "studio", "nodes": [], "edges": [], "ui": {"viewport": {"x": "invalid-float", "y": 10.0}}},
            headers=headers,
        )
        assert resp.status_code == 400
        assert "viewport x must be a float number" in resp.json()["message"]
