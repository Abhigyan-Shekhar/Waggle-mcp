from __future__ import annotations

import inspect
import json
from types import MethodType
from unittest.mock import MagicMock

import numpy as np
import pytest

from waggle.auth import hash_api_key, new_legacy_salt, wrap_legacy_api_key_hash
from waggle.models import (
    ApiKeyRecord,
    SubgraphResult,
)
from waggle.neo4j_graph import Neo4jMemoryGraph
from waggle.orchestrator import AsyncMemoryOrchestrator, ConversationTurn, MemoryPolicy, MemoryScope


class FakeEmbeddingModel:
    model_name = "fake-model"
    model_id = "fake-model:deterministic-v1"

    def embed(self, text: str) -> np.ndarray:
        del text
        return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def to_bytes(self, embedding: np.ndarray) -> bytes:
        return embedding.astype(np.float32).tobytes()

    def from_bytes(self, data: bytes) -> np.ndarray:
        return np.frombuffer(data, dtype=np.float32)

    def cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        del a, b
        return 1.0


def make_stub_graph() -> Neo4jMemoryGraph:
    graph = object.__new__(Neo4jMemoryGraph)
    graph.tenant_id = "local-default"
    graph.embedding_model = FakeEmbeddingModel()
    return graph


def make_mock_graph() -> Neo4jMemoryGraph:
    graph = object.__new__(Neo4jMemoryGraph)
    graph.tenant_id = "local-default"
    graph.embedding_model = FakeEmbeddingModel()
    graph._lock = MagicMock()
    graph._lock.__enter__ = MagicMock(return_value=None)
    graph._lock.__exit__ = MagicMock(return_value=None)
    mock_session = MagicMock()
    mock_session.__enter__ = MagicMock(return_value=mock_session)
    mock_session.__exit__ = MagicMock(return_value=None)
    graph._session = MagicMock(return_value=mock_session)
    return graph


def test_neo4j_login_finds_a_key_promoted_after_the_public_lookup() -> None:
    graph = make_mock_graph()
    raw_key = "sk_test_12345678.legacy-test-token"
    prefix = "sk_test_12345678"
    stored = ApiKeyRecord(
        api_key_id="old-key",
        tenant_id="legacy",
        key_hash=wrap_legacy_api_key_hash("V-JSB9ifRS2GB2f0ifIyyMiQUUn7XCuZUVjVNa2pJms=", new_legacy_salt()),
        scopes=["graph:read"],
    ).model_dump(mode="json")
    promoted_hash = hash_api_key(raw_key)

    def run(query, **params):
        result = MagicMock()
        if "api_key_id" in params:
            assert params["api_key_id"] == stored["api_key_id"]
        elif "prefix" in params:
            if stored["prefix"] == params["prefix"]:
                return [{"a": stored}]
            # Commit the other session's first login immediately after this miss.
            stored.update(prefix=prefix, key_hash=promoted_hash)
            return []
        elif "hash" in params:
            assert stored["key_hash"] != params["hash"]
            result.single.return_value = None
        else:
            assert "AS key_hash" in query
            result.single.return_value = {"key_hash": stored["key_hash"]} if not stored["prefix"] else None
        return result

    graph._session().run.side_effect = run
    authenticated = graph.authenticate_api_key(raw_key)
    assert authenticated.api_key_id == "old-key"
    assert authenticated.key_hash == promoted_hash
    assert authenticated.scopes == ["graph:read"]


def test_neo4j_audit_metadata_round_trips_as_a_property_value() -> None:
    graph = make_mock_graph()
    metadata = {"tool_name": "store_node", "request": {"method": "POST"}}
    session = graph._session()
    event = graph.emit_audit_event(event_type="api_key.used", metadata=metadata, session=session)
    properties = session.run.call_args.kwargs
    assert json.loads(properties["metadata"]) == metadata
    session.run.return_value = [{"a": properties}]
    assert graph.list_audit_events() == [event]


# ---------------------------------------------------------------------------
# Stub coverage — methods that return hardcoded values without a DB
# ---------------------------------------------------------------------------


def test_neo4j_context_window_stubs_do_not_raise() -> None:
    graph = make_stub_graph()

    repo_id, window_id = graph.resolve_window_context("project", "session")
    window = graph.get_context_window(window_id)
    closed = graph.close_context_window(window_id)

    assert repo_id == "default"
    assert window.id == "session"
    assert graph.list_context_windows() == []
    assert graph.get_context_window_edges(window_id) == []
    assert graph.get_window_nodes(window_id) == []
    assert graph.compute_window_embedding(window_id) is None
    assert graph.derive_context_window_edges(window_id, repo_id) == []
    assert graph.get_nodes_without_window() == []
    assert graph.assign_nodes_to_window(["node"], window_id) == 0
    assert graph.list_repos() == []
    assert graph.update_window_node_count(window_id) == 0
    assert closed.status == "closed"


def test_neo4j_tiered_query_falls_back_to_flat_query() -> None:
    graph = make_stub_graph()

    def fake_query(self: Neo4jMemoryGraph, **kwargs: object) -> SubgraphResult:
        return SubgraphResult(query=str(kwargs["query"]), retrieval_mode="graph")

    graph.query = MethodType(fake_query, graph)

    result = graph.tiered_query(query="database", project="project")

    assert result.query == "database"
    assert result.retrieval_mode == "flat_fallback"


# ---------------------------------------------------------------------------
# Signature contract — verify parameter names match SQLite expectations
# ---------------------------------------------------------------------------


def test_neo4j_add_node_signature_has_required_params() -> None:
    sig = inspect.signature(Neo4jMemoryGraph.add_node)
    assert "label" in sig.parameters
    assert "content" in sig.parameters
    assert "node_type" in sig.parameters
    assert sig.parameters["label"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["content"].kind == inspect.Parameter.KEYWORD_ONLY


def test_neo4j_add_node_optional_params() -> None:
    sig = inspect.signature(Neo4jMemoryGraph.add_node)
    assert "agent_id" in sig.parameters
    assert "project" in sig.parameters
    assert "session_id" in sig.parameters
    assert "tags" in sig.parameters
    assert "node_id" in sig.parameters


def test_neo4j_add_edge_signature_has_required_params() -> None:
    sig = inspect.signature(Neo4jMemoryGraph.add_edge)
    assert "source_id" in sig.parameters
    assert "target_id" in sig.parameters
    assert "relationship" in sig.parameters


def test_neo4j_query_signature_has_required_params() -> None:
    sig = inspect.signature(Neo4jMemoryGraph.query)
    assert "query" in sig.parameters
    assert "retrieval_mode" in sig.parameters
    assert "max_nodes" in sig.parameters
    assert "max_depth" in sig.parameters


# ---------------------------------------------------------------------------
# Input validation — verify argument checking exists
# ---------------------------------------------------------------------------


def test_neo4j_add_node_validates_required_params() -> None:
    graph = make_mock_graph()
    import pytest

    with pytest.raises(TypeError):
        graph.add_node()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        graph.add_node(label="x")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        graph.add_node(label="x", content="y")  # type: ignore[call-arg]


def test_neo4j_query_validates_inputs() -> None:
    graph = make_stub_graph()
    import pytest

    with pytest.raises(ValueError, match="empty"):
        graph.query(query="")
    with pytest.raises(ValueError, match="max_nodes"):
        graph.query(query="test", max_nodes=0)
    with pytest.raises(ValueError, match="max_depth"):
        graph.query(query="test", max_depth=-1)


# ---------------------------------------------------------------------------
# Query contract — verify stub-based query can be overridden
# ---------------------------------------------------------------------------


def test_neo4j_query_accepts_standard_params() -> None:
    graph = make_stub_graph()

    def fake_graph_only(**kwargs: object) -> SubgraphResult:
        return SubgraphResult(query=str(kwargs["query"]), retrieval_mode="graph")

    graph._query_graph_only = fake_graph_only  # type: ignore[method-assign]
    graph._query_replay_hits = MagicMock(return_value=[])  # type: ignore[method-assign]
    graph._build_fusion_hits = MagicMock(return_value=[])  # type: ignore[method-assign]

    graph_mode = graph.query(query="test query", max_nodes=10, max_depth=2, retrieval_mode="graph")
    assert isinstance(graph_mode, SubgraphResult)
    assert graph_mode.query == "test query"
    assert graph_mode.retrieval_mode == "graph"

    verbatim_mode = graph.query(
        query="test query", retrieval_mode="verbatim", agent_id="agent", project="project", session_id="session"
    )
    assert isinstance(verbatim_mode, SubgraphResult)
    assert verbatim_mode.retrieval_mode == "verbatim"


# ---------------------------------------------------------------------------
# for_tenant factory — verify it returns a properly-configured instance
# ---------------------------------------------------------------------------


def test_neo4j_for_tenant_returns_new_instance() -> None:
    graph = make_mock_graph()
    graph._driver = MagicMock()
    # The child instance reuses this driver and runs ensure_tenant() during
    # construction, which parses created_at; return a real ISO timestamp so the
    # mocked session yields a parseable value instead of a MagicMock.
    _session = graph._driver.session.return_value.__enter__.return_value
    _session.run.return_value.single.return_value = {
        "tenant_id": "tenant-child",
        "name": "",
        "status": "active",
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    graph.database = None
    graph.dedup_similarity_threshold = 0.97
    graph.dedup_same_label_threshold = 0.9
    graph.api_key_environment = "test"
    graph._uri = "bolt://localhost:7687"
    graph._username = "neo4j"
    graph._password = "password"
    graph._owns_driver = True
    graph.export_dir = "exports"

    import pytest

    try:
        child = graph.for_tenant("tenant-child")
        assert isinstance(child, Neo4jMemoryGraph)
        assert child.tenant_id == "tenant-child"
    except (ImportError, RuntimeError) as e:
        if "neo4j" in str(e):
            pytest.skip("neo4j driver not available")


def test_prime_filters_each_candidate_lane_before_limiting_and_keeps_expired_scope_empty() -> None:
    graph = make_mock_graph()
    session = graph._session()
    props = {
        "project": "alpha",
        "tags": ["alpha"],
        "label": "Alpha",
        "content": "Project Alpha",
        "node_type": "fact",
        "created_at": "2020-01-01T00:00:00Z",
        "updated_at": "2020-01-01T00:00:00Z",
    }
    rows = [{"n": {**props, "id": str(i), "valid_to": "2021-01-01T00:00:00Z"}} for i in range(10)]
    rows.append({"n": {**props, "id": "future", "valid_from": "2100-01-01T00:00:00Z"}})
    rows.append({"n": {**props, "id": "eligible"}})

    def run(cypher: str, **params):
        if "RETURN count(n) AS count" in cypher:
            count = MagicMock()
            count.single.return_value = {"count": len(rows)}
            return count
        if "WHERE n.id IN $node_ids" in cypher:
            return [row for row in rows if row["n"]["id"] in params["node_ids"]]
        if "RETURN r.id" in cypher:
            return []
        assert "MemoryTranscript" not in cypher
        return rows

    session.run.side_effect = run
    assert [node.id for node in graph.prime_context(project="alpha", max_nodes=1).nodes] == ["eligible"]
    rows.pop()
    prime = graph.prime_context(project="alpha")
    assert not prime.nodes and not prime.replay_hits


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["extraction", "node storage"])
async def test_post_commit_enrichment_failure_does_not_repeat_verbatim_turn(monkeypatch, failure):
    graph = make_mock_graph()
    verbatim_tx = MagicMock()
    enrichment_tx = MagicMock()
    for tx in (verbatim_tx, enrichment_tx):
        tx.__enter__.return_value = tx
    graph._session().begin_transaction.side_effect = [verbatim_tx, enrichment_tx]
    verbatim_tx.run.return_value.single.return_value = {"max_turn_index": 0}

    def extract(**kwargs):
        # The committed transcript must be independently available before the extractor runs.
        verbatim_tx.__exit__.assert_called_once_with(None, None, None)
        if failure == "extraction":
            raise ValueError("extractor unavailable")
        return [{"label": "Decision", "content": "Use SQLite", "node_type": "decision"}]

    monkeypatch.setattr("waggle.neo4j_graph.extract_conversation_candidates", extract)
    write = MagicMock(side_effect=ValueError("node storage unavailable"))
    monkeypatch.setattr(graph, "add_node", write)
    results = []
    observe = graph.observe_conversation

    def record_observation(**kwargs):
        result = observe(**kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(graph, "observe_conversation", record_observation)
    worker = AsyncMemoryOrchestrator(graph, policy=MemoryPolicy(min_turn_interval_seconds=0))
    scope = MemoryScope(project="app", agent_id="assistant", session_id="history")
    turn = ConversationTurn("Remember our storage decision.", "Use SQLite.", turn_id="delivery")
    try:
        assert (await worker.on_assistant_turn(scope=scope, turn=turn)).should_ingest
        await worker.flush()
        assert (await worker.on_assistant_turn(scope=scope, turn=turn)).reason == "duplicate turn"
    finally:
        await worker.stop()

    [result] = results
    assert result.verbatim_stored and result.turn_id and result.extraction_errors
    assert not result.stored_nodes and result.nodes_extracted == 0
    writes = [call.kwargs for call in verbatim_tx.run.call_args_list if "CREATE (t:MemoryTranscript" in call.args[0]]
    assert [(row["role"], row["turn_index"], row["turn_pair_id"]) for row in writes] == [
        ("user", 1, result.turn_id),
        ("assistant", 2, result.turn_id),
    ]
    if failure == "node storage":
        assert write.call_args.kwargs["_transaction"] is enrichment_tx
        assert enrichment_tx.__exit__.call_args.args[0] is ValueError


def test_failed_transcript_write_aborts_pair_before_enrichment(monkeypatch):
    graph = make_mock_graph()
    tx = graph._session().begin_transaction.return_value
    tx.__enter__.return_value = tx
    index = MagicMock()
    index.single.return_value = {"max_turn_index": -1}
    tx.run.side_effect = [index, MagicMock(), OSError("transcript write failed")]
    extract = MagicMock()
    monkeypatch.setattr("waggle.neo4j_graph.extract_conversation_candidates", extract)
    with pytest.raises(OSError, match="transcript write failed"):
        graph.observe_conversation(user_message="Remember the decision", assistant_response="Recorded")
    assert tx.__exit__.call_args.args[0] is OSError
    extract.assert_not_called()
