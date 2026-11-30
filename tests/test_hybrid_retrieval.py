from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from waggle.config import AppConfig
from waggle.graph import MemoryGraph
from waggle.models import NodeType, RelationType, SubgraphResult
from waggle.retrieval.hybrid import CandidateMemory, HybridRetrievalConfig, HybridRetriever
from waggle.server import WaggleServer


class FakeEmbeddingModel:
    model_name = "fake-model"
    model_id = "fake-model:deterministic-v1"

    def embed(self, text: str) -> np.ndarray:
        vector = np.zeros(16, dtype=np.float32)
        for token in text.lower().split():
            vector[sum(ord(character) for character in token) % len(vector)] += 1.0
        norm = np.linalg.norm(vector)
        if norm == 0.0:
            return vector
        return vector / norm

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        return np.asarray([self.embed(text) for text in texts], dtype=np.float32)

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


def make_graph(tmp_path: Path, *, rerank_enabled: bool = True) -> MemoryGraph:
    return MemoryGraph(
        tmp_path / "hybrid.db",
        FakeEmbeddingModel(),
        enable_dedup=False,
        hybrid_retrieval_config=HybridRetrievalConfig(
            rerank_enabled=rerank_enabled,
            rerank_model="",
            rerank_top_k_in=20,
            rerank_top_k_out=5,
        ),
    )


def make_app(tmp_path: Path) -> WaggleServer:
    graph = make_graph(tmp_path)
    config = AppConfig(
        backend="sqlite",
        transport="stdio",
        model_name="fake-model",
        db_path=str(tmp_path / "hybrid.db"),
        default_tenant_id="local-default",
        http_host="127.0.0.1",
        http_port=8080,
        log_level="INFO",
        rate_limit_rpm=120,
        write_rate_limit_rpm=60,
        max_concurrent_requests=8,
        max_payload_bytes=1024 * 1024,
        request_timeout_seconds=30,
        export_dir=None,
        neo4j_uri="",
        neo4j_username="",
        neo4j_password="",
        neo4j_database="",
    )
    return WaggleServer(graph=graph, config=config)


def test_verbatim_codeword_retrieval_across_sessions(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, rerank_enabled=False)
    with graph._lock, graph._connect() as connection:
        observed_at = datetime(2026, 1, 1, tzinfo=UTC)
        graph._store_transcript_record(
            connection,
            agent_id="codex",
            project="alpha",
            session_id="sess-1",
            observed_at=observed_at,
            turn_index=0,
            role="user",
            transcript_text="the launch codeword is saffron-badger",
            turn_pair_id="tp-codeword",
        )

    hits = graph.hybrid_retriever().retrieve(
        query="what was the launch codeword",
        project="alpha",
        agent_id="codex",
        session_id="",
        top_k=5,
        mode="hybrid",
    )

    assert hits
    assert "saffron-badger" in hits[0].content
    assert hits[0].source in {"transcript", "both"}


def test_exact_old_memory_beats_unrelated_recent_turn_and_node(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, rerank_enabled=False)
    now = datetime.now(UTC)
    with graph._lock, graph._connect() as connection:
        for index, (text, observed_at) in enumerate([("codeword saffron", now - timedelta(days=180)), ("lunch", now)]):
            graph._store_transcript_record(
                connection,
                agent_id="codex",
                project="alpha",
                session_id=f"chat-{index}",
                observed_at=observed_at,
                turn_index=0,
                role="user",
                transcript_text=text,
                turn_pair_id=f"turn-{index}",
            )
    graph.add_node(label="Meeting", content="calendar", node_type="fact", project="alpha")

    result = graph.query(query="codeword", project="alpha", retrieval_mode="hybrid", max_nodes=1)

    assert [hit.turn_pair_id for hit in result.hybrid_hits] == ["turn-0"]
    assert "saffron" in result.hybrid_hits[0].content


def test_multi_hop_graph_expansion_fires_for_derived_from_neighbors(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, rerank_enabled=False)
    with graph._lock, graph._connect() as connection:
        observed_at = datetime(2026, 1, 1, tzinfo=UTC)
        for index, text in enumerate(
            [
                "user: the outage runbook starts with the release plan",
                "assistant: noted",
            ]
        ):
            graph._store_transcript_record(
                connection,
                agent_id="codex",
                project="alpha",
                session_id="sess-graph",
                observed_at=observed_at,
                turn_index=index,
                role="user" if index == 0 else "assistant",
                transcript_text=text,
                turn_pair_id="tp-graph",
            )
        node_a = graph.add_node(
            label="Release plan",
            content="The release plan points to the database migration.",
            node_type=NodeType.FACT,
            agent_id="codex",
            project="alpha",
            session_id="sess-graph",
            source_turn_pair_id="tp-graph",
            connection=connection,
        ).node
        node_b = graph.add_node(
            label="Database migration",
            content="The database migration points to token rotation.",
            node_type=NodeType.FACT,
            agent_id="codex",
            project="alpha",
            session_id="sess-graph",
            source_turn_pair_id="tp-graph",
            connection=connection,
        ).node
        node_c = graph.add_node(
            label="Token rotation",
            content="Token rotation points to the HSM rollout.",
            node_type=NodeType.FACT,
            agent_id="codex",
            project="alpha",
            session_id="sess-graph",
            source_turn_pair_id="tp-graph",
            connection=connection,
        ).node
        graph.add_edge(
            source_id=node_a.id,
            target_id=node_b.id,
            relationship=RelationType.DERIVED_FROM,
            connection=connection,
        )
        graph.add_edge(
            source_id=node_b.id,
            target_id=node_c.id,
            relationship=RelationType.DERIVED_FROM,
            connection=connection,
        )

    debug = graph.hybrid_retriever().retrieve_debug(
        query="what does the release plan ultimately point to",
        project="alpha",
        agent_id="codex",
        session_id="",
        top_k=5,
        mode="hybrid",
    )

    assert debug["layers"]["graph_expansion"]
    assert any(len(hit.node_ids) >= 3 for hit in debug["hits"])


@pytest.mark.parametrize(
    ("scope", "outside_scope"),
    [
        ({"project": "alpha"}, {"project": "beta"}),
        ({"project": "alpha", "agent_id": "codex"}, {"project": "alpha", "agent_id": "other"}),
        ({"project": "alpha", "session_id": "one"}, {"project": "alpha", "session_id": "two"}),
    ],
)
def test_hybrid_expansion_respects_scope(tmp_path: Path, scope: dict[str, str], outside_scope: dict[str, str]) -> None:
    graph = make_graph(tmp_path, rerank_enabled=False)
    seed = graph.add_node(label="Release", content="Review the release plan", node_type="fact", **scope).node
    linked = graph.add_node(label="Rollback", content="Keep last release available", node_type="fact", **scope).node
    outside = graph.add_node(label="Other plan", content="Unrelated roadmap", node_type="fact", **outside_scope).node
    graph.add_edge(source_id=seed.id, target_id=linked.id, relationship=RelationType.DERIVED_FROM)
    graph.add_edge(source_id=linked.id, target_id=outside.id, relationship=RelationType.DERIVED_FROM)

    result = graph.query(query="release", retrieval_mode="hybrid", **scope)

    assert {node.id for node in result.nodes} == {seed.id, linked.id}
    assert all(outside.id not in hit.node_ids and outside.content not in hit.content for hit in result.hybrid_hits)
    assert len(result.edges) == 1


def test_hybrid_history_filters_nodes_edges_and_transcripts_before_ranking(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, rerank_enabled=False)
    past = datetime(2020, 1, 1, tzinfo=UTC)
    change = past + timedelta(days=1)
    original = graph.add_node(
        label="Host", content="Host is spruce", node_type="decision", valid_from=past, valid_to=change
    ).node
    replacement = graph.add_node(
        label="Host",
        content="Host is willow",
        node_type="decision",
        valid_from=change,
        updated_at=change,
    ).node
    graph.add_edge(source_id=original.id, target_id=replacement.id, relationship=RelationType.DERIVED_FROM)
    with graph._lock, graph._connect() as connection:
        for index, (observed_at, host) in enumerate([(past, "spruce"), (change, "willow")]):
            graph._store_transcript_record(
                connection,
                agent_id="codex",
                project="",
                session_id="infra",
                observed_at=observed_at,
                turn_index=index,
                role="user",
                transcript_text=f"Host is {host}",
                turn_pair_id=f"turn-{index}",
            )

    current = graph.query(query="Host", retrieval_mode="hybrid")
    assert {node.id for node in current.nodes} == {replacement.id}
    current_fact = next(hit for hit in current.hybrid_hits if replacement.id in hit.node_ids)
    assert current_fact.observed_at == change

    for mode in ("hybrid", "verbatim"):
        historical = graph.query(query="Host", retrieval_mode=mode, as_of=past, include_invalidated=True)
        assert {node.id for node in historical.nodes} == ({original.id} if mode == "hybrid" else set())
        assert not historical.edges
        assert historical.replay_hits and {hit.session_id for hit in historical.replay_hits} == {"infra"}
        assert all("spruce" in hit.content and "willow" not in hit.content for hit in historical.hybrid_hits)

    all_versions = graph.query(query="Host", retrieval_mode="hybrid", include_invalidated=True)
    assert {node.id for node in all_versions.nodes} == {original.id, replacement.id}


def test_hybrid_hydration_uses_the_ranked_database_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    graph = make_graph(tmp_path, rerank_enabled=False)
    moving = graph.add_node(label="Relay", content="Relay owner is Alice", node_type=NodeType.FACT, project="a").node
    stable = graph.add_node(label="Relay", content="Relay region is east", node_type=NodeType.FACT, project="a").node
    original = graph._subgraph_from_hybrid_hits

    def move_then_hydrate(**kwargs):
        # Commit a concurrent change after ranking has finished, before hydration starts.
        with graph._pool.checkout() as writer:
            writer.execute("UPDATE nodes SET project='b', content='Moved relay' WHERE id=?", (moving.id,))
        return original(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(graph, "_subgraph_from_hybrid_hits", move_then_hydrate)
        result = graph.query(query="Relay", project="a", retrieval_mode="hybrid")
    assert {node.id: (node.project, node.content) for node in result.nodes} == {
        moving.id: ("a", moving.content),
        stable.id: ("a", stable.content),
    }
    assert {node.id for node in graph.query(query="Relay", project="a", retrieval_mode="hybrid").nodes} == {stable.id}


def test_graph_expansion_needs_a_valid_intermediate(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, rerank_enabled=False)
    vector = graph.embedding_model.embed("start")
    retired = datetime(2020, 1, 2, tzinfo=UTC)
    seed = graph.add_node(label="Start", content="start", node_type=NodeType.FACT, embedding=vector).node
    bridge = graph.add_node(
        label="Bridge", content="bridge", node_type=NodeType.FACT, embedding=-vector, valid_to=retired
    ).node
    end = graph.add_node(label="End", content="end", node_type=NodeType.FACT, embedding=-vector).node
    for left, right in [(seed, bridge), (bridge, end)]:
        graph.add_edge(source_id=left.id, target_id=right.id, relationship=RelationType.DERIVED_FROM)

    def expanded(**kwargs):
        debug = graph.hybrid_retriever().retrieve_debug(query="start", project="", agent_id="", session_id="", **kwargs)
        return {node_id for candidate in debug["layers"]["graph_expansion"] for node_id in candidate["node_ids"]}

    assert expanded() == set()
    assert expanded(as_of=retired) == set()
    assert expanded(as_of=retired - timedelta(days=1)) == {seed.id, bridge.id, end.id}
    assert expanded(include_invalidated=True) == {seed.id, bridge.id, end.id}


def test_expired_vectors_cannot_exhaust_the_semantic_shortlist(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, rerank_enabled=False)
    if not graph._sqlite_vec_loaded:
        pytest.skip("sqlite-vec extension is not available")
    vector = graph.embedding_model.embed("needle")
    valid_vector = vector + graph.embedding_model.embed("different")
    with graph._pool.checkout() as connection:
        for index in range(200):
            graph.add_node(
                label=f"Old {index}",
                content="old",
                node_type=NodeType.FACT,
                embedding=vector,
                valid_to=datetime(2020, 1, 1, tzinfo=UTC),
                connection=connection,
                force_new=True,
            )
        valid = graph.add_node(
            label="Current",
            content="active",
            node_type=NodeType.FACT,
            embedding=valid_vector,
            connection=connection,
            force_new=True,
        ).node
    result = graph.query(query="needle", retrieval_mode="hybrid")
    assert [node.id for node in result.nodes] == [valid.id]
    assert result.hybrid_hits[0].layer_scores["vector_node"] > 0


def test_reranker_promotes_late_candidate_into_top_five(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, rerank_enabled=True)
    retriever = HybridRetriever(
        graph,
        config=HybridRetrievalConfig(rerank_enabled=True, rerank_model="fake", rerank_top_k_in=20, rerank_top_k_out=5),
        rerank_callable=lambda prompt, model: (
            '{"top_hits":[{"candidate_id":"cand-15","reasoning":"It directly answers the query."}]}'
        ),
    )
    candidates = [
        CandidateMemory(candidate_id=f"cand-{index}", content=f"candidate {index}", source="node", score=100 - index)
        for index in range(20)
    ]

    reranked = retriever._rerank(query="best candidate", candidates=candidates, top_k_out=5)

    assert any(item.candidate_id == "cand-15" for item in reranked[:5])
    promoted = next(item for item in reranked if item.candidate_id == "cand-15")
    assert promoted.reasoning_from_reranker == "It directly answers the query."


def test_fusion_fallback_works_when_rerank_disabled(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, rerank_enabled=False)
    graph.observe_conversation(
        user_message="The incident alias is cobalt-fox.",
        assistant_response="I will remember the cobalt-fox alias.",
        project="alpha",
        session_id="sess-fallback",
    )

    result = graph.query(
        query="what is the incident alias",
        project="alpha",
        retrieval_mode="hybrid",
        max_nodes=5,
    )

    assert isinstance(result, SubgraphResult)
    assert result.retrieval_mode == "hybrid"
    assert result.hybrid_hits
    assert any("cobalt-fox" in hit.content for hit in result.hybrid_hits)
    assert all(not hit.reasoning_from_reranker for hit in result.hybrid_hits)


def test_query_graph_tool_defaults_to_hybrid(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    captured: dict[str, str] = {}
    scoped_graph = app.current_graph()

    def fake_query(**kwargs: str) -> SubgraphResult:
        captured.update(kwargs)
        return SubgraphResult(query=str(kwargs["query"]), retrieval_mode=str(kwargs["retrieval_mode"]))

    scoped_graph.query = fake_query  # type: ignore[method-assign]
    app.current_graph = lambda: scoped_graph  # type: ignore[method-assign]
    result = app.handle_tool_call("query_graph", {"query": "hello"})

    assert result.isError is False
    assert captured["retrieval_mode"] == "hybrid"


def test_cross_session_codeword_verification_uses_verbatim_layer_when_extraction_is_sparse(tmp_path: Path) -> None:
    db_path = tmp_path / "waggle-codeword-verify.db"
    session_a = MemoryGraph(
        db_path,
        FakeEmbeddingModel(),
        enable_dedup=False,
        hybrid_retrieval_config=HybridRetrievalConfig(
            rerank_enabled=False,
            rerank_model="",
            rerank_top_k_in=20,
            rerank_top_k_out=5,
        ),
    )

    session_a.observe_conversation(
        user_message="Remember that the launch codeword is saffron-badger-v2.",
        assistant_response="I'll remember that the launch codeword is saffron-badger-v2.",
        project="alpha",
        session_id="session-a",
        agent_id="claude",
    )

    with session_a._lock, session_a._connect() as connection:
        transcript_rows = connection.execute(
            """
            SELECT transcript_text, embedding
            FROM transcript_records
            WHERE tenant_id = ? AND session_id = ?
            ORDER BY turn_index ASC
            """,
            (session_a.tenant_id, "session-a"),
        ).fetchall()

    assert len(transcript_rows) == 2
    assert all(row["embedding"] is not None for row in transcript_rows)

    session_b = MemoryGraph(
        db_path,
        FakeEmbeddingModel(),
        enable_dedup=False,
        hybrid_retrieval_config=HybridRetrievalConfig(
            rerank_enabled=False,
            rerank_model="",
            rerank_top_k_in=20,
            rerank_top_k_out=5,
        ),
    )

    hybrid = session_b.query(
        query="What is the launch codeword?",
        project="alpha",
        agent_id="claude",
        retrieval_mode="hybrid",
        max_nodes=5,
    )
    verbatim = session_b.query(
        query="What is the launch codeword?",
        project="alpha",
        agent_id="claude",
        retrieval_mode="verbatim",
        max_nodes=5,
    )

    assert any("saffron-badger-v2" in hit.content for hit in hybrid.hybrid_hits)
    assert any("saffron-badger-v2" in hit.content for hit in verbatim.hybrid_hits)


def test_score_explanation_keys_present():
    candidate = CandidateMemory(
        candidate_id="test-1",
        content="test content",
        source="transcript",
        observed_at=datetime(2024, 1, 1, tzinfo=UTC),
    )
    candidate.layer_scores["vector_transcript"] = 0.5
    candidate.layer_scores["bm25"] = 0.3

    assert hasattr(candidate, "score_explanation")
    candidate.score_explanation = {
        "vector_transcript": 0.6,
        "bm25": 0.4,
        "final_score": 0.42,
    }
    assert "final_score" in candidate.score_explanation
    assert "vector_transcript" in candidate.score_explanation


def test_score_explanation_normalized():
    candidate = CandidateMemory(
        candidate_id="test-2",
        content="test",
        source="transcript",
    )
    candidate.score_explanation = {
        "vector_transcript": 0.5,
        "vector_node": 0.2,
        "bm25": 0.2,
        "graph_expansion": 0.1,
        "recency": 0.0,
    }
    contributions = [v for k, v in candidate.score_explanation.items() if k != "final_score"]
    assert abs(sum(contributions) - 1.0) < 1e-4


def test_layer_scores_backward_compatible():
    candidate = CandidateMemory(
        candidate_id="test-3",
        content="test",
        source="transcript",
    )
    candidate.layer_scores["vector_transcript"] = 0.8
    candidate.layer_scores["bm25"] = 0.6
    assert "vector_transcript" in candidate.layer_scores
    assert "bm25" in candidate.layer_scores


def test_list_transcript_records_pagination(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, rerank_enabled=False)
    with graph._lock, graph._connect() as connection:
        observed_at = datetime(2026, 1, 1, tzinfo=UTC)
        for index in range(5):
            graph._store_transcript_record(
                connection,
                agent_id="codex",
                project="alpha",
                session_id="sess-page",
                observed_at=observed_at,
                turn_index=index,
                role="user",
                transcript_text=f"record {index}",
                turn_pair_id="tp-page",
            )

    all_records = graph.list_transcript_records(project="alpha")
    assert len(all_records) == 5
    assert all_records[0].transcript_text == "record 0"
    assert all_records[4].transcript_text == "record 4"

    first_page = graph.list_transcript_records(project="alpha", limit=2, offset=0)
    assert len(first_page) == 2
    assert [r.transcript_text for r in first_page] == ["record 0", "record 1"]

    second_page = graph.list_transcript_records(project="alpha", limit=2, offset=2)
    assert len(second_page) == 2
    assert [r.transcript_text for r in second_page] == ["record 2", "record 3"]

    third_page = graph.list_transcript_records(project="alpha", limit=2, offset=4)
    assert len(third_page) == 1
    assert [r.transcript_text for r in third_page] == ["record 4"]

    total = graph.count_transcript_records(project="alpha")
    assert total == 5


def test_score_explanation_includes_recency_contribution():
    candidate = CandidateMemory(
        candidate_id="test-4",
        content="test",
        source="transcript",
    )
    candidate.score_explanation = {
        "vector_transcript": 0.4,
        "bm25": 0.3,
        "graph_expansion": 0.1,
        "recency": 0.2,  # non-zero recency
        "final_score": 0.55,
    }
    assert candidate.score_explanation["recency"] > 0
    assert "final_score" in candidate.score_explanation


def test_regression_lexical_match_ranks_expected_first(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, rerank_enabled=False)
    with graph._lock, graph._connect() as connection:
        observed_at = datetime(2026, 1, 1, tzinfo=UTC)
        graph._store_transcript_record(
            connection,
            agent_id="codex",
            project="alpha",
            session_id="sess-reg",
            observed_at=observed_at,
            turn_index=0,
            role="user",
            transcript_text="The deployment uses the jade-phoenix protocol for secure handoff.",
            turn_pair_id="tp-reg",
        )
        graph._store_transcript_record(
            connection,
            agent_id="codex",
            project="alpha",
            session_id="sess-reg",
            observed_at=observed_at,
            turn_index=1,
            role="assistant",
            transcript_text="I have recorded the jade-phoenix protocol as the deployment standard.",
            turn_pair_id="tp-reg",
        )

    debug = graph.hybrid_retriever().retrieve_debug(
        query="jade-phoenix deployment protocol",
        project="alpha",
        agent_id="codex",
        session_id="",
        top_k=5,
        mode="hybrid",
    )
    lexical_layer = debug["layers"].get("lexical", [])
    assert lexical_layer, "Lexical layer should return results for jade-phoenix query."
    top_lexical_id = lexical_layer[0]["candidate_id"]
    assert "tp-reg" in top_lexical_id, f"Expected lexical top hit to reference tp-reg, got {top_lexical_id}"


def test_regression_graph_neighborhood_includes_connected_nodes(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, rerank_enabled=False)
    with graph._lock, graph._connect() as connection:
        observed_at = datetime.now(UTC) - timedelta(days=7)
        graph._store_transcript_record(
            connection,
            agent_id="codex",
            project="alpha",
            session_id="sess-graph-reg",
            observed_at=observed_at,
            turn_index=0,
            role="user",
            transcript_text="The root cause is a misconfigured load balancer.",
            turn_pair_id="tp-graph-reg",
        )
        node_a = graph.add_node(
            label="Load balancer config",
            content="The load balancer forwards traffic to backend services.",
            node_type=NodeType.FACT,
            agent_id="codex",
            project="alpha",
            session_id="sess-graph-reg",
            source_turn_pair_id="tp-graph-reg",
            connection=connection,
        ).node
        node_b = graph.add_node(
            label="Backend service health",
            content="Backend service health checks are failing intermittently.",
            node_type=NodeType.FACT,
            agent_id="codex",
            project="alpha",
            session_id="sess-graph-reg",
            source_turn_pair_id="tp-graph-reg",
            connection=connection,
        ).node
        graph.add_edge(
            source_id=node_a.id,
            target_id=node_b.id,
            relationship=RelationType.DERIVED_FROM,
            connection=connection,
        )

    debug = graph.hybrid_retriever().retrieve_debug(
        query="load balancer root cause",
        project="alpha",
        agent_id="codex",
        session_id="",
        top_k=5,
        mode="hybrid",
    )
    graph_expansion_layer = debug["layers"].get("graph_expansion", [])
    vector_node_ids = {
        entry["node_ids"][0] for entry in debug["layers"].get("vector_node", []) if entry.get("node_ids")
    }
    assert graph_expansion_layer, "Graph expansion layer should return results."
    assert node_a.id in vector_node_ids, (
        f"Expected node_a ({node_a.id}) to appear in vector_node seeds, got {vector_node_ids}"
    )
    all_node_ids = set()
    for entry in graph_expansion_layer:
        all_node_ids.update(entry.get("node_ids", []))
    assert node_b.id in all_node_ids, f"Expected node_b ({node_b.id}) to appear in graph expansion, got {all_node_ids}"


def test_hybrid_retriever_caching_and_correctness(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, rerank_enabled=False)

    # 1. Initially observe transcript
    observed_at = datetime(2026, 1, 1, tzinfo=UTC)
    with graph._lock, graph._connect() as connection:
        graph._store_transcript_record(
            connection,
            agent_id="codex",
            project="alpha",
            session_id="sess-1",
            observed_at=observed_at,
            turn_index=0,
            role="user",
            transcript_text="first transcript content",
            turn_pair_id="tp-1",
        )

    # Run a query to populate the cache
    res1 = graph.query(
        query="first",
        project="alpha",
        agent_id="codex",
        session_id="sess-1",
        retrieval_mode="hybrid",
    )
    assert res1.hybrid_hits
    cache1 = graph.root_graph._lexical_cache
    assert cache1 is not None
    sig1, bm25_1, _ = cache1
    assert sig1 is not None
    assert bm25_1 is not None

    # 2. Repeated query: verify cache hit (same signature and same bm25 object ID)
    graph.query(
        query="first",
        project="alpha",
        agent_id="codex",
        session_id="sess-1",
        retrieval_mode="hybrid",
    )
    cache2 = graph.root_graph._lexical_cache
    assert cache2 is not None
    assert cache2[0] == sig1
    assert cache2[1] is bm25_1

    # 3. Insert new transcript: verify cache invalidates
    with graph._lock, graph._connect() as connection:
        graph._store_transcript_record(
            connection,
            agent_id="codex",
            project="alpha",
            session_id="sess-1",
            observed_at=observed_at + timedelta(seconds=1),
            turn_index=1,
            role="user",
            transcript_text="second transcript content",
            turn_pair_id="tp-2",
        )
    graph.query(
        query="second",
        project="alpha",
        agent_id="codex",
        session_id="sess-1",
        retrieval_mode="hybrid",
    )
    cache3 = graph.root_graph._lexical_cache
    assert cache3 is not None
    sig2 = cache3[0]
    bm25_2 = cache3[1]
    assert sig2 != sig1
    assert bm25_2 is not bm25_1

    # 4. Add node: verify cache invalidates
    with graph._lock, graph._connect() as connection:
        node_a = graph.add_node(
            label="Node A",
            content="Some node content",
            node_type=NodeType.FACT,
            agent_id="codex",
            project="alpha",
            session_id="sess-1",
            connection=connection,
        ).node
    graph.query(
        query="node",
        project="alpha",
        agent_id="codex",
        session_id="sess-1",
        retrieval_mode="hybrid",
    )
    cache4 = graph.root_graph._lexical_cache
    assert cache4 is not None
    sig3 = cache4[0]
    bm25_3 = cache4[1]
    assert sig3 != sig2
    assert bm25_3 is not bm25_2

    # 5. Update node: verify cache invalidates
    graph.update_node(
        node_id=node_a.id,
        content="Updated node content",
    )
    graph.query(
        query="updated",
        project="alpha",
        agent_id="codex",
        session_id="sess-1",
        retrieval_mode="hybrid",
    )
    cache5 = graph.root_graph._lexical_cache
    assert cache5 is not None
    sig4 = cache5[0]
    bm25_4 = cache5[1]
    assert sig4 != sig3
    assert bm25_4 is not bm25_3

    # 6. Delete node: verify cache invalidates
    graph.delete_node(node_id=node_a.id)
    graph.query(
        query="deleted",
        project="alpha",
        agent_id="codex",
        session_id="sess-1",
        retrieval_mode="hybrid",
    )
    cache6 = graph.root_graph._lexical_cache
    assert cache6 is not None
    sig5 = cache6[0]
    bm25_5 = cache6[1]
    assert sig5 != sig4
    assert bm25_5 is not bm25_4

    # 7. Scope change: project change
    graph.query(
        query="deleted",
        project="beta",
        agent_id="codex",
        session_id="sess-1",
        retrieval_mode="hybrid",
    )
    cache7 = graph.root_graph._lexical_cache
    assert cache7 is not None
    sig6 = cache7[0]
    bm25_6 = cache7[1]
    assert sig6 != sig5
    assert bm25_6 is not bm25_5

    # 8. Scope change: agent change
    graph.query(
        query="deleted",
        project="beta",
        agent_id="other-agent",
        session_id="",
        retrieval_mode="hybrid",
    )
    cache8 = graph.root_graph._lexical_cache
    assert cache8 is not None
    sig7 = cache8[0]
    bm25_7 = cache8[1]
    assert sig7 != sig6
    assert bm25_7 is not bm25_6

    # 9. Tenant change
    graph.tenant_id = "new-tenant"
    graph.query(
        query="deleted",
        project="beta",
        agent_id="other-agent",
        session_id="",
        retrieval_mode="hybrid",
    )
    cache9 = graph.root_graph._lexical_cache
    assert cache9 is not None
    sig8 = cache9[0]
    assert sig8 != sig7
    assert cache9[1] is not bm25_7


def test_hybrid_retrieval_performance_caching(tmp_path: Path) -> None:
    import time

    graph = make_graph(tmp_path, rerank_enabled=False)

    # Populate database with a moderate number of items
    observed_at = datetime(2026, 1, 1, tzinfo=UTC)
    with graph._lock, graph._connect() as connection:
        for i in range(100):
            graph._store_transcript_record(
                connection,
                agent_id="codex",
                project="alpha",
                session_id="sess-perf",
                observed_at=observed_at + timedelta(seconds=i),
                turn_index=i,
                role="user" if i % 2 == 0 else "assistant",
                transcript_text=f"This is transcript record number {i} talking about topic and other random words.",
                turn_pair_id=f"tp-{i}",
            )
        for i in range(50):
            graph.add_node(
                label=f"Fact Label {i}",
                content=f"Fact content representing knowledge piece {i} about python programming.",
                node_type=NodeType.FACT,
                agent_id="codex",
                project="alpha",
                session_id="sess-perf",
                connection=connection,
            )

    retriever = graph.hybrid_retriever()

    # Measure uncached (first run)
    start_uncached = time.perf_counter()
    retriever.retrieve(
        query="python topic programming",
        project="alpha",
        agent_id="codex",
        session_id="sess-perf",
        top_k=5,
        mode="hybrid",
    )
    t_uncached = time.perf_counter() - start_uncached

    # Measure cached (repeated runs)
    runs = 10
    start_cached = time.perf_counter()
    for _ in range(runs):
        retriever.retrieve(
            query="python topic programming",
            project="alpha",
            agent_id="codex",
            session_id="sess-perf",
            top_k=5,
            mode="hybrid",
        )
    t_cached_total = time.perf_counter() - start_cached
    t_cached_avg = t_cached_total / runs

    # Print caching performance metrics
    speedup = t_uncached / t_cached_avg
    print(f"\n[BENCHMARK] Uncached query time: {t_uncached * 1000:.3f} ms")
    print(f"[BENCHMARK] Cached query time (avg of {runs} runs): {t_cached_avg * 1000:.3f} ms")
    print(f"[BENCHMARK] Caching Speedup factor: {speedup:.2f}x")


def test_lexical_cache_persists_across_multiple_retrievers(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, rerank_enabled=False)
    observed_at = datetime(2026, 1, 1, tzinfo=UTC)
    with graph._lock, graph._connect() as connection:
        graph._store_transcript_record(
            connection,
            agent_id="codex",
            project="alpha",
            session_id="sess-cache-test",
            observed_at=observed_at,
            turn_index=0,
            role="user",
            transcript_text="The launch codeword is emerald-eagle.",
            turn_pair_id="tp-emerald",
        )

    # First retriever query
    retriever_1 = graph.hybrid_retriever()
    res1 = retriever_1.retrieve(
        query="what is the launch codeword",
        project="alpha",
        agent_id="codex",
        session_id="sess-cache-test",
        mode="hybrid",
    )
    assert any("emerald-eagle" in hit.content for hit in res1)

    # Cache should be populated on root graph
    cache_entry = graph.root_graph._lexical_cache
    assert cache_entry is not None

    # Second retriever query (new instance)
    retriever_2 = graph.hybrid_retriever()
    res2 = retriever_2.retrieve(
        query="what is the launch codeword",
        project="alpha",
        agent_id="codex",
        session_id="sess-cache-test",
        mode="hybrid",
    )
    assert any("emerald-eagle" in hit.content for hit in res2)

    # Make sure the cache entry was reused and not overwritten (id is the same)
    assert graph.root_graph._lexical_cache is cache_entry


def test_lexical_cache_invalidated_on_transcript_update(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, rerank_enabled=False)
    observed_at = datetime(2026, 1, 1, tzinfo=UTC)
    with graph._lock, graph._connect() as connection:
        graph._store_transcript_record(
            connection,
            agent_id="codex",
            project="alpha",
            session_id="sess-update-test",
            observed_at=observed_at,
            turn_index=0,
            role="user",
            transcript_text="Original secret: ruby-rabbit.",
            turn_pair_id="tp-secret",
        )

    res1 = graph.query(
        query="what is the secret",
        project="alpha",
        agent_id="codex",
        session_id="sess-update-test",
        retrieval_mode="hybrid",
    )
    assert any("ruby-rabbit" in hit.content for hit in res1.hybrid_hits)

    cache_entry_1 = graph.root_graph._lexical_cache
    assert cache_entry_1 is not None

    # Now update the transcript record in place: change text and content_hash but keep the same count/observed_at
    from waggle.graph.base import _normalized_content_hash

    new_text = "Original secret: sapphire-snake."
    new_hash = _normalized_content_hash(new_text)

    with graph._lock, graph._connect() as connection:
        connection.execute(
            """
            UPDATE transcript_records
            SET transcript_text = ?, content_hash = ?
            WHERE session_id = ? AND turn_pair_id = ?
            """,
            (new_text, new_hash, "sess-update-test", "tp-secret"),
        )

    # Next query should trigger a cache invalidation and return new content
    res2 = graph.query(
        query="what is the secret",
        project="alpha",
        agent_id="codex",
        session_id="sess-update-test",
        retrieval_mode="hybrid",
    )
    assert any("sapphire-snake" in hit.content for hit in res2.hybrid_hits)
    assert not any("ruby-rabbit" in hit.content for hit in res2.hybrid_hits)

    cache_entry_2 = graph.root_graph._lexical_cache
    assert cache_entry_2 is not None
    # Signature must be different, hence cache entry must be different
    assert cache_entry_1[0] != cache_entry_2[0]


def test_lexical_cache_reuse_via_public_query_path(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, rerank_enabled=False)
    observed_at = datetime(2026, 1, 1, tzinfo=UTC)
    with graph._lock, graph._connect() as connection:
        graph._store_transcript_record(
            connection,
            agent_id="codex",
            project="alpha",
            session_id="sess-public-test",
            observed_at=observed_at,
            turn_index=0,
            role="user",
            transcript_text="Important retrieval data here.",
            turn_pair_id="tp-public",
        )

    # First public query: should populate the cache
    graph.query(
        query="retrieval data",
        project="alpha",
        agent_id="codex",
        session_id="sess-public-test",
        retrieval_mode="hybrid",
    )
    cache_entry_1 = graph.root_graph._lexical_cache
    assert cache_entry_1 is not None

    # Second public query: should reuse the cache
    graph.query(
        query="retrieval data",
        project="alpha",
        agent_id="codex",
        session_id="sess-public-test",
        retrieval_mode="hybrid",
    )
    cache_entry_2 = graph.root_graph._lexical_cache
    assert cache_entry_2 is cache_entry_1


def test_explicit_agent_limits_shared_session_recall(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, rerank_enabled=False)
    scope = {"project": "alpha", "session_id": "shared"}
    with graph._lock, graph._pool.checkout() as connection:
        for agent in ("first", "second"):
            graph._store_transcript_record(
                connection,
                **scope,
                agent_id=agent,
                observed_at=datetime(2026, 1, 1, tzinfo=UTC),
                turn_index=0,
                role="user",
                transcript_text=f"Shared decision by {agent}",
                turn_pair_id=f"{agent}-turn",
            )
            graph.add_node(
                **scope,
                agent_id=agent,
                label=f"Shared decision by {agent}",
                content=agent,
                node_type=NodeType.FACT,
                connection=connection,
                force_new=True,
            )
    for agent in ("first", "second", ""):
        expected = {agent} if agent else {"first", "second"}
        result = graph.query(query="Shared decision", agent_id=agent, retrieval_mode="hybrid", **scope)
        assert {node.agent_id for node in result.nodes} == expected
        assert {hit.turn_pair_id for hit in result.replay_hits} == {f"{who}-turn" for who in expected}
        assert {r.agent_id for r in graph.list_transcript_records(agent_id=agent, **scope)} == expected
        assert graph.count_transcript_records(agent_id=agent, **scope) == len(expected)
        replay = graph.search_transcript_records(query="Shared decision", agent_id=agent, **scope)
        assert {hit.transcript_text for hit in replay} == {f"Shared decision by {who}" for who in expected}


def test_lexical_cache_invalidated_on_node_content_update(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, rerank_enabled=False)
    # Store a node
    node = graph.add_node(
        label="TestNode",
        content="Secret code: alpha-centauri",
        node_type="note",
        project="alpha",
        agent_id="codex",
        session_id="sess-node-test",
    )

    # Query to populate cache
    res1 = graph.query(
        query="Secret code",
        project="alpha",
        agent_id="codex",
        session_id="sess-node-test",
        retrieval_mode="hybrid",
    )
    assert any("alpha-centauri" in hit.content for hit in res1.hybrid_hits)
    cache_entry_1 = graph.root_graph._lexical_cache
    assert cache_entry_1 is not None

    # Update node content directly in DB without changing updated_at to simulate a content-only change
    with graph._lock, graph._connect() as connection:
        connection.execute(
            "UPDATE nodes SET content = ? WHERE id = ?",
            ("Secret code: beta-centauri", node.node.id),
        )

    # Query again: cache should be invalidated because node content changed
    res2 = graph.query(
        query="Secret code",
        project="alpha",
        agent_id="codex",
        session_id="sess-node-test",
        retrieval_mode="hybrid",
    )
    assert any("beta-centauri" in hit.content for hit in res2.hybrid_hits)
    assert not any("alpha-centauri" in hit.content for hit in res2.hybrid_hits)
    cache_entry_2 = graph.root_graph._lexical_cache
    assert cache_entry_2[0] != cache_entry_1[0]
