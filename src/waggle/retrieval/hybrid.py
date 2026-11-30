from __future__ import annotations

import json
import math
import os
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

import numpy as np

from waggle.graph.base import _filter_valid_nodes
from waggle.intelligence import tokenize_text
from waggle.models import HybridHit, Node, RelationType
from waggle.rlm import run_gemini_one_shot, run_groq_one_shot, run_ollama_one_shot

RRF_K = 60.0

HYBRID_RERANKER_PROMPT = """You are reranking memory retrieval candidates for a conversational memory system.

You will receive:
1. A user query.
2. Up to 20 candidate memories.

Candidates may be:
- verbatim transcript snippets
- extracted graph facts
- fused memories that contain both transcript evidence and graph facts

Return STRICT JSON only. No markdown. No commentary.

Rules:
- Pick the {top_k_out} most relevant candidates, in order.
- Favor direct answer-bearing evidence over vague topical overlap.
- Prefer candidates that resolve the exact entities, values, dates, or relationships in the query.
- For multi-hop questions, prefer candidates that collectively connect the needed facts.
- Do not fabricate candidate ids or reasoning.
- Each reasoning string must be exactly one sentence.

JSON schema:
{schema_json}

User query:
{query}

Candidates:
{candidates_json}
"""

HYBRID_RERANKER_SCHEMA = {
    "type": "object",
    "properties": {
        "top_hits": {
            "type": "array",
            "maxItems": 5,
            "items": {
                "type": "object",
                "properties": {
                    "candidate_id": {"type": "string"},
                    "reasoning": {"type": "string"},
                },
                "required": ["candidate_id", "reasoning"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["top_hits"],
    "additionalProperties": False,
}


@dataclass(slots=True)
class HybridRetrievalConfig:
    vector_weight: float = 1.0
    bm25_weight: float = 1.0
    graph_weight: float = 1.0
    recency_weight: float = 1.0
    rerank_enabled: bool = False
    rerank_model: str = "claude-3-5-sonnet-latest"
    rerank_top_k_in: int = 20
    rerank_top_k_out: int = 5
    recency_half_life_days: float = 30.0


@dataclass(slots=True)
class TurnPairCandidate:
    turn_pair_id: str
    session_id: str
    project: str
    agent_id: str
    transcript_text: str
    transcript_snippet: str
    observed_at: datetime
    turn_indices: list[int]
    roles: list[str]
    embeddings: list[np.ndarray]


@dataclass(slots=True)
class CandidateMemory:
    candidate_id: str
    content: str
    source: str
    session_id: str = ""
    turn_pair_id: str = ""
    node_ids: list[str] = field(default_factory=list)
    transcript_text: str = ""
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    observed_at: datetime | None = None
    score: float = 0.0
    layer_scores: dict[str, float] = field(default_factory=dict)
    score_explanation: dict[str, float] = field(default_factory=dict)
    reasoning_from_reranker: str = ""

    @classmethod
    def from_node(cls, node: Node) -> CandidateMemory:
        return cls(
            candidate_id=f"node:{node.id}",
            content=f"{node.label}: {node.content}",
            source="node",
            session_id=node.session_id,
            turn_pair_id=node.source_turn_pair_id,
            node_ids=[node.id],
            valid_from=node.valid_from,
            valid_to=node.valid_to,
            observed_at=node.observed_at or node.valid_from or node.updated_at,
        )


def _rrf(rank: int) -> float:
    return 1.0 / (RRF_K + rank)


def _age_days(timestamp: datetime | None, *, now: datetime) -> float:
    if timestamp is None:
        return 0.0
    normalized = timestamp if timestamp.tzinfo is not None else timestamp.replace(tzinfo=UTC)
    return max((now - normalized.astimezone(UTC)).total_seconds() / 86400.0, 0.0)


def _recency_decay(age_days: float, half_life_days: float) -> float:
    if half_life_days <= 0:
        return 1.0
    return math.exp(-age_days / half_life_days)


def _cosine(a: np.ndarray, b: np.ndarray, embedding_model: Any) -> float:
    return max(float(embedding_model.cosine_similarity(a, b)), 0.0)


def _safe_float(value: float) -> float:
    return float(max(0.0, value))


class SimpleBM25:
    def __init__(self, documents: dict[str, list[str]]) -> None:
        self.documents = documents
        self.doc_count = len(documents)
        self.avgdl = sum(len(tokens) for tokens in documents.values()) / self.doc_count if self.doc_count else 0.0
        self.doc_freq: Counter[str] = Counter()
        self.term_freqs: dict[str, Counter[str]] = {}
        for doc_id, tokens in documents.items():
            frequencies = Counter(tokens)
            self.term_freqs[doc_id] = frequencies
            for term in frequencies:
                self.doc_freq[term] += 1

    def score(self, query: str, *, k1: float = 1.5, b: float = 0.75) -> dict[str, float]:
        query_terms = list(tokenize_text(query))
        if not query_terms or not self.documents:
            return {}
        scores: dict[str, float] = {}
        for doc_id, tokens in self.documents.items():
            dl = max(len(tokens), 1)
            total = 0.0
            freqs = self.term_freqs[doc_id]
            for term in query_terms:
                tf = freqs.get(term, 0)
                if tf <= 0:
                    continue
                df = self.doc_freq.get(term, 0)
                idf = math.log(1.0 + ((self.doc_count - df + 0.5) / (df + 0.5)))
                denom = tf + k1 * (1.0 - b + b * (dl / max(self.avgdl, 1.0)))
                total += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-9))
            if total > 0.0:
                scores[doc_id] = total
        return scores


class HybridRetriever:
    def __init__(
        self,
        graph: Any,
        *,
        config: HybridRetrievalConfig | None = None,
        rerank_callable: Callable[[str, str], str] | None = None,
    ) -> None:
        self.graph = graph
        self.config = config or HybridRetrievalConfig(
            recency_half_life_days=getattr(graph, "recency_half_life_days", 30.0)
        )
        self.rerank_callable = rerank_callable

    @property
    def _lexical_cache_sig(self) -> Any:
        cache = self.graph.root_graph._lexical_cache
        return cache[0] if cache is not None else None

    @_lexical_cache_sig.setter
    def _lexical_cache_sig(self, value: Any) -> None:
        cache = self.graph.root_graph._lexical_cache
        if cache is None:
            self.graph.root_graph._lexical_cache = (value, None, None)
        else:
            self.graph.root_graph._lexical_cache = (value, cache[1], cache[2])

    @property
    def _lexical_cache_bm25(self) -> Any:
        cache = self.graph.root_graph._lexical_cache
        return cache[1] if cache is not None else None

    @_lexical_cache_bm25.setter
    def _lexical_cache_bm25(self, value: Any) -> None:
        cache = self.graph.root_graph._lexical_cache
        if cache is None:
            self.graph.root_graph._lexical_cache = (None, value, None)
        else:
            self.graph.root_graph._lexical_cache = (cache[0], value, cache[2])

    @property
    def _lexical_cache_payloads(self) -> Any:
        cache = self.graph.root_graph._lexical_cache
        return cache[2] if cache is not None else None

    @_lexical_cache_payloads.setter
    def _lexical_cache_payloads(self, value: Any) -> None:
        cache = self.graph.root_graph._lexical_cache
        if cache is None:
            self.graph.root_graph._lexical_cache = (None, None, value)
        else:
            self.graph.root_graph._lexical_cache = (cache[0], cache[1], value)

    def retrieve(
        self,
        query: str,
        project: str,
        agent_id: str,
        session_id: str,
        top_k: int = 5,
        *,
        mode: str = "hybrid",
    ) -> list[HybridHit]:
        payload = self.retrieve_debug(
            query=query,
            project=project,
            agent_id=agent_id,
            session_id=session_id,
            top_k=top_k,
            mode=mode,
        )
        return payload["hits"]

    def retrieve_debug(
        self,
        query: str,
        project: str,
        agent_id: str,
        session_id: str,
        top_k: int = 5,
        *,
        mode: str = "hybrid",
        as_of: datetime | None = None,
        include_invalidated: bool = False,
    ) -> dict[str, Any]:
        normalized_mode = mode.strip().lower()
        if normalized_mode not in {"hybrid", "verbatim"}:
            raise ValueError("HybridRetriever mode must be 'hybrid' or 'verbatim'.")

        if as_of is not None and as_of.tzinfo is None:
            as_of = as_of.replace(tzinfo=UTC)
        turn_pairs = self._load_turn_pairs(project=project, agent_id=agent_id, session_id=session_id, as_of=as_of)
        query_embedding = self.graph.embedding_model.embed(self.graph._expand_query_aliases(query))
        now = as_of or datetime.now(UTC)
        if now.tzinfo is None:
            now = now.replace(tzinfo=UTC)
        else:
            now = now.astimezone(UTC)

        transcript_vector_ranked = self._rank_turn_pairs(query_embedding, turn_pairs)[:20]
        node_vector_ranked = (
            []
            if normalized_mode == "verbatim"
            else self._rank_nodes(
                query_embedding,
                project=project,
                agent_id=agent_id,
                session_id=session_id,
                as_of=as_of,
                include_invalidated=include_invalidated,
            )[:20]
        )
        lexical_ranked = self._rank_lexical(
            query=query,
            turn_pairs=turn_pairs,
            project=project,
            agent_id=agent_id,
            session_id=session_id,
            include_nodes=normalized_mode != "verbatim",
            as_of=as_of,
            include_invalidated=include_invalidated,
        )[:20]
        graph_expanded_ranked = (
            []
            if normalized_mode == "verbatim"
            else self._expand_graph_candidates(
                node_vector_ranked,
                project=project,
                session_id=session_id,
                agent_id=agent_id,
                turn_pairs_by_id={pair.turn_pair_id: pair for pair in turn_pairs},
                as_of=as_of,
                include_invalidated=include_invalidated,
            )[:20]
        )

        unified = self._fuse_candidates(
            transcript_vector_ranked=transcript_vector_ranked,
            node_vector_ranked=node_vector_ranked,
            lexical_ranked=lexical_ranked,
            graph_expanded_ranked=graph_expanded_ranked,
            now=now,
        )
        fused_top = sorted(unified.values(), key=lambda item: item.score, reverse=True)[: self.config.rerank_top_k_in]

        top_k_out = min(top_k, self.config.rerank_top_k_out) if self.config.rerank_enabled else top_k
        reranked = self._rerank(query=query, candidates=fused_top, top_k_out=top_k_out)

        hits = [
            HybridHit(
                content=item.content,
                score=item.score,
                source=item.source,
                session_id=item.session_id,
                turn_pair_id=item.turn_pair_id,
                node_ids=item.node_ids,
                reasoning_from_reranker=item.reasoning_from_reranker,
                observed_at=item.observed_at,
                layer_scores=item.layer_scores,
                score_explanation=item.score_explanation,
            )
            for item in reranked
        ]
        return {
            "hits": hits,
            "layers": {
                "vector_transcript": self._summarize_layer(transcript_vector_ranked),
                "vector_node": self._summarize_layer(node_vector_ranked),
                "lexical": self._summarize_layer(lexical_ranked),
                "graph_expansion": self._summarize_layer(graph_expanded_ranked),
            },
            "fused_top20": [
                {
                    "candidate_id": item.candidate_id,
                    "source": item.source,
                    "turn_pair_id": item.turn_pair_id,
                    "node_ids": item.node_ids,
                    "score": item.score,
                    "layer_scores": item.layer_scores,
                }
                for item in fused_top
            ],
        }

    def _scope_sql(self, project: str, agent_id: str, session_id: str, prefix: str = "") -> tuple[str, list[str]]:
        """Use the same partition for every retrieval layer. A session may span agents."""
        fields = {"tenant_id": self.graph.tenant_id}
        if project.strip():
            fields["project"] = project.strip()
        if session_id.strip():
            fields["session_id"] = session_id.strip()
        elif agent_id.strip():
            fields["agent_id"] = agent_id.strip()
        return " AND ".join(f"{prefix}{field} = ?" for field in fields), list(fields.values())

    def _load_turn_pairs(
        self, *, project: str, agent_id: str, session_id: str, as_of: datetime | None = None
    ) -> list[TurnPairCandidate]:
        with self.graph._lock.read(), self.graph._pool.checkout() as connection:
            scope_sql, params = self._scope_sql(project, agent_id, session_id)
            rows = connection.execute(
                f"""
                SELECT id, tenant_id, agent_id, project, session_id, observed_at, turn_index, role,
                       transcript_text, embedding, embedding_model_id, embedding_dim, content_hash, turn_pair_id, metadata
                FROM transcript_records
                WHERE {scope_sql}
                ORDER BY observed_at DESC, turn_index DESC
                """,
                tuple(params),
            ).fetchall()

        grouped: dict[str, list[Any]] = defaultdict(list)
        for row in rows:
            record = self.graph._row_to_transcript_record(row)
            if as_of is not None and record.observed_at > as_of:
                continue
            embedding = self.graph._decode_embedding(row["embedding"])
            turn_pair_id = str(record.turn_pair_id or "").strip()
            if not turn_pair_id:
                turn_pair_id = f"{record.session_id or 'session'}:{record.turn_index}"
            # Keep the row even if its embedding failed the checksum: its text
            # still belongs in the lexical (BM25) layer. The corrupt embedding is
            # excluded from the semantic side below.
            grouped[turn_pair_id].append((record, embedding))

        pairs: list[TurnPairCandidate] = []
        for turn_pair_id, items in grouped.items():
            ordered = sorted(items, key=lambda item: item[0].turn_index)
            transcript_text = "\n".join(f"{item[0].role}: {item[0].transcript_text}" for item in ordered)
            record0 = ordered[0][0]
            pairs.append(
                TurnPairCandidate(
                    turn_pair_id=turn_pair_id,
                    session_id=record0.session_id,
                    project=record0.project,
                    agent_id=record0.agent_id,
                    transcript_text=transcript_text,
                    transcript_snippet=transcript_text[:280],
                    observed_at=record0.observed_at,
                    turn_indices=[item[0].turn_index for item in ordered],
                    roles=[item[0].role for item in ordered],
                    embeddings=[item[1] for item in ordered if item[1] is not None],
                )
            )
        return pairs

    def _rank_turn_pairs(
        self, query_embedding: np.ndarray, turn_pairs: list[TurnPairCandidate]
    ) -> list[CandidateMemory]:
        ranked: list[CandidateMemory] = []
        for pair in turn_pairs:
            if not pair.embeddings:
                continue
            semantic = max(
                _cosine(query_embedding, embedding, self.graph.embedding_model) for embedding in pair.embeddings
            )
            if semantic <= 0:
                continue
            ranked.append(
                CandidateMemory(
                    candidate_id=f"tp:{pair.turn_pair_id}",
                    content=pair.transcript_text,
                    source="transcript",
                    session_id=pair.session_id,
                    turn_pair_id=pair.turn_pair_id,
                    transcript_text=pair.transcript_text,
                    observed_at=pair.observed_at,
                    layer_scores={"vector_transcript": semantic},
                )
            )
        ranked.sort(key=lambda item: item.layer_scores["vector_transcript"], reverse=True)
        return ranked

    def _rank_nodes(
        self,
        query_embedding: np.ndarray,
        *,
        project: str,
        agent_id: str,
        session_id: str,
        include_invalidated: bool = False,
        as_of: datetime | None = None,
    ) -> list[CandidateMemory]:
        scope_sql, params = self._scope_sql(project, agent_id, session_id)

        if getattr(self.graph, "_sqlite_vec_loaded", False):
            with self.graph._lock.read(), self.graph._pool.checkout() as connection:
                count = connection.execute(
                    f"SELECT COUNT(*) FROM nodes WHERE {scope_sql} AND embedding IS NOT NULL",
                    tuple(params),
                ).fetchone()[0]
                if count == 0:
                    return []

                vec_scope, vec_params = self._scope_sql(project, agent_id, session_id, prefix="v.")
                k = min(count, 200)
                rows = connection.execute(
                    f"""
                    SELECT n.*
                    FROM vec_nodes v
                    JOIN nodes n ON v.rowid = n.rowid
                    WHERE v.embedding MATCH ?
                      AND {vec_scope}
                      AND k = ?
                    ORDER BY v.distance ASC
                    """,
                    (query_embedding.astype(np.float32).tobytes(), *vec_params, k),
                ).fetchall()
        else:
            with self.graph._lock.read(), self.graph._pool.checkout() as connection:
                rows = connection.execute(
                    f"""
                    SELECT *
                    FROM nodes
                    WHERE {scope_sql} AND embedding IS NOT NULL
                    """,
                    tuple(params),
                ).fetchall()
        loaded_nodes = [self.graph._row_to_node(row) for row in rows]
        valid_ids = {
            node.id for node in _filter_valid_nodes(loaded_nodes, include_invalidated=include_invalidated, as_of=as_of)
        }
        ranked: list[CandidateMemory] = []
        for row, node in zip(rows, loaded_nodes, strict=True):
            if node.id not in valid_ids:
                continue
            embedding = self.graph._decode_embedding(row["embedding"])
            if embedding is None:
                continue
            semantic = _cosine(query_embedding, embedding, self.graph.embedding_model)
            if semantic <= 0:
                continue
            candidate = CandidateMemory.from_node(node)
            candidate.layer_scores["vector_node"] = semantic
            ranked.append(candidate)
        ranked.sort(key=lambda item: item.layer_scores["vector_node"], reverse=True)
        return ranked

    def _get_lexical_db_signature(
        self,
        connection: sqlite3.Connection,
        *,
        project: str,
        agent_id: str,
        session_id: str,
        include_nodes: bool,
        as_of: datetime | None,
    ) -> tuple[Any, ...]:
        """Compute a content-sensitive signature of the current database state
        for cached hybrid retrieval. Uses fast aggregates and hashes row metadata
        (such as content_hash) instead of loading large transcript_text fields
        to optimize memory consumption and speed up cache lookups.
        """
        import hashlib

        scope_sql, params = self._scope_sql(project, agent_id, session_id)
        tx_rows = connection.execute(
            f"""
            SELECT id, role, content_hash, observed_at
            FROM transcript_records
            WHERE {scope_sql}
            ORDER BY id
            """,
            params,
        ).fetchall()

        tx_hasher = hashlib.sha256()
        for r in tx_rows:
            tx_hasher.update(f"{r[0]}|{r[1]}|{r[2]}|{r[3]}".encode())
        tx_hash = tx_hasher.hexdigest()

        node_count = 0
        node_hash = ""
        if include_nodes:
            node_rows = connection.execute(
                f"""
                SELECT id, label, node_type, content, updated_at, valid_from, valid_to
                FROM nodes
                WHERE {scope_sql}
                ORDER BY id
                """,
                params,
            ).fetchall()
            node_count = len(node_rows)
            node_hasher = hashlib.sha256()
            for r in node_rows:
                node_hasher.update(json.dumps(tuple(r)).encode())
            node_hash = node_hasher.hexdigest()

        effective_agent_id = "" if session_id.strip() else agent_id.strip()
        return (
            self.graph.tenant_id,
            project.strip(),
            effective_agent_id,
            session_id.strip(),
            include_nodes,
            as_of,
            len(tx_rows),
            tx_hash,
            node_count,
            node_hash,
        )

    def _rank_lexical(
        self,
        *,
        query: str,
        turn_pairs: list[TurnPairCandidate],
        project: str,
        agent_id: str,
        session_id: str,
        include_nodes: bool,
        include_invalidated: bool = False,
        as_of: datetime | None = None,
    ) -> list[CandidateMemory]:
        cache = self.graph.root_graph._lexical_cache
        sig = None
        bm25 = None
        payloads = None

        with self.graph._lock.read(), self.graph._pool.checkout() as connection:
            sig = self._get_lexical_db_signature(
                connection,
                project=project,
                agent_id=agent_id,
                session_id=session_id,
                include_nodes=include_nodes,
                as_of=as_of,
            )
            if cache is not None and cache[0] == sig and cache[1] is not None and cache[2] is not None:
                bm25 = cache[1]
                payloads = cache[2]
            else:
                documents: dict[str, list[str]] = {}
                payloads = {}
                for pair in turn_pairs:
                    doc_id = f"tp:{pair.turn_pair_id}"
                    documents[doc_id] = list(tokenize_text(pair.transcript_text))
                    payloads[doc_id] = CandidateMemory(
                        candidate_id=doc_id,
                        content=pair.transcript_text,
                        source="transcript",
                        session_id=pair.session_id,
                        turn_pair_id=pair.turn_pair_id,
                        transcript_text=pair.transcript_text,
                        observed_at=pair.observed_at,
                    )
                if include_nodes:
                    scope_sql, params = self._scope_sql(project, agent_id, session_id)
                    rows = connection.execute(
                        f"""
                        SELECT id, agent_id, project, session_id, context_window_id, label, content, node_type, tags, source_prompt,
                               source_turn_pair_id, metadata, evidence_records, valid_from, valid_to, created_at, updated_at,
                               access_count, tenant_id, observed_at
                        FROM nodes
                        WHERE {scope_sql}
                        """,
                        tuple(params),
                    ).fetchall()
                    for row in rows:
                        node = self.graph._row_to_node(row)
                        candidate = CandidateMemory.from_node(node)
                        documents[candidate.candidate_id] = list(tokenize_text(f"{node.label} {node.content}"))
                        payloads[candidate.candidate_id] = candidate
                bm25 = SimpleBM25(documents)
                self.graph.root_graph._lexical_cache = (sig, bm25, payloads)

        scores = bm25.score(query)
        matched = _filter_valid_nodes(
            [payloads[doc_id] for doc_id in scores], include_invalidated=include_invalidated, as_of=as_of
        )
        ranked = [replace(candidate, layer_scores={"bm25": scores[candidate.candidate_id]}) for candidate in matched]
        ranked.sort(key=lambda item: item.layer_scores["bm25"], reverse=True)
        return ranked

    def _expand_graph_candidates(
        self,
        ranked_nodes: list[CandidateMemory],
        *,
        project: str,
        agent_id: str,
        session_id: str,
        turn_pairs_by_id: dict[str, TurnPairCandidate],
        include_invalidated: bool = False,
        as_of: datetime | None = None,
    ) -> list[CandidateMemory]:
        if not ranked_nodes:
            return []
        seed_node_ids = [candidate.node_ids[0] for candidate in ranked_nodes if candidate.node_ids]
        if not seed_node_ids:
            return []
        scope_sql, scope_params = self._scope_sql(project, agent_id, session_id)
        with self.graph._lock.read(), self.graph._pool.checkout() as connection:
            edge_rows = connection.execute(
                f"""
                WITH scoped_nodes AS (SELECT id FROM nodes WHERE {scope_sql})
                SELECT id, tenant_id, source_id, target_id, relationship, weight, metadata, created_at
                FROM edges
                WHERE tenant_id = ? AND relationship IN (?, ?, ?, ?, ?, ?)
                  AND source_id IN (SELECT id FROM scoped_nodes)
                  AND target_id IN (SELECT id FROM scoped_nodes)
                """,
                (
                    *scope_params,
                    self.graph.tenant_id,
                    RelationType.UPDATES.value,
                    RelationType.CONTRADICTS.value,
                    RelationType.DEPENDS_ON.value,
                    RelationType.PART_OF.value,
                    RelationType.DERIVED_FROM.value,
                    RelationType.RELATES_TO.value,
                ),
            ).fetchall()
        adjacency: dict[str, set[str]] = defaultdict(set)
        graph_edges: list[Any] = []
        for row in edge_rows:
            edge = self.graph._row_to_edge(row)
            graph_edges.append(edge)
            adjacency[edge.source_id].add(edge.target_id)
            adjacency[edge.target_id].add(edge.source_id)

        ranked: list[CandidateMemory] = []
        seed_rank_map = {
            candidate.node_ids[0]: index for index, candidate in enumerate(ranked_nodes, start=1) if candidate.node_ids
        }
        for seed_id in seed_node_ids:
            visited = {seed_id}
            frontier = {seed_id}
            for _depth in range(2):
                next_frontier: set[str] = set()
                for current in frontier:
                    for neighbor in adjacency.get(current, set()):
                        if neighbor not in visited:
                            visited.add(neighbor)
                            next_frontier.add(neighbor)
                frontier = next_frontier
                if not frontier:
                    break
            if len(visited) <= 1:
                continue
            with self.graph._lock.read(), self.graph._pool.checkout() as connection:
                loaded_nodes = self.graph._fetch_nodes_by_ids(connection, [seed_id, *sorted(visited - {seed_id})])
            nodes_by_id = {
                node.id: node
                for node in _filter_valid_nodes(loaded_nodes, include_invalidated=include_invalidated, as_of=as_of)
            }
            if seed_id not in nodes_by_id or len(nodes_by_id) < 2:
                continue
            visited_nodes = list(nodes_by_id.values())
            turn_pair_id = next((node.source_turn_pair_id for node in visited_nodes if node.source_turn_pair_id), "")
            transcript_pair = turn_pairs_by_id.get(turn_pair_id)
            transcript_text = transcript_pair.transcript_text if transcript_pair is not None else ""
            seed_node = next((node for node in visited_nodes if node.id == seed_id), None)
            content_parts = [f"{node.label}: {node.content}" for node in visited_nodes]
            for edge in graph_edges:
                if edge.source_id not in nodes_by_id or edge.target_id not in nodes_by_id:
                    continue
                source_label = nodes_by_id[edge.source_id].label
                target_label = nodes_by_id[edge.target_id].label
                relationship = str(getattr(edge.relationship, "value", edge.relationship)).upper()
                prefix = "[CONFLICT]" if relationship == "CONTRADICTS" else "[GRAPH RELATION]"
                content_parts.append(f"{prefix} {source_label} --{relationship}--> {target_label}")
            if transcript_text:
                content_parts.insert(0, transcript_text)
            ranked.append(
                CandidateMemory(
                    candidate_id=f"graph:{seed_id}",
                    content="\n".join(content_parts),
                    source="both" if transcript_text else "node",
                    session_id=next((node.session_id for node in visited_nodes if node.session_id), ""),
                    turn_pair_id=turn_pair_id,
                    node_ids=sorted(node.id for node in visited_nodes),
                    transcript_text=transcript_text,
                    observed_at=(
                        transcript_pair.observed_at
                        if transcript_pair is not None
                        else (
                            seed_node.observed_at or seed_node.valid_from or seed_node.updated_at
                            if seed_node is not None
                            else None
                        )
                    ),
                    layer_scores={"graph_expansion": _rrf(seed_rank_map.get(seed_id, len(seed_rank_map) + 1))},
                )
            )
        ranked.sort(key=lambda item: item.layer_scores["graph_expansion"], reverse=True)
        return ranked

    def _fuse_candidates(
        self,
        *,
        transcript_vector_ranked: list[CandidateMemory],
        node_vector_ranked: list[CandidateMemory],
        lexical_ranked: list[CandidateMemory],
        graph_expanded_ranked: list[CandidateMemory],
        now: datetime,
    ) -> dict[str, CandidateMemory]:
        combined: dict[str, CandidateMemory] = {}

        def key_for(candidate: CandidateMemory) -> str:
            if candidate.turn_pair_id:
                return f"tp:{candidate.turn_pair_id}"
            if candidate.node_ids:
                return f"node:{candidate.node_ids[0]}"
            return candidate.candidate_id

        def merge(candidate: CandidateMemory) -> CandidateMemory:
            key = key_for(candidate)
            existing = combined.get(key)
            if existing is None:
                existing = CandidateMemory(
                    candidate_id=key,
                    content=candidate.content,
                    source=candidate.source,
                    session_id=candidate.session_id,
                    turn_pair_id=candidate.turn_pair_id,
                    node_ids=list(candidate.node_ids),
                    transcript_text=candidate.transcript_text,
                    valid_from=candidate.valid_from,
                    valid_to=candidate.valid_to,
                    observed_at=candidate.observed_at,
                )
                combined[key] = existing
            else:
                if candidate.transcript_text and not existing.transcript_text:
                    existing.transcript_text = candidate.transcript_text
                if candidate.session_id and not existing.session_id:
                    existing.session_id = candidate.session_id
                if candidate.content and candidate.source == "both":
                    existing.content = candidate.content
                elif candidate.layer_scores.get("graph_expansion") and "[" in candidate.content:
                    relation_lines = [line for line in candidate.content.splitlines() if line.startswith("[")]
                    for line in relation_lines:
                        if line not in existing.content:
                            existing.content = f"{existing.content}\n{line}"
                existing.node_ids = sorted(set(existing.node_ids + candidate.node_ids))
                if existing.source != candidate.source:
                    existing.source = "both" if {existing.source, candidate.source} != {"node"} else "node"
                if existing.observed_at is None or (
                    candidate.observed_at is not None and candidate.observed_at > existing.observed_at
                ):
                    existing.observed_at = candidate.observed_at
            return existing

        for index, candidate in enumerate(transcript_vector_ranked, start=1):
            merged = merge(candidate)
            merged.layer_scores["vector_transcript"] = _rrf(index)
        for index, candidate in enumerate(node_vector_ranked, start=1):
            merged = merge(candidate)
            merged.layer_scores["vector_node"] = _rrf(index)
        for index, candidate in enumerate(lexical_ranked, start=1):
            merged = merge(candidate)
            merged.layer_scores["bm25"] = _rrf(index)
        for index, candidate in enumerate(graph_expanded_ranked, start=1):
            merged = merge(candidate)
            merged.layer_scores["graph_expansion"] = _rrf(index)

        for item in combined.values():
            age_days = _age_days(item.observed_at, now=now)
            decay = _recency_decay(age_days, self.config.recency_half_life_days)
            item.layer_scores["recency"] = decay
            fused = (
                self.config.vector_weight
                * (item.layer_scores.get("vector_transcript", 0.0) + item.layer_scores.get("vector_node", 0.0))
                + self.config.bm25_weight * item.layer_scores.get("bm25", 0.0)
                + self.config.graph_weight * item.layer_scores.get("graph_expansion", 0.0)
            )
            recency_multiplier = (1.0 - self.config.recency_weight) + (self.config.recency_weight * decay)
            item.score = fused * recency_multiplier
            raw = {
                "vector_transcript": self.config.vector_weight
                * item.layer_scores.get("vector_transcript", 0.0)
                * recency_multiplier,
                "vector_node": self.config.vector_weight
                * item.layer_scores.get("vector_node", 0.0)
                * recency_multiplier,
                "bm25": self.config.bm25_weight * item.layer_scores.get("bm25", 0.0) * recency_multiplier,
                "graph_expansion": self.config.graph_weight
                * item.layer_scores.get("graph_expansion", 0.0)
                * recency_multiplier,
            }
            total = sum(raw.values()) or 1.0
            item.score_explanation = {k: round(v / total, 4) for k, v in raw.items()}
            item.score_explanation["recency_multiplier"] = round(recency_multiplier, 4)
            item.score_explanation["final_score"] = round(item.score, 4)
            if item.source == "node" and item.turn_pair_id and item.transcript_text:
                item.source = "both"
                item.content = f"{item.transcript_text}\n{item.content}"
        return combined

    def _rerank(self, *, query: str, candidates: list[CandidateMemory], top_k_out: int) -> list[CandidateMemory]:
        if not candidates:
            return []
        if not self.config.rerank_enabled:
            return sorted(candidates, key=lambda item: item.score, reverse=True)[:top_k_out]

        raw = self._invoke_reranker(query=query, candidates=candidates, top_k_out=top_k_out)
        if raw is None:
            return sorted(candidates, key=lambda item: item.score, reverse=True)[:top_k_out]
        try:
            payload = self._parse_reranker_json(raw)
        except Exception:
            return sorted(candidates, key=lambda item: item.score, reverse=True)[:top_k_out]

        by_id = {candidate.candidate_id: candidate for candidate in candidates}
        selected: list[CandidateMemory] = []
        seen: set[str] = set()
        for item in payload.get("top_hits", [])[:top_k_out]:
            candidate_id = str(item.get("candidate_id", "")).strip()
            if not candidate_id or candidate_id in seen or candidate_id not in by_id:
                continue
            candidate = by_id[candidate_id]
            candidate.reasoning_from_reranker = str(item.get("reasoning", "")).strip()
            candidate.score += 1.0 / (len(selected) + 1)
            selected.append(candidate)
            seen.add(candidate_id)
        if not selected:
            return sorted(candidates, key=lambda item: item.score, reverse=True)[:top_k_out]
        for candidate in sorted(candidates, key=lambda item: item.score, reverse=True):
            if len(selected) >= top_k_out:
                break
            if candidate.candidate_id in seen:
                continue
            selected.append(candidate)
            seen.add(candidate.candidate_id)
        return selected[:top_k_out]

    def _invoke_reranker(self, *, query: str, candidates: list[CandidateMemory], top_k_out: int) -> str | None:
        rendered_candidates = [
            {
                "candidate_id": candidate.candidate_id,
                "source": candidate.source,
                "turn_pair_id": candidate.turn_pair_id,
                "node_ids": candidate.node_ids,
                "content": candidate.content,
                "layer_scores": {key: round(float(value), 6) for key, value in candidate.layer_scores.items()},
            }
            for candidate in candidates[: self.config.rerank_top_k_in]
        ]
        prompt = HYBRID_RERANKER_PROMPT.format(
            top_k_out=top_k_out,
            schema_json=json.dumps(HYBRID_RERANKER_SCHEMA),
            query=query,
            candidates_json=json.dumps(rendered_candidates, ensure_ascii=True),
        )
        if self.rerank_callable is not None:
            return self.rerank_callable(prompt, self.config.rerank_model)

        model = self.config.rerank_model.strip()
        if not model:
            return None
        try:
            if model.startswith("gemini") and os.environ.get("GEMINI_API_KEY"):
                return run_gemini_one_shot(
                    prompt=prompt,
                    api_key=os.environ["GEMINI_API_KEY"],
                    model_name=model,
                    timeout_seconds=30.0,
                )
            if os.environ.get("GROQ_API_KEY"):
                return run_groq_one_shot(
                    prompt=prompt,
                    api_key=os.environ["GROQ_API_KEY"],
                    model_name=model,
                    max_tokens=600,
                    timeout_seconds=30.0,
                )
            if model.startswith("ollama:"):
                return run_ollama_one_shot(
                    prompt=prompt,
                    model_name=model.split(":", 1)[1],
                    timeout_seconds=30.0,
                )
        except Exception:
            return None
        return None

    @staticmethod
    def _parse_reranker_json(raw: str) -> dict[str, Any]:
        stripped = raw.strip()
        if stripped.startswith("```"):
            stripped = stripped.strip("`")
            if "\n" in stripped:
                stripped = stripped.split("\n", 1)[1]
            if stripped.endswith("```"):
                stripped = stripped[:-3]
        return json.loads(stripped)

    @staticmethod
    def _summarize_layer(candidates: list[CandidateMemory]) -> list[dict[str, Any]]:
        return [
            {
                "candidate_id": candidate.candidate_id,
                "source": candidate.source,
                "turn_pair_id": candidate.turn_pair_id,
                "node_ids": candidate.node_ids,
                "score": max(candidate.layer_scores.values()) if candidate.layer_scores else 0.0,
            }
            for candidate in candidates[:20]
        ]
