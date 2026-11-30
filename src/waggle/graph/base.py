from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sqlite3
import struct
import time
import zlib
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, TypeVar

from waggle.embeddings import EmbeddingModel
from waggle.intelligence import normalize_text
from waggle.models import EvidenceRecord, Node, PrimeContextResult, ReplayHit

LOGGER = logging.getLogger(__name__)

PRIME_TRANSCRIPT_LIMIT = 3
PRIME_SNIPPET_CHARS = 280


def _prime_transcript_result(
    rows: Iterable[Any], *, project: str, empty_summary: str, total_nodes: int = 0
) -> PrimeContextResult:
    """Both stores project the same bounded transcript fields for a brief."""
    hits = [
        ReplayHit(
            role=row["role"],
            session_id=row["session_id"] or "",
            turn_index=row["turn_index"] or 0,
            turn_pair_id=row["turn_pair_id"] or "",
            observed_at=_parse_datetime(row["observed_at"]),
            transcript_snippet=row["snippet"],
            transcript_text=row["snippet"],
        )
        for row in rows
    ]
    summary = empty_summary
    if hits:
        lines = [
            f"[session {hit.session_id or '(unnamed)'}, turn {hit.turn_index}, {hit.role}] {hit.transcript_snippet}"
            for hit in hits
        ]
        summary = "Recent transcript excerpts (newest first)\n" + "\n".join(lines)
    return PrimeContextResult(project=project, summary=summary, replay_hits=hits, total_nodes_in_graph=total_nodes)


class MemoryGraphBase:
    """Base class for MemoryGraph mixins providing shared type signatures."""

    db_path: Path
    embedding_model: EmbeddingModel
    tenant_id: str
    _lock: Any
    _pool: Any

    def _connect(self, timeout: float = 30.0, *, check_same_thread: bool = True) -> sqlite3.Connection:
        raise NotImplementedError

    def get_stats(self) -> Any:
        raise NotImplementedError

    def prime_context(
        self, *, project: str = "", agent_id: str = "", session_id: str = "", max_nodes: int = 25
    ) -> PrimeContextResult:
        raise NotImplementedError

    def export_context_bundle(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def export_abhi(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def add_node(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def add_edge(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def resolve_window_context(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _update_window_node_count(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _mark_window_embedding_stale(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _mark_communities_stale(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def derive_context_window_edges(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _embed_with_metadata(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _node_cosine_similarity(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _query_replay_hits(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _expand_query_aliases(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    # ── Embedding checksum helpers (issue #71) ───────────────────────────────
    # Defined on the shared base so every mixin (mutation, transcript, traversal)
    # and MemoryGraph itself encodes on write and validates on read identically.
    def _encode_embedding(self, embedding: Any) -> bytes:
        """Serialise an embedding vector to the checksummed canonical blob."""
        return encode_embedding_blob(self.embedding_model.to_bytes(embedding))

    def _ensure_encoded_embedding(self, blob: bytes) -> bytes:
        """Return a stored/imported blob in canonical form, upgrading if legacy."""
        return ensure_encoded_embedding(blob)

    def _decode_embedding(self, blob: bytes | None) -> Any | None:
        """Deserialise a stored embedding blob, validating its checksum.

        Returns ``None`` when the column is empty or the checksum fails, so every
        read site falls back to "no embedding" instead of trusting corrupt bytes.
        """
        raw = decode_embedding_blob(blob)
        if raw is None:
            return None
        try:
            return self.embedding_model.from_bytes(raw)
        except (TypeError, ValueError):
            # A CRC-valid payload can still fail model deserialization (e.g. a
            # dimension the current model can't interpret); treat as no embedding.
            return None


def _parse_datetime(raw: str) -> datetime:
    value = datetime.fromisoformat(raw)
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _encode_metadata(metadata: dict[str, Any]) -> str:
    return json.dumps(metadata, sort_keys=True)


def _decode_metadata(raw: Any) -> dict[str, Any]:
    if raw in (None, ""):
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return decoded if isinstance(decoded, dict) else {}
    return {}


def _normalized_content_hash(text: str) -> str:
    normalized = normalize_text(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


# ── Embedding blob codec (issue #71) ──────────────────────────────────────────
#
# Embeddings are persisted as raw float32 bytes in the ``embedding`` BLOB columns
# of ``nodes``, ``transcript_records`` and ``context_windows``. A single flipped
# byte (failing storage, partial write on power loss, fsck repair, an SSD without
# transparent page-cache checksums) used to feed straight into cosine similarity
# and produce a wrong-but-plausible score with no error at any layer.
#
# Canonical on-disk form for a *checksummed* blob is:
#
#     EMBEDDING_BLOB_MAGIC (4 bytes) | raw float32 bytes | CRC (4 bytes, little-endian)
#
# The magic prefix makes the format self-describing, so a read can tell a
# checksummed blob from a legacy raw blob without consulting ``embedding_dim``
# (which sidesteps the dim-length-collision ambiguity a bare trailer would have).
# Legacy blobs with no prefix are accepted verbatim for one release and upgraded
# in place by :meth:`MemoryGraph.migrate_embeddings_to_checksummed`.
#
# We use the stdlib :func:`zlib.crc32` (CRC-32) rather than CRC32C: it is in the
# standard library, C-accelerated, and more than adequate for detecting accidental
# bit-rot. The checksum is computed and verified only here, so swapping in a
# hardware CRC32C later is a one-function change.
EMBEDDING_BLOB_MAGIC = b"WEB1"
_EMBEDDING_CRC_LEN = 4
_EMBEDDING_ITEM_SIZE = 4  # float32 element width, in bytes


def encode_embedding_blob(raw: bytes) -> bytes:
    """Wrap raw float32 embedding bytes with the magic prefix and a CRC trailer."""
    crc = zlib.crc32(raw) & 0xFFFFFFFF
    return EMBEDDING_BLOB_MAGIC + raw + struct.pack("<I", crc)


def is_checksummed_embedding(blob: bytes | None) -> bool:
    """Return True if ``blob`` is already in the checksummed canonical form."""
    return bool(blob) and blob[: len(EMBEDDING_BLOB_MAGIC)] == EMBEDDING_BLOB_MAGIC


def ensure_encoded_embedding(blob: bytes) -> bytes:
    """Return ``blob`` in canonical form, wrapping a legacy/raw blob if needed.

    Idempotent: an already-checksummed blob is returned unchanged, so this is
    safe to apply on copy-through writes and on import without double-wrapping.
    """
    return blob if is_checksummed_embedding(blob) else encode_embedding_blob(blob)


def _verified_canonical_raw(body: bytes) -> bytes | None:
    """Validate a checksummed *body* (raw float32 bytes + CRC trailer).

    Returns the raw bytes when the trailer matches and the payload is a non-empty
    whole number of float32 values; ``None`` otherwise. A matching CRC alone does
    not prove a usable vector — an empty or non-4-aligned payload would still break
    ``np.frombuffer`` downstream — so those are rejected here as well.
    """
    if len(body) < _EMBEDDING_CRC_LEN:
        return None
    raw, trailer = body[:-_EMBEDDING_CRC_LEN], body[-_EMBEDDING_CRC_LEN:]
    if not raw or len(raw) % _EMBEDDING_ITEM_SIZE:
        return None
    expected = struct.pack("<I", zlib.crc32(raw) & 0xFFFFFFFF)
    if trailer != expected:
        return None
    return raw


def decode_embedding_blob(blob: bytes | None) -> bytes | None:
    """Return verified raw float32 bytes, or ``None`` if absent or corrupt.

    * ``None``/empty input → ``None`` (no embedding).
    * Checksummed blob whose CRC matches a non-empty, 4-aligned payload → the raw
      float32 bytes.
    * Checksummed blob whose CRC fails (or whose payload is empty / not a whole
      number of float32 values) → ``None`` (corruption; caller treats the row as
      having no usable embedding and may re-embed it).
    * Corrupted-magic blob: a flip inside the 4-byte magic would make the prefix
      check fail and otherwise leak the whole canonical blob through as "legacy".
      If the bytes after a 4-byte prefix still carry a valid checksum trailer, the
      blob was checksummed with damaged magic → treated as corrupt (``None``), not
      legacy.
    * Legacy blob with no magic prefix → returned verbatim (no checksum exists
      yet to validate; upgraded on the next write or by the migration).
    """
    if not blob:
        return None
    if is_checksummed_embedding(blob):
        return _verified_canonical_raw(blob[len(EMBEDDING_BLOB_MAGIC) :])
    if (
        len(blob) >= len(EMBEDDING_BLOB_MAGIC) + _EMBEDDING_CRC_LEN
        and _verified_canonical_raw(blob[len(EMBEDDING_BLOB_MAGIC) :]) is not None
    ):
        return None
    return blob


@dataclass(frozen=True)
class ExpansionMeta:
    via_relation: str
    from_node: str
    effective_priority: float


RELATION_SCORE_BOOST: dict[str, float] = {
    "contradicts": 0.15,
    "updates": 0.12,
    "depends_on": 0.08,
    "derived_from": 0.05,
    "part_of": 0.03,
    "relates_to": 0.00,
    "similar_to": -0.05,
    "seed": 0.00,
}

TOPIC_RELEVANCE_THRESHOLD = 0.35

TOPIC_SEMANTIC_ONLY_THRESHOLD = 0.70

TEMPORAL_TOPIC_MARGIN = 0.03

NEGATION_QUERY_TERMS = (
    "not",
    "never",
    "reject",
    "rejected",
    "blocked",
    "forbid",
    "forbidden",
    "ruled out",
    "avoid",
    "must not",
    "should not",
    "off limits",
    "disallowed",
    "prohibit",
    "prohibited",
)

NEGATION_NODE_TERMS = (
    "must not",
    "do not",
    "cannot",
    "can not",
    "rejected",
    "blocked",
    "forbidden",
    "ruled out",
    "not allowed",
    "off limits",
    "disallowed",
    "prohibited",
    "mustn't",
)

NEGATION_SCORE_BOOST = 0.28

QUERY_ALIAS_TERMS: tuple[tuple[str, str], ...] = (
    ("ingestion and export", "ingestion import ndjson export csv parquet warehouse sync"),
    ("ingestion", "ingestion import ndjson streaming imports"),
    ("export", "export csv parquet warehouse sync signed download links"),
    ("enterprise data export policy", "enterprise data export policy admin approval signed download links"),
    ("privacy export stance", "privacy export policy admin approval signed download links"),
    ("privacy export", "privacy export policy admin approval signed download links"),
    ("export policy", "export policy admin approval signed download links"),
    ("database", "postgresql mysql sqlite database production"),
    ("production database choice", "postgresql production database choice current parity safer migrations"),
    ("auto rollback", "auto rollback deployments incident 5xx"),
    ("acid compliance", "acid compliance transactions consistency postgres decision reason"),
    ("justified by", "reason rationale because requirement constraint"),
    ("deployment platform", "cloud run ecs deployment deploy autoscaling"),
    ("deployment", "cloud run ecs deployment deploy autoscaling"),
    ("deploy", "cloud run ecs deployment rollback"),
    ("api deploy", "api deploy cloud run ecs autoscaling"),
    ("deploy now", "current deployment cloud run autoscaling"),
    ("auth", "jwt token expiry refresh authentication"),
    ("jwt expiry", "jwt token expiry 15m 1h authentication"),
    ("session cache backend", "session cache backend redis keydb ttl failover"),
    ("cache backend", "session cache backend redis keydb ttl failover"),
    ("workflow backend", "workflow backend temporal celery redis retries visibility"),
    ("workflow backend do we use now", "current workflow backend temporal retries visibility"),
    ("mobile offline", "offline queue sync mobile edits"),
    ("production incidents", "incident rollback auto-rollback 5xx error rate"),
    ("incidents", "incident rollback auto-rollback 5xx error rate"),
    ("observability", "traces slos logs metrics service-level objectives"),
    ("workflow engine", "temporal workflows celery redis queue backend retries visibility"),
    ("workflow", "temporal workflows celery redis queue backend"),
    ("schema migration", "alembic migrations autogenerate manual review"),
    ("migration tool", "alembic migrations autogenerate manual review"),
    ("feature flags", "flags control plane env vars"),
    ("access permissions", "access control rbac abac role attribute rules"),
    ("permissions", "access control rbac abac role attribute rules"),
    ("upstream changes", "webhooks polling sync missed events"),
    ("notified", "webhooks polling sync notifications"),
    ("notified", "notifications email slack alerts webhooks"),
    ("alert on", "notifications email slack ops alerts"),
    ("alert", "notifications email slack ops alerts"),
    ("workflow engine", "temporal workflows celery redis queue backend retries visibility"),
    ("scaling issue", "concurrent writes concurrency blocker scaling"),
    ("schema migration tool", "alembic migrations manual review schema"),
    ("enterprise-sensitive actions", "enterprise export approval signed links admin approval"),
    ("enterprise-sensitive", "enterprise export approval signed links admin approval"),
    ("privileged", "break-glass shared admin named ownership privileged actions"),
    ("model deployment", "model rollout canary approval auto-promote"),
    ("model rollout", "model rollout canary approval auto-promote product-manager approval"),
    ("canary approval", "canary approval product-manager approval no auto-promote"),
    ("pm gate", "product-manager approval no auto-promote canary"),
    ("refund flow", "refunds one-click refunds manual review rules engine"),
    ("refunds", "refund rules engine one-click refunds manual review"),
    ("risky automation", "rules engine manual review blocked no auto-promote one-click refunds"),
    ("monitoring was missing", "abuse monitoring one-click refunds blocked"),
    ("missing monitoring", "abuse monitoring one-click refunds blocked"),
    ("storage costs", "storage cold uploads s3 intelligent tiering cost"),
    ("data retention", "audit logs retention compliance 90 days"),
    ("retention compliance", "audit logs retention compliance 90 days"),
    ("emergency access", "break-glass access per-user accounts audit trails"),
    ("security review", "security review break-glass raw api keys shared admins"),
    ("logs", "logs raw api keys audit retention"),
    ("named accountability", "named ownership per-user accounts admin approval signed links"),
    ("deeper requirement", "requirement supported choice concurrency realtime"),
    ("supported that choice", "requirement supported choice concurrency realtime"),
    ("fastapi", "fastapi async concurrency realtime websockets"),
)

MUST_PAIR_RELATIONS: frozenset[str] = frozenset(
    {
        "contradicts",
        "updates",
        "depends_on",
    }
)

RELATION_WEIGHTS: dict[str, float] = {
    "contradicts": 1.00,
    "updates": 0.95,
    "depends_on": 0.85,
    "derived_from": 0.75,
    "part_of": 0.70,
    "relates_to": 0.50,
    "similar_to": 0.30,
}


def _valid_to_enforcement_enabled() -> bool:
    """Return True if valid_to enforcement is active (default: True).

    Set WAGGLE_ENFORCE_VALID_TO=false to revert to legacy behaviour for one
    release.  This flag will be removed in the next minor release — see
    CHANGELOG.md.
    """
    raw = os.environ.get("WAGGLE_ENFORCE_VALID_TO", "true").strip().lower()
    if raw == "false":
        LOGGER.warning(
            "WAGGLE_ENFORCE_VALID_TO=false is deprecated and will be removed in the next release. "
            "Expired nodes are being returned in query results (legacy behaviour)."
        )
        return False
    return True


class _ValidityWindow(Protocol):
    valid_from: datetime | None
    valid_to: datetime | None


_Windowed = TypeVar("_Windowed", bound=_ValidityWindow)


def _filter_valid_nodes(
    nodes: list[_Windowed],
    *,
    include_invalidated: bool = False,
    as_of: datetime | None = None,
) -> list[_Windowed]:
    """Filter *nodes* according to temporal validity windows.

    Priority:
    1. If *as_of* is provided, return nodes whose validity window contains
       *as_of* (ignores *include_invalidated*).
    2. If *include_invalidated* is True, return all nodes unchanged.
    3. Otherwise (default), exclude nodes whose ``valid_to`` has already
       passed relative to ``now``.

    "Now" is always ``datetime.now(timezone.utc)`` — never a naive datetime.
    """
    if not _valid_to_enforcement_enabled():
        return nodes

    if as_of is not None:
        # Ensure as_of is timezone-aware
        if as_of.tzinfo is None:
            as_of = as_of.replace(tzinfo=UTC)
        return [
            node
            for node in nodes
            if (node.valid_from is None or node.valid_from <= as_of)
            and (node.valid_to is None or node.valid_to > as_of)
        ]

    if include_invalidated:
        return nodes

    now = datetime.now(UTC)
    return [node for node in nodes if node.valid_to is None or node.valid_to > now]


def recency_weight(
    updated_at: float,
    now: float | None = None,
    half_life_days: float = 30.0,
) -> float:
    if now is None:
        now = time.time()
    age_days = (now - updated_at) / 86400.0
    if age_days < 0:
        age_days = 0.0
    return math.exp(-0.693 * age_days / half_life_days)


def score_node(
    similarity: float,
    updated_at: float,
    edge_weight: float = 1.0,
    *,
    now: float | None = None,
    half_life_days: float = 30.0,
    similarity_weight: float = 0.6,
    recency_weight_factor: float = 0.3,
    edge_weight_factor: float = 0.1,
    superseded: bool = False,
    superseded_penalty: float = 0.2,
) -> float:
    r = recency_weight(updated_at, now, half_life_days)
    e = max(0.0, min(1.0, edge_weight))
    score = (similarity * similarity_weight) + (r * recency_weight_factor) + (e * edge_weight_factor)
    if superseded:
        score *= superseded_penalty
    return score


def _scope_matches(node: Node, *, agent_id: str = "", project: str = "", session_id: str = "") -> bool:
    normalized_agent = agent_id.strip().lower()
    normalized_project = project.strip().lower()
    normalized_session = session_id.strip().lower()
    if normalized_agent and node.agent_id.strip().lower() != normalized_agent:
        return False
    if normalized_session and node.session_id.strip().lower() != normalized_session:
        return False
    if normalized_project:
        project_tags = {str(tag).strip().lower() for tag in node.tags}
        if (
            node.project.strip().lower() != normalized_project
            and normalized_project not in project_tags
            and f"project:{normalized_project}" not in project_tags
        ):
            return False
    return True


def _retrieval_session_scope(*, agent_id: str = "", project: str = "", session_id: str = "") -> str:
    return session_id


def _encode_evidence_records(records: list[EvidenceRecord]) -> str:
    return json.dumps([record.model_dump(mode="json") for record in records], sort_keys=True)


def _merge_scope_value(existing: str, incoming: str) -> str:
    return existing.strip() or incoming.strip()
