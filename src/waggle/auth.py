from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from cryptography.exceptions import InvalidKey
from cryptography.hazmat.primitives.kdf.argon2 import Argon2id

from waggle.errors import AuthenticationError, AuthorizationError
from waggle.models import ApiKeyRecord

_WRAPPED = "waggle-legacy-sha256-argon2id-v1$"


def _argon2id(salt: bytes) -> Argon2id:
    return Argon2id(salt=salt, length=32, iterations=2, lanes=1, memory_cost=19 * 1024)


def hash_api_key(raw_api_key: str) -> str:
    return _argon2id(secrets.token_bytes(16)).derive_phc_encoded(raw_api_key.encode())


def _wrap_legacy_digest(digest: bytes) -> str:
    # Old opaque tokens had no independent salt. Derive one per token without
    # retaining a fragment of the old fast verifier in the database.
    return _WRAPPED + _argon2id(b"waggle:legacy:" + digest[:16]).derive(digest).hex()


def wrap_legacy_api_key_hash(encoded_digest: str) -> str:
    """Harden old stored digests at upgrade time, including keys that are never used again."""
    digest = base64.b64decode(encoded_digest, altchars=b"-_", validate=True)
    if len(digest) != 32:
        raise ValueError("Invalid legacy API key digest")
    return _wrap_legacy_digest(digest)


def _legacy_api_key_verifier(raw_api_key: str) -> str:
    # Compatibility prehash only. The stored verifier is the output of Argon2id.
    return _wrap_legacy_digest(hashlib.sha256(raw_api_key.encode()).digest())


def verify_api_key(raw_api_key: str, expected_hash: str) -> bool:
    if expected_hash.startswith(_WRAPPED):
        return hmac.compare_digest(_legacy_api_key_verifier(raw_api_key), expected_hash)
    try:
        Argon2id.verify_phc_encoded(raw_api_key.encode(), expected_hash)
    except (ValueError, InvalidKey):
        return False
    return True


def matching_api_key(raw_api_key: str, rows: Iterable[Any]) -> Any:
    """Handle prefix collisions and pre-prefix keys without a KDF per legacy row."""
    legacy = None
    for row in rows:
        stored = row["key_hash"]
        if stored.startswith(_WRAPPED):
            if legacy is None:
                legacy = _legacy_api_key_verifier(raw_api_key)
            if hmac.compare_digest(legacy, stored):
                return row
        elif verify_api_key(raw_api_key, stored):
            return row
    return None


def current_api_key_hash(raw_api_key: str, stored_hash: str) -> str:
    return hash_api_key(raw_api_key) if stored_hash.startswith(_WRAPPED) else stored_hash


VALID_API_KEY_ENVIRONMENTS = {"live", "test", "local"}


def normalize_api_key_environment(environment: str) -> str:
    normalized = environment.strip().lower()
    if normalized not in VALID_API_KEY_ENVIRONMENTS:
        allowed = ", ".join(sorted(VALID_API_KEY_ENVIRONMENTS))
        raise ValueError(f"Unsupported API key environment: {environment!r}. Valid values: {allowed}.")
    return normalized


def generate_api_key(environment: str = "test") -> str:
    normalized_environment = normalize_api_key_environment(environment)
    visible = secrets.token_hex(4)
    secret = secrets.token_urlsafe(24)
    return f"sk_{normalized_environment}_{visible}.{secret}"


def api_key_prefix(raw_api_key: str) -> str:
    raw = raw_api_key.strip()
    if "." in raw:
        return raw.split(".", 1)[0]
    return raw[:16]


@dataclass(slots=True)
class AuthenticatedPrincipal:
    api_key_id: str
    tenant_id: str
    name: str = ""
    scopes: tuple[str, ...] = ()

    def require_scope(self, scope: str) -> None:
        if scope not in self.scopes:
            raise AuthorizationError(f"API key is missing required scope: {scope}")


def principal_from_record(record: ApiKeyRecord | None, raw_api_key: str) -> AuthenticatedPrincipal:
    if record is None or record.status != "active":
        raise AuthenticationError("Invalid API key.")
    if record.expires_at is not None and record.expires_at <= datetime.now(UTC):
        raise AuthenticationError("API key expired.")
    if not verify_api_key(raw_api_key, record.key_hash):
        raise AuthenticationError("Invalid API key.")
    return AuthenticatedPrincipal(
        api_key_id=record.api_key_id,
        tenant_id=record.tenant_id,
        name=record.name,
        scopes=tuple(record.scopes),
    )


def iso_now() -> str:
    return datetime.now(UTC).isoformat()
