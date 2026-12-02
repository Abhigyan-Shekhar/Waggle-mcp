from __future__ import annotations

import base64
import secrets
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import bcrypt
from cryptography.exceptions import InvalidKey
from cryptography.hazmat.primitives.kdf.argon2 import Argon2id
from passlib.handlers.django import django_bcrypt_sha256

from waggle.errors import AuthenticationError, AuthorizationError
from waggle.models import ApiKeyRecord


def hash_api_key(raw_api_key: str) -> str:
    kdf = Argon2id(salt=secrets.token_bytes(16), length=32, iterations=2, lanes=1, memory_cost=19 * 1024)
    return kdf.derive_phc_encoded(raw_api_key.encode())


def new_legacy_salt() -> str:
    return bcrypt.gensalt(rounds=12).decode("ascii")


def wrap_legacy_api_key_hash(encoded_digest: str, salt: str) -> str:
    """Build a standard Django bcrypt_sha256 verifier from an existing SHA-256 digest."""
    try:
        digest = base64.b64decode(encoded_digest, altchars=b"-_", validate=True)
    except ValueError:
        digest = b""
    if len(digest) != 32:
        # A malformed historical record cannot represent a usable key.
        return "invalid-legacy-verifier"
    checksum = bcrypt.hashpw(digest.hex().encode("ascii"), salt.encode("ascii"))
    return "bcrypt_sha256$" + checksum.decode("ascii")


def legacy_public_prefix(encoded_digest: str, prefix: str | None) -> str:
    # Early releases used a fragment of the fast verifier as a display prefix.
    return "" if not prefix or prefix == encoded_digest[:16] else prefix


def prefixless_api_key_hash(raw_api_key: str, template: str) -> str:
    # Only the grandfathered keys without a public selector share a per-store
    # salt. One bcrypt and an indexed equality lookup cover that entire cohort.
    parsed = django_bcrypt_sha256.from_string(template)
    return django_bcrypt_sha256.using(ident=parsed.ident, rounds=parsed.rounds, salt=parsed.salt).hash(raw_api_key)


def verify_api_key(raw_api_key: str, expected_hash: str) -> bool:
    try:
        if django_bcrypt_sha256.identify(expected_hash):
            return django_bcrypt_sha256.verify(raw_api_key, expected_hash)
        Argon2id.verify_phc_encoded(raw_api_key.encode(), expected_hash)
    except (ValueError, InvalidKey):
        return False
    return True


def matching_api_key(raw_api_key: str, rows: Iterable[Any]) -> Any:
    return next((row for row in rows if verify_api_key(raw_api_key, row["key_hash"])), None)


def current_api_key_credentials(raw_api_key: str, stored_hash: str, prefix: str) -> tuple[str, str]:
    if django_bcrypt_sha256.identify(stored_hash):
        # Structured tokens can regain their public prefix after the first login.
        if not prefix and raw_api_key.startswith("sk_") and "." in raw_api_key:
            prefix = api_key_prefix(raw_api_key)
        if prefix:
            return hash_api_key(raw_api_key), prefix
    return stored_hash, prefix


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
