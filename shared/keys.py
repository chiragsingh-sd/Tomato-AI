import hashlib
import secrets

KEY_PREFIX_TAG = "tmt_"
KEY_PREFIX_DISPLAY_LEN = 12


def generate_api_key() -> tuple[str, str, str]:
    """Return (raw_key, key_prefix, key_hash). Only prefix and hash are persisted."""
    raw_key = f"{KEY_PREFIX_TAG}{secrets.token_urlsafe(32)}"
    return raw_key, raw_key[:KEY_PREFIX_DISPLAY_LEN], hash_api_key(raw_key)


def hash_api_key(raw_key: str) -> str:
    """Return the SHA-256 hex digest of an API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
