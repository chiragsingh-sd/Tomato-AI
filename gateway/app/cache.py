"""Team-scoped exact + semantic (pgvector) response cache for non-streaming completions.

All cache lookups/stores fail open on unexpected errors so a cache blip never
breaks chat completions. Prompt text and cached payloads are never logged.
"""

from abc import ABC, abstractmethod
import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import re
from typing import Any

import httpx

from app.routing import Candidate

logger = logging.getLogger("gateway.cache")

EXPECTED_EMBEDDING_DIM = 768
MAX_PGVECTOR_HNSW_DIM = 2000
_ALLOWED_BYPASS_TOKENS = frozenset({"no-cache", "no-store"})
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ENTITY_TOKEN_RE = re.compile(r"\b[a-z0-9_-]*\d[a-z0-9_-]*\b")
_SCOPE_PARAM_KEYS = (
    "temperature",
    "max_tokens",
    "max_completion_tokens",
    "top_p",
    "stop",
    "response_format",
    "seed",
    "reasoning_effort",
    "frequency_penalty",
    "presence_penalty",
)


@dataclass(frozen=True)
class CacheHit:
    status: str  # "HIT" | "HIT_SEMANTIC"
    response_body: dict[str, Any]
    provider: str
    model_id: str


class EmbeddingProvider(ABC):
    """Pluggable embedding interface so real embedding models can drop in cleanly."""

    embedder_id: str
    dim: int

    @abstractmethod
    async def aembed(self, text: str) -> list[float] | None:
        """Return an L2-normalized embedding vector, or None for zero-norm/failed input."""

    async def aclose(self) -> None:
        return None


class LocalHashEmbedder(EmbeddingProvider):
    """Deterministic pure-stdlib signed hashing embedder (tokens + bigrams + char 3-grams)."""

    def __init__(self, dim: int = EXPECTED_EMBEDDING_DIM) -> None:
        if dim < 1 or dim > MAX_PGVECTOR_HNSW_DIM:
            raise ValueError(f"EMBEDDING_DIM must be between 1 and {MAX_PGVECTOR_HNSW_DIM}, got {dim}")
        self.dim = dim
        self.embedder_id = f"local_hash_v1:{dim}"

    def _add_feature(self, vec: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "big")
        bucket = h % self.dim
        sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    def embed(self, text: str) -> list[float] | None:
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return None
        vec = [0.0] * self.dim
        for tok in tokens:
            self._add_feature(vec, f"w:{tok}", 2.0)
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    self._add_feature(vec, f"c:{tok[i:i+3]}", 0.5)
        for i in range(len(tokens) - 1):
            self._add_feature(vec, f"b:{tokens[i]}_{tokens[i+1]}", 1.0)

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return None
        return [v / norm for v in vec]

    async def aembed(self, text: str) -> list[float] | None:
        return self.embed(text)


class GeminiEmbedder(EmbeddingProvider):
    """Google Gemini embedContent client with strict x-goog-api-key auth and L2 normalization."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        dim: int = EXPECTED_EMBEDDING_DIM,
        base_url: str = "https://generativelanguage.googleapis.com",
        timeout_ms: int = 3000,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        clean_key = (api_key or "").strip()
        if not clean_key:
            raise ValueError("GEMINI_API_KEY must be set when EMBEDDING_PROVIDER=gemini.")
        clean_model = (model or "").strip()
        if not clean_model:
            raise ValueError("EMBEDDING_MODEL must be non-empty when EMBEDDING_PROVIDER=gemini.")
        if dim < 1 or dim > MAX_PGVECTOR_HNSW_DIM:
            raise ValueError(f"EMBEDDING_DIM must be between 1 and {MAX_PGVECTOR_HNSW_DIM}, got {dim}")
        if timeout_ms < 1:
            raise ValueError(f"EMBEDDING_TIMEOUT_MS must be >= 1, got {timeout_ms}")
        clean_base = (base_url or "").strip().rstrip("/")
        if not clean_base:
            raise ValueError("EMBEDDING_BASE_URL must be non-empty.")

        self._api_key = clean_key
        self._model = clean_model
        self.dim = dim
        self.embedder_id = f"gemini:{clean_model}:{dim}"
        self._endpoint = f"{clean_base}/v1beta/models/{clean_model}:embedContent"
        self._timeout_s = timeout_ms / 1000.0
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=self._timeout_s)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _validate_and_normalize(self, raw_values: Any) -> list[float] | None:
        if not isinstance(raw_values, list) or len(raw_values) != self.dim:
            logger.warning(
                "cache.gemini_embed_invalid_dim expected=%s got=%s",
                self.dim,
                len(raw_values) if isinstance(raw_values, list) else type(raw_values).__name__,
            )
            return None
        vec: list[float] = []
        for item in raw_values:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                logger.warning("cache.gemini_embed_non_numeric")
                return None
            val = float(item)
            if not math.isfinite(val):
                logger.warning("cache.gemini_embed_non_finite")
                return None
            vec.append(val)
        norm = math.sqrt(sum(v * v for v in vec))
        if norm <= 1e-12:
            logger.warning("cache.gemini_embed_zero_norm")
            return None
        return [v / norm for v in vec]

    async def aembed(self, text: str) -> list[float] | None:
        if not text or not text.strip():
            return None
        payload = {
            "model": f"models/{self._model}",
            "content": {"parts": [{"text": text}]},
            "taskType": "SEMANTIC_SIMILARITY",
            "outputDimensionality": self.dim,
        }
        try:
            resp = await self._client.post(
                self._endpoint,
                headers={"x-goog-api-key": self._api_key, "Content-Type": "application/json"},
                json=payload,
                timeout=self._timeout_s,
            )
            if resp.status_code != 200:
                logger.warning("cache.gemini_embed_http_error status=%s", resp.status_code)
                return None
            data = resp.json()
        except Exception as exc:
            logger.warning("cache.gemini_embed_failed exc=%s", type(exc).__name__)
            return None

        if not isinstance(data, dict):
            logger.warning("cache.gemini_embed_invalid_body")
            return None
        emb_obj = data.get("embedding")
        if not isinstance(emb_obj, dict):
            logger.warning("cache.gemini_embed_missing_embedding")
            return None
        return self._validate_and_normalize(emb_obj.get("values"))


def build_embedder(
    *,
    provider: str,
    model: str,
    dim: int,
    timeout_ms: int,
    base_url: str,
    gemini_api_key: str,
) -> EmbeddingProvider:
    if dim < 1 or dim > MAX_PGVECTOR_HNSW_DIM:
        raise ValueError(f"EMBEDDING_DIM must be between 1 and {MAX_PGVECTOR_HNSW_DIM}, got {dim}")
    if dim != EXPECTED_EMBEDDING_DIM:
        raise ValueError(
            f"EMBEDDING_DIM={dim} does not match response_cache.embedding schema vector({EXPECTED_EMBEDDING_DIM})."
        )
    normalized = (provider or "").strip().lower()
    if normalized == "local_hash":
        return LocalHashEmbedder(dim=dim)
    if normalized == "gemini":
        return GeminiEmbedder(
            api_key=gemini_api_key,
            model=model,
            dim=dim,
            base_url=base_url,
            timeout_ms=timeout_ms,
        )
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER '{provider}'; expected 'local_hash' or 'gemini'.")


def format_pgvector(vec: Sequence[float]) -> str:
    return "[" + ",".join(f"{v:.8f}" for v in vec) + "]"


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        return " ".join(parts)
    if content is None:
        return ""
    return _canonical_json(content)


def normalize_messages_text(messages: Any) -> str:
    """Canonical text across ALL message roles (including system)."""
    if not isinstance(messages, list):
        return ""
    lines: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "")).strip().lower()
        text = _extract_message_text(msg.get("content")).strip()
        lines.append(f"{role}: {text}")
    return "\n".join(lines)


def parse_cache_bypass(
    tomato_header: str | None,
    std_cache_control: str | None,
) -> bool:
    """Strictly validate X-Tomato-Cache-Control and honor standard Cache-Control bypass tokens."""
    bypass = False
    if tomato_header is not None and tomato_header.strip() != "":
        tokens = [t.strip().lower() for t in tomato_header.split(",") if t.strip()]
        if not tokens:
            raise ValueError("X-Tomato-Cache-Control must be 'no-cache' or 'no-store'.")
        for tok in tokens:
            if tok not in _ALLOWED_BYPASS_TOKENS:
                raise ValueError(
                    "X-Tomato-Cache-Control must contain only 'no-cache' or 'no-store'."
                )
        bypass = True

    if std_cache_control:
        std_tokens = {t.strip().lower() for t in std_cache_control.split(",") if t.strip()}
        if std_tokens & _ALLOWED_BYPASS_TOKENS:
            bypass = True

    return bypass


def is_cache_eligible(
    payload: dict[str, Any],
    is_stream: bool,
    allow_mock_headers: bool,
    passthrough_headers: dict[str, str],
) -> bool:
    if is_stream:
        return False
    if allow_mock_headers and any(k.lower() == "x-mock-fail-map" for k in passthrough_headers):
        return False
    if payload.get("tools"):
        return False
    if payload.get("tool_choice") is not None:
        return False
    n_val = payload.get("n")
    if n_val is not None:
        if isinstance(n_val, bool) or not isinstance(n_val, int) or n_val != 1:
            return False
    temp = payload.get("temperature")
    if temp is not None:
        if isinstance(temp, bool) or not isinstance(temp, (int, float)) or temp > 0:
            return False
    return True


def has_tool_calls(response_body: dict[str, Any]) -> bool:
    choices = response_body.get("choices")
    if not isinstance(choices, list):
        return False
    for ch in choices:
        if isinstance(ch, dict):
            msg = ch.get("message")
            if isinstance(msg, dict) and msg.get("tool_calls"):
                return True
    return False


def is_cacheable_response(response_body: Any) -> bool:
    """Only cache complete, non-empty, finish_reason='stop' responses without tool calls."""
    if not isinstance(response_body, dict) or has_tool_calls(response_body):
        return False
    choices = response_body.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    ch0 = choices[0]
    if not isinstance(ch0, dict) or ch0.get("finish_reason") != "stop":
        return False
    msg = ch0.get("message")
    if not isinstance(msg, dict):
        return False
    content = msg.get("content")
    return isinstance(content, str) and bool(content.strip())


def extract_entity_tokens(messages: Any) -> list[str]:
    """Extract sorted unique alphanumeric/numeric IDs (e.g. ORD-1001) so changed IDs never semantic-hit."""
    text = normalize_messages_text(messages).lower()
    if not text:
        return []
    return sorted(set(_ENTITY_TOKEN_RE.findall(text)))


def compute_scope_hash(
    requested_model: str,
    candidates: Sequence[Candidate],
    payload: dict[str, Any],
    *,
    prompt_scope: tuple[str, int, str] | None = None,
) -> str:
    """Hash resolved candidate chain + request model + generation parameters + optional prompt + entity IDs."""
    scope_obj: dict[str, Any] = {
        "candidates": [[c.provider.name, c.model] for c in candidates],
        "requested_model": requested_model,
    }
    for key in _SCOPE_PARAM_KEYS:
        if key in payload and payload[key] is not None:
            scope_obj[key] = payload[key]
    entities = extract_entity_tokens(payload.get("messages"))
    if entities:
        scope_obj["entities"] = entities
    if prompt_scope is not None:
        p_name, p_ver, p_rendered = prompt_scope
        scope_obj["prompt"] = [
            p_name,
            p_ver,
            hashlib.sha256(p_rendered.encode("utf-8")).hexdigest(),
        ]
    return hashlib.sha256(_canonical_json(scope_obj).encode("utf-8")).hexdigest()


def compute_cache_key(team_id: int, scope_hash: str, messages: Any) -> str:
    canonical_messages = _canonical_json(messages if isinstance(messages, list) else [])
    raw = _canonical_json([team_id, scope_hash, canonical_messages])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ResponseCache:
    """Postgres + pgvector exact and semantic response cache (fail-open)."""

    def __init__(
        self,
        db_pool: Any,
        embedder: EmbeddingProvider | None = None,
        ttl_seconds: int = 3600,
        similarity_threshold: float = 0.95,
        embed_timeout_ms: int = 1000,
    ) -> None:
        self._db_pool = db_pool
        self._embedder = embedder or LocalHashEmbedder(dim=EXPECTED_EMBEDDING_DIM)
        self._ttl_seconds = max(1, int(ttl_seconds))
        self._similarity_threshold = float(similarity_threshold)
        self._embed_timeout_s = max(0.05, int(embed_timeout_ms) / 1000.0)

    @property
    def embedder_id(self) -> str:
        return self._embedder.embedder_id

    async def lookup(
        self,
        team_id: int,
        scope_hash: str,
        cache_key: str,
        messages: Any,
    ) -> CacheHit | None:
        try:
            async with self._db_pool.acquire() as conn:
                exact_row = await conn.fetchrow(
                    """
                    SELECT id, response_body, provider, model_id
                    FROM response_cache
                    WHERE team_id = $1
                      AND scope_hash = $2
                      AND embedder_id = $3
                      AND cache_key = $4
                      AND expires_at > NOW()
                    """,
                    team_id,
                    scope_hash,
                    self._embedder.embedder_id,
                    cache_key,
                )
                if exact_row is not None:
                    await conn.execute(
                        "UPDATE response_cache SET hit_count = hit_count + 1 WHERE id = $1",
                        exact_row["id"],
                    )
                    body = exact_row["response_body"]
                    if isinstance(body, str):
                        body = json.loads(body)
                    return CacheHit(
                        status="HIT",
                        response_body=body,
                        provider=str(exact_row["provider"]),
                        model_id=str(exact_row["model_id"]),
                    )

                vec = await asyncio.wait_for(
                    self._embedder.aembed(normalize_messages_text(messages)),
                    timeout=self._embed_timeout_s,
                )
                if vec is None:
                    return None
                vec_str = format_pgvector(vec)

                sem_row = await conn.fetchrow(
                    """
                    SELECT id, response_body, provider, model_id,
                           (1 - (embedding <=> $4::vector)) AS similarity
                    FROM response_cache
                    WHERE team_id = $1
                      AND scope_hash = $2
                      AND embedder_id = $3
                      AND expires_at > NOW()
                      AND embedding IS NOT NULL
                    ORDER BY embedding <=> $4::vector ASC
                    LIMIT 1
                    """,
                    team_id,
                    scope_hash,
                    self._embedder.embedder_id,
                    vec_str,
                )
                if sem_row is not None and float(sem_row["similarity"]) >= self._similarity_threshold:
                    await conn.execute(
                        "UPDATE response_cache SET hit_count = hit_count + 1 WHERE id = $1",
                        sem_row["id"],
                    )
                    body = sem_row["response_body"]
                    if isinstance(body, str):
                        body = json.loads(body)
                    return CacheHit(
                        status="HIT_SEMANTIC",
                        response_body=body,
                        provider=str(sem_row["provider"]),
                        model_id=str(sem_row["model_id"]),
                    )
                return None
        except Exception:
            logger.warning("cache.lookup_failed team_id=%s failing open", team_id, exc_info=True)
            return None

    async def store(
        self,
        team_id: int,
        scope_hash: str,
        cache_key: str,
        messages: Any,
        response_body: Any,
        provider: str,
        model_id: str,
        prompt_tokens: int,
        billable_output_tokens: int,
    ) -> None:
        if not is_cacheable_response(response_body):
            return
        try:
            vec = await asyncio.wait_for(
                self._embedder.aembed(normalize_messages_text(messages)),
                timeout=self._embed_timeout_s,
            )
            vec_str = format_pgvector(vec) if vec is not None else None
            body_json = json.dumps(response_body)
            async with self._db_pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO response_cache (
                        team_id,
                        scope_hash,
                        embedder_id,
                        cache_key,
                        embedding,
                        response_body,
                        provider,
                        model_id,
                        prompt_tokens,
                        billable_output_tokens,
                        expires_at,
                        hit_count,
                        created_at
                    )
                    VALUES (
                        $1, $2, $3, $4, $5::vector, $6::jsonb, $7, $8, $9, $10,
                        NOW() + ($11 * INTERVAL '1 second'),
                        0,
                        NOW()
                    )
                    ON CONFLICT (team_id, cache_key) DO UPDATE SET
                        scope_hash             = EXCLUDED.scope_hash,
                        embedder_id            = EXCLUDED.embedder_id,
                        embedding              = EXCLUDED.embedding,
                        response_body          = EXCLUDED.response_body,
                        provider               = EXCLUDED.provider,
                        model_id               = EXCLUDED.model_id,
                        prompt_tokens          = EXCLUDED.prompt_tokens,
                        billable_output_tokens = EXCLUDED.billable_output_tokens,
                        expires_at             = EXCLUDED.expires_at,
                        hit_count              = 0,
                        created_at             = NOW()
                    """,
                    team_id,
                    scope_hash,
                    self._embedder.embedder_id,
                    cache_key,
                    vec_str,
                    body_json,
                    provider,
                    model_id,
                    prompt_tokens,
                    billable_output_tokens,
                    self._ttl_seconds,
                )
        except Exception:
            logger.warning("cache.store_failed team_id=%s failing open", team_id, exc_info=True)
