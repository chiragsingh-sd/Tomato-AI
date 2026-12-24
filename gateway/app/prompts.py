"""Prompt registry resolver with safe {{var}} substitution and Redis promotion checks."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import re
import time
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import RedisError

logger = logging.getLogger("gateway.prompts")

PROMPT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")
PROMPT_VAR_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
PROMPT_VER_REDIS_PREFIX = "prompt:ver:"


class PromptError(Exception):
    """Base error for prompt registry lookup/rendering."""


class InvalidPromptReferenceError(PromptError):
    pass


class PromptNotFoundError(PromptError):
    pass


class MissingPromptVariableError(PromptError):
    def __init__(self, variable: str) -> None:
        super().__init__(f"Missing required prompt variable: '{variable}'.")
        self.variable = variable


@dataclass(frozen=True)
class PromptVersionRecord:
    prompt_name: str
    version: int
    template: str
    variables: tuple[str, ...]
    model_hint: str | None


@dataclass(frozen=True)
class PromptReference:
    name: str
    version: int | None
    variables: dict[str, Any]


def extract_template_variables(template: str) -> list[str]:
    return sorted({m.group(1) for m in PROMPT_VAR_RE.finditer(template)})


def render_prompt_template(
    template: str,
    declared_variables: list[str] | tuple[str, ...],
    supplied_variables: dict[str, Any] | None,
) -> str:
    """Safely render {{var}} placeholders using regex only (never eval/Jinja)."""
    supplied = supplied_variables if isinstance(supplied_variables, dict) else {}
    required = sorted(set(extract_template_variables(template)) | {str(v) for v in declared_variables if v})
    for name in required:
        if name not in supplied or supplied[name] is None:
            raise MissingPromptVariableError(name)

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        return str(supplied[key])

    return PROMPT_VAR_RE.sub(_replace, template)


def parse_prompt_reference(
    payload: dict[str, Any],
    header_name: str | None,
    header_version: str | None,
) -> PromptReference | None:
    """Extract and validate tomato_prompt body field and/or X-Tomato-Prompt headers."""
    body_ref = payload.get("tomato_prompt")
    if body_ref is not None:
        if not isinstance(body_ref, dict):
            raise InvalidPromptReferenceError("tomato_prompt must be a JSON object.")
        raw_name = body_ref.get("name")
        if not isinstance(raw_name, str) or not PROMPT_NAME_RE.match(raw_name.strip()):
            raise InvalidPromptReferenceError("tomato_prompt.name is missing or invalid.")
        name = raw_name.strip()
        raw_ver = body_ref.get("version")
        version: int | None = None
        if raw_ver is not None:
            if isinstance(raw_ver, bool) or not isinstance(raw_ver, int) or raw_ver < 1:
                raise InvalidPromptReferenceError("tomato_prompt.version must be a positive integer.")
            version = raw_ver
        raw_vars = body_ref.get("variables")
        if raw_vars is None:
            variables: dict[str, Any] = {}
        elif isinstance(raw_vars, dict):
            variables = raw_vars
        else:
            raise InvalidPromptReferenceError("tomato_prompt.variables must be a JSON object.")
        return PromptReference(name=name, version=version, variables=variables)

    if header_name is not None and header_name.strip() != "":
        name = header_name.strip()
        if not PROMPT_NAME_RE.match(name):
            raise InvalidPromptReferenceError("X-Tomato-Prompt header value is invalid.")
        version = None
        if header_version is not None and header_version.strip() != "":
            try:
                parsed_v = int(header_version.strip())
            except ValueError as exc:
                raise InvalidPromptReferenceError("X-Tomato-Prompt-Version must be a positive integer.") from exc
            if parsed_v < 1:
                raise InvalidPromptReferenceError("X-Tomato-Prompt-Version must be a positive integer.")
            version = parsed_v
        return PromptReference(name=name, version=version, variables={})

    return None


class PromptRegistryClient:
    """Fetches prompt versions with Redis active-version checks and a short TTL content cache."""

    def __init__(self, db_pool: Any, redis: Redis, *, cache_ttl_seconds: float = 5.0) -> None:
        self._db_pool = db_pool
        self._redis = redis
        self._ttl = max(0.5, float(cache_ttl_seconds))
        self._cache: dict[tuple[str, int], tuple[float, PromptVersionRecord]] = {}

    async def _get_active_version(self, name: str) -> int:
        # Check Redis on every unversioned request so promote takes effect immediately without restart.
        try:
            raw = await self._redis.get(f"{PROMPT_VER_REDIS_PREFIX}{name}")
            if raw is not None:
                parsed = int(str(raw).strip())
                if parsed >= 1:
                    return parsed
        except (RedisError, ValueError):
            logger.warning("prompt.redis_version_check_failed name=%s falling back to postgres", name)

        async with self._db_pool.acquire() as conn:
            ver = await conn.fetchval(
                "SELECT active_version FROM prompts WHERE name = $1",
                name,
            )
        if ver is None:
            raise PromptNotFoundError(f"Prompt '{name}' not found or has no active version.")
        return int(ver)

    async def resolve(self, ref: PromptReference) -> tuple[PromptVersionRecord, str]:
        target_version = ref.version if ref.version is not None else await self._get_active_version(ref.name)
        cache_key = (ref.name, target_version)
        now = time.monotonic()
        cached = self._cache.get(cache_key)
        if cached is not None and cached[0] > now:
            rec = cached[1]
        else:
            async with self._db_pool.acquire() as conn:
                row = await conn.fetchrow(
                    """
                    SELECT prompt_name, version, template, variables, model_hint
                    FROM prompt_versions
                    WHERE prompt_name = $1 AND version = $2
                    """,
                    ref.name,
                    target_version,
                )
            if row is None:
                raise PromptNotFoundError(f"Prompt '{ref.name}' version {target_version} not found.")
            raw_vars = row["variables"]
            if isinstance(raw_vars, str):
                raw_vars = json.loads(raw_vars)
            vars_tuple = tuple(str(v) for v in raw_vars) if isinstance(raw_vars, list) else ()
            rec = PromptVersionRecord(
                prompt_name=str(row["prompt_name"]),
                version=int(row["version"]),
                template=str(row["template"]),
                variables=vars_tuple,
                model_hint=str(row["model_hint"]) if row["model_hint"] is not None else None,
            )
            self._cache[cache_key] = (now + self._ttl, rec)

        rendered = render_prompt_template(rec.template, rec.variables, ref.variables)
        return rec, rendered
