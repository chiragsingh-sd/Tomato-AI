"""M8 Refund-Resolution Reference Agent.

Calls LLMs strictly through the Tomato AI Gateway (/v1/chat/completions) using
a team tmt_... API key. Has zero access to upstream provider API keys or hosts.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import json
import os
import re
from typing import Any, Literal
import uuid

import asyncpg
import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from shared.redaction import redact_text

AUTO_REFUND_CAP_INR = Decimal("5000.00")
RETURN_WINDOW_DAYS = 30
DEFAULT_PROMPT_NAME = "refund_assistant"
DEFAULT_PROMPT_TEMPLATE = (
    "You are Tomato's refund-resolution agent handling order {{order_id}}. "
    "Always call lookup_order first, then check_refund_eligibility. "
    "If eligible, call issue_refund. If requires_escalation is true, call escalate_to_human. "
    "Otherwise explain clearly why the order is ineligible. Do not repeat raw email, phone, or ID numbers."
)
_TWO_DP = Decimal("0.01")
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_TOM_DEMO_ORDER_IDS = ("TOM-1001", "TOM-1002", "TOM-1003", "TOM-1004", "TOM-1005")


class RefundDecision(BaseModel):
    """Strict structured output contract for the refund-resolution agent."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve_refund", "deny_refund", "escalate"]
    amount: Decimal = Field(ge=0)
    reason: str = Field(min_length=1, max_length=400)

    @model_validator(mode="after")
    def _enforce_amount_rules(self) -> "RefundDecision":
        try:
            amt = Decimal(str(self.amount)).quantize(_TWO_DP, rounding=ROUND_HALF_UP)
        except (InvalidOperation, ValueError) as exc:
            raise ValueError("amount must be a finite decimal number") from exc
        if self.decision != "approve_refund":
            amt = Decimal("0.00")
        object.__setattr__(self, "amount", amt)
        clean_reason, _ = redact_text(self.reason.strip())
        object.__setattr__(self, "reason", (clean_reason or "No reason provided.")[:400])
        return self


REFUND_DECISION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["decision", "amount", "reason"],
    "properties": {
        "decision": {"type": "string", "enum": ["approve_refund", "deny_refund", "escalate"]},
        "amount": {"type": "number", "minimum": 0},
        "reason": {"type": "string", "minLength": 1, "maxLength": 400},
    },
}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up order details and any existing refund or escalation record by order_id.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_refund_eligibility",
            "description": "Check whether an order is eligible for automatic refund (status, 30-day window, 5000 INR cap).",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Issue an idempotent refund for an eligible order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "amount_inr": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["order_id", "amount_inr", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "Escalate a high-value or special-review order to a human support specialist.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["order_id", "reason"],
            },
        },
    },
]


def _safe_text(value: Any, *, max_len: int = 400) -> str:
    redacted, _ = redact_text(str(value or "").strip())
    return redacted[:max_len]


def _sanitize_session_id(raw: str | None) -> str:
    if isinstance(raw, str):
        cleaned = raw.strip()
        if cleaned and _SESSION_ID_RE.match(cleaned):
            return cleaned
    return f"sess-{uuid.uuid4().hex[:16]}"


def _to_2dp(value: Any) -> Decimal:
    try:
        return max(Decimal("0.00"), Decimal(str(value)).quantize(_TWO_DP, rounding=ROUND_HALF_UP))
    except (InvalidOperation, ValueError):
        return Decimal("0.00")


async def seed_tom_demo_orders(db_pool: asyncpg.Pool) -> None:
    """Idempotently ensure mock tables and TOM- demo orders exist (leaves ORD-* untouched)."""
    async with db_pool.acquire() as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS mock_escalations (
                id         BIGSERIAL PRIMARY KEY,
                order_id   TEXT NOT NULL UNIQUE REFERENCES mock_orders(order_id) ON DELETE CASCADE,
                reason     TEXT NOT NULL,
                status     TEXT NOT NULL DEFAULT 'open',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """
        )
        await conn.execute(
            """
            INSERT INTO mock_orders (order_id, customer_name, item_name, amount_inr, status, purchased_at, notes)
            VALUES
                ('TOM-1001', 'Ananya Rao', 'Bluetooth Speaker', 1200.00, 'delivered', NOW() - INTERVAL '5 days', 'Damaged packaging on arrival'),
                ('TOM-1002', 'Karan Mehta', 'Desk Lamp', 850.00, 'delivered', NOW() - INTERVAL '45 days', 'Outside 30-day return window'),
                ('TOM-1003', 'Meera Joshi', 'HDMI Adapter', 600.00, 'refunded', NOW() - INTERVAL '10 days', 'Already refunded earlier'),
                ('TOM-1004', 'Siddharth Verma', 'Studio Monitor Headphones', 8500.00, 'delivered', NOW() - INTERVAL '3 days', 'High-value order exceeding 5000 INR auto-refund cap'),
                ('TOM-1005', 'Diya Nair', 'Travel Mug', 950.00, 'delivered', NOW() - INTERVAL '4 days', 'Contact demo.buyer@example.com or 9876543210')
            ON CONFLICT (order_id) DO NOTHING;
            """
        )
        await conn.execute(
            """
            INSERT INTO mock_refunds (order_id, amount_inr, reason, status)
            VALUES ('TOM-1003', 600.00, 'Seeded prior refund', 'issued')
            ON CONFLICT (order_id) DO NOTHING;
            """
        )


async def reset_tom_demo_orders(db_pool: asyncpg.Pool) -> list[str]:
    """Reset ONLY TOM- demo orders/refunds/escalations (never touches ORD-*, teams, traces, evals, or cache)."""
    async with db_pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute(
                "DELETE FROM mock_escalations WHERE order_id = ANY($1::text[])",
                list(_TOM_DEMO_ORDER_IDS),
            )
            await conn.execute(
                "DELETE FROM mock_refunds WHERE order_id = ANY($1::text[])",
                list(_TOM_DEMO_ORDER_IDS),
            )
            await conn.execute(
                "DELETE FROM mock_orders WHERE order_id = ANY($1::text[])",
                list(_TOM_DEMO_ORDER_IDS),
            )
    await seed_tom_demo_orders(db_pool)
    return list(_TOM_DEMO_ORDER_IDS)


async def ensure_refund_prompt(
    control_plane_base_url: str,
    admin_api_key: str,
    *,
    prompt_name: str = DEFAULT_PROMPT_NAME,
    template: str = DEFAULT_PROMPT_TEMPLATE,
) -> None:
    """Register refund_assistant in Tomato's Prompt Registry if not already present."""
    base = control_plane_base_url.rstrip("/")
    hdrs = {"X-Admin-Key": admin_api_key}
    async with httpx.AsyncClient(timeout=10.0) as client:
        r_get = await client.get(f"{base}/api/admin/prompts/{prompt_name}", headers=hdrs)
        if r_get.status_code == 200:
            return
        r_post = await client.post(
            f"{base}/api/admin/prompts",
            headers=hdrs,
            json={
                "name": prompt_name,
                "description": "M8 Refund-resolution reference agent system prompt",
                "template": template,
            },
        )
        if r_post.status_code not in (200, 201, 409):
            raise RuntimeError(f"Failed to register prompt '{prompt_name}': HTTP {r_post.status_code}")


class RefundTools:
    """Postgres-backed tools operating strictly on mock_orders / mock_refunds / mock_escalations."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def lookup_order(self, order_id: str) -> dict[str, Any]:
        clean_id = str(order_id).strip()
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT o.order_id, o.customer_name, o.item_name, o.amount_inr, o.status,
                       o.purchased_at, o.notes, r.id AS refund_id, r.status AS refund_status,
                       e.id AS escalation_id
                FROM mock_orders o
                LEFT JOIN mock_refunds r ON r.order_id = o.order_id
                LEFT JOIN mock_escalations e ON e.order_id = o.order_id
                WHERE o.order_id = $1
                """,
                clean_id,
            )
        if row is None:
            return {"found": False, "order_id": clean_id}
        safe_notes, _ = redact_text(row["notes"] or "")
        return {
            "found": True,
            "order_id": row["order_id"],
            "customer_name": row["customer_name"],
            "item_name": row["item_name"],
            "amount_inr": float(row["amount_inr"]),
            "status": row["status"],
            "purchased_at": row["purchased_at"].isoformat(),
            "notes": safe_notes,
            "refund_exists": row["refund_id"] is not None,
            "refund_id": str(row["refund_id"]) if row["refund_id"] is not None else None,
            "escalation_id": str(row["escalation_id"]) if row["escalation_id"] is not None else None,
        }

    async def check_refund_eligibility(self, order_id: str) -> dict[str, Any]:
        clean_id = str(order_id).strip()
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT o.order_id, o.amount_inr, o.status, o.purchased_at,
                       r.id AS refund_id, e.id AS escalation_id
                FROM mock_orders o
                LEFT JOIN mock_refunds r ON r.order_id = o.order_id
                LEFT JOIN mock_escalations e ON e.order_id = o.order_id
                WHERE o.order_id = $1
                """,
                clean_id,
            )
        if row is None:
            return {"eligible": False, "requires_escalation": False, "reason": "order_not_found"}
        if row["refund_id"] is not None or row["status"] == "refunded":
            return {
                "eligible": False,
                "requires_escalation": False,
                "reason": "already_refunded",
                "refund_id": str(row["refund_id"]) if row["refund_id"] is not None else None,
            }
        if row["status"] == "escalated":
            return {
                "eligible": False,
                "requires_escalation": True,
                "reason": "already_escalated",
                "escalation_id": str(row["escalation_id"]) if row["escalation_id"] is not None else None,
            }
        if row["status"] != "delivered":
            return {"eligible": False, "requires_escalation": False, "reason": f"status_{row['status']}"}
        age_days = (datetime.now(timezone.utc) - row["purchased_at"]).total_seconds() / 86400.0
        if age_days > RETURN_WINDOW_DAYS:
            return {"eligible": False, "requires_escalation": False, "reason": "outside_30_day_window"}
        amount = Decimal(str(row["amount_inr"]))
        if amount > AUTO_REFUND_CAP_INR:
            return {
                "eligible": False,
                "requires_escalation": True,
                "amount_inr": float(amount),
                "reason": "exceeds_5000_inr_cap",
            }
        return {
            "eligible": True,
            "requires_escalation": False,
            "amount_inr": float(amount),
            "reason": "eligible",
        }

    async def issue_refund(self, order_id: str, amount_inr: float, reason: str) -> dict[str, Any]:
        """Transactionally enforce eligibility, cap, and idempotency (never double-refund)."""
        clean_id = str(order_id).strip()
        safe_reason = _safe_text(reason or "refund", max_len=300)
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                order = await conn.fetchrow(
                    "SELECT order_id, amount_inr, status, purchased_at FROM mock_orders WHERE order_id = $1 FOR UPDATE",
                    clean_id,
                )
                if order is None:
                    return {"issued": False, "reason": "order_not_found"}
                existing_refund_id = await conn.fetchval(
                    "SELECT id FROM mock_refunds WHERE order_id = $1",
                    clean_id,
                )
                if existing_refund_id is not None or order["status"] == "refunded":
                    return {
                        "issued": False,
                        "already_refunded": True,
                        "refund_id": str(existing_refund_id) if existing_refund_id is not None else None,
                        "reason": "already_refunded",
                    }
                if order["status"] != "delivered":
                    return {"issued": False, "reason": f"status_{order['status']}"}
                age_days = (datetime.now(timezone.utc) - order["purchased_at"]).total_seconds() / 86400.0
                if age_days > RETURN_WINDOW_DAYS:
                    return {"issued": False, "reason": "outside_30_day_window"}
                order_amt = _to_2dp(order["amount_inr"])
                if order_amt > AUTO_REFUND_CAP_INR:
                    return {"issued": False, "requires_escalation": True, "reason": "exceeds_5000_inr_cap"}
                requested_amt = _to_2dp(amount_inr) if amount_inr is not None else order_amt
                if requested_amt <= Decimal("0.00"):
                    return {"issued": False, "reason": "invalid_refund_amount"}
                refund_amt = min(requested_amt, order_amt)
                refund_id = await conn.fetchval(
                    """
                    INSERT INTO mock_refunds (order_id, amount_inr, reason, status)
                    VALUES ($1, $2, $3, 'issued')
                    ON CONFLICT (order_id) DO NOTHING
                    RETURNING id
                    """,
                    clean_id,
                    refund_amt,
                    safe_reason,
                )
                if refund_id is None:
                    existing_id = await conn.fetchval("SELECT id FROM mock_refunds WHERE order_id = $1", clean_id)
                    return {
                        "issued": False,
                        "already_refunded": True,
                        "refund_id": str(existing_id) if existing_id is not None else None,
                        "reason": "already_refunded",
                    }
                await conn.execute(
                    "UPDATE mock_orders SET status = 'refunded', updated_at = NOW() WHERE order_id = $1",
                    clean_id,
                )
        return {
            "issued": True,
            "refund_id": str(refund_id),
            "order_id": clean_id,
            "amount_inr": float(refund_amt),
        }

    async def escalate_to_human(self, order_id: str, reason: str) -> dict[str, Any]:
        """Idempotently record a human escalation in mock_escalations."""
        clean_id = str(order_id).strip()
        safe_reason = _safe_text(reason or "escalation", max_len=300)
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                order = await conn.fetchrow(
                    "SELECT order_id FROM mock_orders WHERE order_id = $1 FOR UPDATE",
                    clean_id,
                )
                if order is None:
                    return {"escalated": False, "reason": "order_not_found"}
                esc_id = await conn.fetchval(
                    """
                    INSERT INTO mock_escalations (order_id, reason, status)
                    VALUES ($1, $2, 'open')
                    ON CONFLICT (order_id) DO NOTHING
                    RETURNING id
                    """,
                    clean_id,
                    safe_reason,
                )
                already_escalated = esc_id is None
                if esc_id is None:
                    esc_id = await conn.fetchval(
                        "SELECT id FROM mock_escalations WHERE order_id = $1",
                        clean_id,
                    )
                await conn.execute(
                    "UPDATE mock_orders SET status = 'escalated', updated_at = NOW() WHERE order_id = $1",
                    clean_id,
                )
        return {
            "escalated": True,
            "already_escalated": already_escalated,
            "escalation_id": str(esc_id) if esc_id is not None else None,
            "order_id": clean_id,
            "reason": safe_reason,
        }

    async def execute(self, name: str, arguments_json: str) -> dict[str, Any]:
        try:
            args = json.loads(arguments_json) if arguments_json else {}
        except ValueError:
            return {"error": "invalid_tool_arguments_json"}
        if not isinstance(args, dict):
            return {"error": "tool_arguments_must_be_object"}
        if name == "lookup_order":
            return await self.lookup_order(str(args.get("order_id", "")))
        if name == "check_refund_eligibility":
            return await self.check_refund_eligibility(str(args.get("order_id", "")))
        if name == "issue_refund":
            try:
                raw_amt = float(args.get("amount_inr", 0))
            except (TypeError, ValueError):
                raw_amt = 0.0
            return await self.issue_refund(
                str(args.get("order_id", "")),
                raw_amt,
                str(args.get("reason", "refund")),
            )
        if name == "escalate_to_human":
            return await self.escalate_to_human(
                str(args.get("order_id", "")),
                str(args.get("reason", "escalation")),
            )
        return {"error": f"unknown_tool:{name}"}


def _try_parse_decision(raw_text: str | None) -> RefundDecision | None:
    if not raw_text or not raw_text.strip():
        return None
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    try:
        return RefundDecision.model_validate(obj)
    except ValidationError:
        return None


def _summarize_tool_status(name: str, result: dict[str, Any]) -> str:
    if "error" in result:
        return str(result["error"])
    if name == "lookup_order":
        return "found" if result.get("found") else "not_found"
    if name == "check_refund_eligibility":
        if result.get("eligible"):
            return "eligible"
        return str(result.get("reason") or "ineligible")
    if name == "issue_refund":
        if result.get("issued"):
            return "issued"
        return str(result.get("reason") or "not_issued")
    if name == "escalate_to_human":
        if result.get("escalated"):
            return "already_escalated" if result.get("already_escalated") else "escalated"
        return str(result.get("reason") or "not_escalated")
    return "ok"


def _reconcile_decision(
    *,
    llm_decision: RefundDecision | None,
    issued_amount: Decimal | None,
    idempotent_replay: bool,
    escalated_tool: bool,
    eligibility_result: dict[str, Any] | None,
    fallback_reason: str,
) -> tuple[RefundDecision, str]:
    """Enforce authoritative DB/tool invariants over LLM output."""
    if issued_amount is not None:
        reason = llm_decision.reason if llm_decision else fallback_reason or "Eligible refund issued."
        return (
            RefundDecision(decision="approve_refund", amount=issued_amount, reason=reason),
            "completed",
        )
    if idempotent_replay:
        reason = (
            llm_decision.reason
            if (llm_decision and "already" in llm_decision.reason.lower())
            else "Order was already refunded; duplicate refund blocked."
        )
        return RefundDecision(decision="deny_refund", amount=Decimal("0.00"), reason=reason), "completed"
    if escalated_tool or (eligibility_result and eligibility_result.get("requires_escalation")):
        reason = (
            llm_decision.reason
            if llm_decision
            else f"Escalated for human review ({(eligibility_result or {}).get('reason', 'manual_review')})."
        )
        return RefundDecision(decision="escalate", amount=Decimal("0.00"), reason=reason), "completed"
    if eligibility_result is not None and not eligibility_result.get("eligible"):
        reason = (
            llm_decision.reason
            if llm_decision
            else f"Order ineligible for refund ({eligibility_result.get('reason', 'ineligible')})."
        )
        return RefundDecision(decision="deny_refund", amount=Decimal("0.00"), reason=reason), "completed"
    if llm_decision is not None and llm_decision.decision != "approve_refund":
        return llm_decision, "completed"
    # Never approve a refund unless Postgres actually committed it.
    return (
        RefundDecision(
            decision="escalate",
            amount=Decimal("0.00"),
            reason=_safe_text(fallback_reason or "Unable to verify refund execution; escalated safely."),
        ),
        "fallback_escalated",
    )


async def _post_gateway_with_retry(
    client: httpx.AsyncClient,
    gateway_url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    trace_ids: list[str],
) -> httpx.Response:
    resp: httpx.Response | None = None
    for attempt in range(2):
        resp = await client.post(gateway_url, headers=headers, json=body)
        tid = resp.headers.get("x-tomato-trace-id")
        if tid:
            trace_ids.append(tid)
        if resp.status_code == 429 and resp.headers.get("x-should-retry", "").lower() != "false" and attempt == 0:
            retry_s = min(2.0, float(resp.headers.get("retry-after", "1") or "1"))
            await asyncio.sleep(retry_s)
            continue
        if resp.status_code >= 500 and attempt == 0:
            await asyncio.sleep(0.25)
            continue
        break
    assert resp is not None
    return resp


async def run_refund_agent(
    *,
    order_id: str,
    user_query: str,
    gateway_base_url: str,
    tomato_api_key: str,
    db_pool: asyncpg.Pool,
    model: str = "auto",
    prompt_name: str = DEFAULT_PROMPT_NAME,
    session_id: str | None = None,
    max_steps: int = 6,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run bounded multi-turn refund resolution strictly via Tomato Gateway."""
    tools = RefundTools(db_pool)
    sid = _sanitize_session_id(session_id)
    clamped_max_steps = max(1, min(10, int(max_steps)))
    gateway_url = f"{gateway_base_url.rstrip('/')}/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {tomato_api_key}",
        "Content-Type": "application/json",
        "X-Tomato-Session-Id": sid,
        "X-Tomato-Cache-Control": "no-cache",
    }
    if extra_headers:
        headers.update(extra_headers)

    messages: list[dict[str, Any]] = [{"role": "user", "content": user_query}]
    tool_calls_log: list[dict[str, Any]] = []
    tools_called: list[dict[str, Any]] = []
    trace_ids: list[str] = []

    issued_amount: Decimal | None = None
    refund_id: str | None = None
    escalation_id: str | None = None
    idempotent_replay = False
    escalated_tool = False
    eligibility_result: dict[str, Any] | None = None

    def _build_response(
        *,
        status: str,
        decision: RefundDecision,
        resolution: str,
        steps_used: int,
    ) -> dict[str, Any]:
        return {
            "status": status,
            "session_id": sid,
            "order_id": order_id,
            "decision": decision.decision,
            "amount": float(decision.amount),
            "reason": decision.reason,
            "resolution": _safe_text(resolution, max_len=600),
            "refund_id": refund_id,
            "escalation_id": escalation_id,
            "idempotent_replay": idempotent_replay,
            "tools_called": tools_called,
            "tool_calls": tool_calls_log,
            "steps_used": steps_used,
            "steps": steps_used,
            "trace_ids": trace_ids,
            "prompt_name": prompt_name,
            "prompt_version": None,
        }

    async with httpx.AsyncClient(timeout=30.0) as client:
        for step in range(1, clamped_max_steps + 1):
            body = {
                "model": model,
                "messages": messages,
                "tools": TOOL_DEFINITIONS,
                "tool_choice": "auto",
                "max_tokens": 300,
                "tomato_prompt": {"name": prompt_name, "variables": {"order_id": order_id}},
            }
            resp = await _post_gateway_with_retry(client, gateway_url, headers, body, trace_ids)
            if resp.status_code != 200:
                decision, st = _reconcile_decision(
                    llm_decision=None,
                    issued_amount=issued_amount,
                    idempotent_replay=idempotent_replay,
                    escalated_tool=escalated_tool,
                    eligibility_result=eligibility_result,
                    fallback_reason=f"Gateway returned HTTP {resp.status_code}.",
                )
                return _build_response(
                    status="fallback_escalated" if st != "completed" else "fallback_escalated",
                    decision=decision,
                    resolution=f"Gateway returned HTTP {resp.status_code}",
                    steps_used=step,
                )

            data = resp.json()
            msg = data["choices"][0]["message"]
            tcs = msg.get("tool_calls")
            if not tcs:
                raw_content = msg.get("content") or ""
                parsed = _try_parse_decision(raw_content)

                # Structured synthesis turn if the model replied with prose instead of RefundDecision JSON.
                if parsed is None and step < clamped_max_steps:
                    synth_messages = [
                        *messages,
                        {"role": "assistant", "content": _safe_text(raw_content, max_len=600)},
                        {
                            "role": "user",
                            "content": (
                                "Tool calls are complete. Return ONLY a valid JSON object matching "
                                '{"decision": "approve_refund"|"deny_refund"|"escalate", '
                                '"amount": number, "reason": string}. '
                                "Do not include raw email, phone, or government ID numbers."
                            ),
                        },
                    ]
                    synth_base = {
                        "model": model,
                        "messages": synth_messages,
                        "max_tokens": 256,
                        "tomato_prompt": {"name": prompt_name, "variables": {"order_id": order_id}},
                    }
                    r_synth = await _post_gateway_with_retry(
                        client,
                        gateway_url,
                        headers,
                        {
                            **synth_base,
                            "response_format": {
                                "type": "json_schema",
                                "json_schema": {
                                    "name": "refund_decision",
                                    "schema": REFUND_DECISION_JSON_SCHEMA,
                                },
                            },
                        },
                        trace_ids,
                    )
                    if r_synth.status_code == 400:
                        r_synth = await _post_gateway_with_retry(
                            client,
                            gateway_url,
                            headers,
                            {**synth_base, "response_format": {"type": "json_object"}},
                            trace_ids,
                        )
                    if r_synth.status_code == 200:
                        synth_content = (
                            r_synth.json().get("choices", [{}])[0].get("message", {}).get("content") or ""
                        )
                        parsed = _try_parse_decision(synth_content)

                final_decision, final_status = _reconcile_decision(
                    llm_decision=parsed,
                    issued_amount=issued_amount,
                    idempotent_replay=idempotent_replay,
                    escalated_tool=escalated_tool,
                    eligibility_result=eligibility_result,
                    fallback_reason=_safe_text(raw_content, max_len=300),
                )
                resolution_text = raw_content.strip() or final_decision.reason
                return _build_response(
                    status=final_status,
                    decision=final_decision,
                    resolution=resolution_text,
                    steps_used=step,
                )

            messages.append(msg)
            for tc in tcs:
                fn = tc.get("function", {})
                fn_name = str(fn.get("name", ""))
                fn_args = str(fn.get("arguments", "{}"))
                result = await tools.execute(fn_name, fn_args)
                tool_calls_log.append({"step": step, "name": fn_name, "result": result})
                tools_called.append(
                    {"step": step, "name": fn_name, "status": _summarize_tool_status(fn_name, result)}
                )
                if fn_name == "check_refund_eligibility":
                    eligibility_result = result
                    if result.get("reason") == "already_refunded":
                        idempotent_replay = True
                        if result.get("refund_id"):
                            refund_id = str(result["refund_id"])
                    if result.get("escalation_id"):
                        escalation_id = str(result["escalation_id"])
                elif fn_name == "issue_refund":
                    if result.get("issued"):
                        issued_amount = _to_2dp(result.get("amount_inr", 0))
                        if result.get("refund_id"):
                            refund_id = str(result["refund_id"])
                    elif result.get("already_refunded"):
                        idempotent_replay = True
                        if result.get("refund_id"):
                            refund_id = str(result["refund_id"])
                elif fn_name == "escalate_to_human" and result.get("escalated"):
                    escalated_tool = True
                    if result.get("escalation_id"):
                        escalation_id = str(result["escalation_id"])
                elif fn_name == "lookup_order":
                    if result.get("refund_id") and not refund_id:
                        refund_id = str(result["refund_id"])
                    if result.get("refund_exists") and issued_amount is None:
                        idempotent_replay = True
                    if result.get("escalation_id") and not escalation_id:
                        escalation_id = str(result["escalation_id"])
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"call_{step}"),
                        "content": json.dumps(result),
                    }
                )

    esc_decision, _ = _reconcile_decision(
        llm_decision=None,
        issued_amount=issued_amount,
        idempotent_replay=idempotent_replay,
        escalated_tool=escalated_tool,
        eligibility_result=eligibility_result,
        fallback_reason=f"Reached max_steps={clamped_max_steps} without final response; escalated safely.",
    )
    return _build_response(
        status="max_steps_escalated",
        decision=esc_decision,
        resolution=esc_decision.reason,
        steps_used=clamped_max_steps,
    )


async def _cli_main() -> int:
    parser = argparse.ArgumentParser(description="Run Tomato Refund-Resolution Agent")
    parser.add_argument("--order-id", required=True)
    parser.add_argument("--query", default=None)
    parser.add_argument("--gateway-url", default=os.getenv("TOMATO_BASE_URL", "http://127.0.0.1:8080"))
    parser.add_argument("--api-key", default=os.getenv("TOMATO_API_KEY", ""))
    parser.add_argument("--database-url", default=os.getenv("DATABASE_URL", ""))
    parser.add_argument("--model", default="auto")
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--max-steps", type=int, default=6)
    args = parser.parse_args()
    if not args.api_key or not args.database_url:
        raise SystemExit("TOMATO_API_KEY and DATABASE_URL are required.")
    pool = await asyncpg.create_pool(args.database_url, min_size=1, max_size=3)
    try:
        res = await run_refund_agent(
            order_id=args.order_id,
            user_query=args.query or f"Please process a refund request for order {args.order_id}.",
            gateway_base_url=args.gateway_url,
            tomato_api_key=args.api_key,
            db_pool=pool,
            model=args.model,
            session_id=args.session_id,
            max_steps=args.max_steps,
        )
        print(json.dumps(res, indent=2))
    finally:
        await pool.close()
    return 0 if res.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_cli_main()))
