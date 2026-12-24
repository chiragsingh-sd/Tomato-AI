"""M8 Refund-Resolution Reference Agent.

Calls LLMs strictly through the Tomato AI Gateway (/v1/chat/completions) using
a team tmt_... API key. Has zero access to upstream provider API keys.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
from decimal import Decimal
import json
import os
from typing import Any

import asyncpg
import httpx

AUTO_REFUND_CAP_INR = Decimal("5000.00")
RETURN_WINDOW_DAYS = 30
DEFAULT_PROMPT_NAME = "refund_assistant"
DEFAULT_PROMPT_TEMPLATE = (
    "You are Tomato's refund-resolution agent handling order {{order_id}}. "
    "Always call lookup_order first, then check_refund_eligibility. "
    "If eligible, call issue_refund. If requires_escalation is true, call escalate_to_human. "
    "Otherwise explain clearly why the order is ineligible. Be concise."
)

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up order details and any existing refund record by order_id.",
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
    """Postgres-backed tools operating strictly on mock_orders / mock_refunds."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def lookup_order(self, order_id: str) -> dict[str, Any]:
        clean_id = str(order_id).strip()
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT o.order_id, o.customer_name, o.item_name, o.amount_inr, o.status,
                       o.purchased_at, o.notes, r.id AS refund_id, r.status AS refund_status
                FROM mock_orders o
                LEFT JOIN mock_refunds r ON r.order_id = o.order_id
                WHERE o.order_id = $1
                """,
                clean_id,
            )
        if row is None:
            return {"found": False, "order_id": clean_id}
        return {
            "found": True,
            "order_id": row["order_id"],
            "customer_name": row["customer_name"],
            "item_name": row["item_name"],
            "amount_inr": float(row["amount_inr"]),
            "status": row["status"],
            "purchased_at": row["purchased_at"].isoformat(),
            "notes": row["notes"],
            "refund_exists": row["refund_id"] is not None,
        }

    async def check_refund_eligibility(self, order_id: str) -> dict[str, Any]:
        clean_id = str(order_id).strip()
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT o.order_id, o.amount_inr, o.status, o.purchased_at,
                       EXISTS(SELECT 1 FROM mock_refunds r WHERE r.order_id = o.order_id) AS has_refund
                FROM mock_orders o
                WHERE o.order_id = $1
                """,
                clean_id,
            )
        if row is None:
            return {"eligible": False, "requires_escalation": False, "reason": "order_not_found"}
        if row["has_refund"] or row["status"] == "refunded":
            return {"eligible": False, "requires_escalation": False, "reason": "already_refunded"}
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
        clean_id = str(order_id).strip()
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                order = await conn.fetchrow(
                    "SELECT order_id, amount_inr, status FROM mock_orders WHERE order_id = $1 FOR UPDATE",
                    clean_id,
                )
                if order is None:
                    return {"issued": False, "reason": "order_not_found"}
                if order["status"] == "refunded":
                    return {"issued": False, "already_refunded": True, "reason": "already_refunded"}
                refund_amt = min(Decimal(str(amount_inr)), Decimal(str(order["amount_inr"])))
                refund_id = await conn.fetchval(
                    """
                    INSERT INTO mock_refunds (order_id, amount_inr, reason, status)
                    VALUES ($1, $2, $3, 'issued')
                    ON CONFLICT (order_id) DO NOTHING
                    RETURNING id
                    """,
                    clean_id,
                    refund_amt,
                    str(reason)[:300],
                )
                if refund_id is None:
                    return {"issued": False, "already_refunded": True, "reason": "already_refunded"}
                await conn.execute(
                    "UPDATE mock_orders SET status = 'refunded', updated_at = NOW() WHERE order_id = $1",
                    clean_id,
                )
        return {"issued": True, "refund_id": int(refund_id), "order_id": clean_id, "amount_inr": float(refund_amt)}

    async def escalate_to_human(self, order_id: str, reason: str) -> dict[str, Any]:
        clean_id = str(order_id).strip()
        async with self._pool.acquire() as conn:
            updated = await conn.fetchval(
                """
                UPDATE mock_orders
                SET status = 'escalated', updated_at = NOW()
                WHERE order_id = $1
                RETURNING order_id
                """,
                clean_id,
            )
        if updated is None:
            return {"escalated": False, "reason": "order_not_found"}
        return {"escalated": True, "order_id": clean_id, "reason": str(reason)[:300]}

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
            return await self.issue_refund(
                str(args.get("order_id", "")),
                float(args.get("amount_inr", 0)),
                str(args.get("reason", "refund")),
            )
        if name == "escalate_to_human":
            return await self.escalate_to_human(
                str(args.get("order_id", "")),
                str(args.get("reason", "escalation")),
            )
        return {"error": f"unknown_tool:{name}"}


async def run_refund_agent(
    *,
    order_id: str,
    user_query: str,
    gateway_base_url: str,
    tomato_api_key: str,
    db_pool: asyncpg.Pool,
    model: str = "auto",
    prompt_name: str = DEFAULT_PROMPT_NAME,
    max_steps: int = 5,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run bounded multi-turn refund resolution strictly via Tomato Gateway."""
    tools = RefundTools(db_pool)
    gateway_url = f"{gateway_base_url.rstrip('/')}/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {tomato_api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)

    messages: list[dict[str, Any]] = [{"role": "user", "content": user_query}]
    tool_calls_log: list[dict[str, Any]] = []
    trace_ids: list[str] = []

    async with httpx.AsyncClient(timeout=30.0) as client:
        for step in range(1, max(1, int(max_steps)) + 1):
            body = {
                "model": model,
                "messages": messages,
                "tools": TOOL_DEFINITIONS,
                "tool_choice": "auto",
                "max_tokens": 256,
                "tomato_prompt": {"name": prompt_name, "variables": {"order_id": order_id}},
            }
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
            if resp.status_code != 200:
                return {
                    "status": "error",
                    "order_id": order_id,
                    "steps": step,
                    "error_status": resp.status_code,
                    "resolution": f"Gateway returned HTTP {resp.status_code}",
                    "tool_calls": tool_calls_log,
                    "trace_ids": trace_ids,
                }

            data = resp.json()
            msg = data["choices"][0]["message"]
            tcs = msg.get("tool_calls")
            if not tcs:
                return {
                    "status": "completed",
                    "order_id": order_id,
                    "steps": step,
                    "resolution": msg.get("content") or "",
                    "tool_calls": tool_calls_log,
                    "trace_ids": trace_ids,
                }

            messages.append(msg)
            for tc in tcs:
                fn = tc.get("function", {})
                fn_name = str(fn.get("name", ""))
                fn_args = str(fn.get("arguments", "{}"))
                result = await tools.execute(fn_name, fn_args)
                tool_calls_log.append({"step": step, "name": fn_name, "result": result})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"call_{step}"),
                        "content": json.dumps(result),
                    }
                )

    return {
        "status": "max_steps_reached",
        "order_id": order_id,
        "steps": max_steps,
        "resolution": "Reached max tool steps without final response.",
        "tool_calls": tool_calls_log,
        "trace_ids": trace_ids,
    }


async def _cli_main() -> int:
    parser = argparse.ArgumentParser(description="Run Tomato Refund-Resolution Agent")
    parser.add_argument("--order-id", required=True)
    parser.add_argument("--query", default=None)
    parser.add_argument("--gateway-url", default=os.getenv("TOMATO_BASE_URL", "http://127.0.0.1:8080"))
    parser.add_argument("--api-key", default=os.getenv("TOMATO_API_KEY", ""))
    parser.add_argument("--database-url", default=os.getenv("DATABASE_URL", ""))
    parser.add_argument("--model", default="auto")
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
        )
        print(json.dumps(res, indent=2))
    finally:
        await pool.close()
    return 0 if res.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_cli_main()))
