"""Focused unit tests for M8 Refund-Resolution Agent, session_id grouping, and admin APIs."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from fastapi.testclient import TestClient
import httpx
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
CP_DIR = ROOT_DIR / "control_plane"
GW_DIR = ROOT_DIR / "gateway"
for _p in (str(ROOT_DIR), str(CP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import asyncpg  # noqa: F401
except ImportError:
    sys.modules.setdefault(
        "asyncpg",
        SimpleNamespace(Pool=object, UniqueViolationError=Exception, create_pool=None),
    )
try:
    import redis.asyncio  # noqa: F401
except ImportError:
    sys.modules.setdefault("redis", SimpleNamespace())
    sys.modules.setdefault("redis.asyncio", SimpleNamespace(Redis=object))
    sys.modules.setdefault("redis.exceptions", SimpleNamespace(RedisError=Exception, ResponseError=Exception))

from agent import refund_agent  # noqa: E402

# Import gateway sanitize_session_id cleanly
_saved = {k: v for k, v in sys.modules.items() if k == "app" or k.startswith("app.")}
for _k in list(_saved):
    sys.modules.pop(_k, None)
sys.path.insert(0, str(GW_DIR))
from app.tracing import sanitize_session_id  # noqa: E402
for _k in [k for k in sys.modules if k == "app" or k.startswith("app.")]:
    sys.modules.pop(_k, None)
sys.path.remove(str(GW_DIR))
sys.modules.update(_saved)

# Import control_plane app cleanly
_saved2 = {k: v for k, v in sys.modules.items() if k == "app" or k.startswith("app.")}
for _k in list(_saved2):
    sys.modules.pop(_k, None)
if str(CP_DIR) in sys.path:
    sys.path.remove(str(CP_DIR))
sys.path.insert(0, str(CP_DIR))
from app.config import Settings  # noqa: E402
from app.main import app as cp_app  # noqa: E402
for _k in [k for k in sys.modules if k == "app" or k.startswith("app.")]:
    sys.modules.pop(_k, None)
sys.modules.update(_saved2)


def test_refund_agent_gateway_only_egress() -> None:
    src = (ROOT_DIR / "agent" / "refund_agent.py").read_text(encoding="utf-8")
    for forbidden in (
        "import groq",
        "from groq",
        "google.genai",
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "api.groq.com",
        "generativelanguage.googleapis.com",
        "api.openai.com",
        "anthropic",
    ):
        assert forbidden not in src, forbidden


def test_refund_decision_schema_rules_and_pii_redaction() -> None:
    ok = refund_agent.RefundDecision(decision="approve_refund", amount=Decimal("1200.5"), reason="Eligible")
    assert ok.amount == Decimal("1200.50")

    denied = refund_agent.RefundDecision(decision="deny_refund", amount=Decimal("999.99"), reason="Too old")
    assert denied.amount == Decimal("0.00")

    esc = refund_agent.RefundDecision(
        decision="escalate",
        amount=Decimal("8500"),
        reason="Call 9876543210 or mail user@example.com for review",
    )
    assert esc.amount == Decimal("0.00")
    assert "9876543210" not in esc.reason
    assert "user@example.com" not in esc.reason


def test_sanitize_session_id() -> None:
    assert sanitize_session_id("sess-abc_123:45.6") == "sess-abc_123:45.6"
    assert sanitize_session_id("  sess-ok  ") == "sess-ok"
    assert sanitize_session_id("") is None
    assert sanitize_session_id("bad id with spaces") is None
    assert sanitize_session_id("bad\r\nid") is None
    assert sanitize_session_id("a" * 129) is None


def test_reconcile_decision_enforces_authoritative_invariants() -> None:
    # Wrong LLM deny overridden by actual DB refund
    dec, st = refund_agent._reconcile_decision(
        llm_decision=refund_agent.RefundDecision(decision="deny_refund", amount=0, reason="oops"),
        issued_amount=Decimal("1200.00"),
        idempotent_replay=False,
        escalated_tool=False,
        eligibility_result={"eligible": True},
        fallback_reason="",
    )
    assert st == "completed" and dec.decision == "approve_refund" and dec.amount == Decimal("1200.00")

    # LLM tries to approve without DB committing a refund -> safe fallback escalate
    dec2, st2 = refund_agent._reconcile_decision(
        llm_decision=refund_agent.RefundDecision(decision="approve_refund", amount=Decimal("1200"), reason="sure"),
        issued_amount=None,
        idempotent_replay=False,
        escalated_tool=False,
        eligibility_result=None,
        fallback_reason="",
    )
    assert st2 == "fallback_escalated" and dec2.decision == "escalate" and dec2.amount == Decimal("0.00")

    # Already refunded -> deny with 0.00
    dec3, st3 = refund_agent._reconcile_decision(
        llm_decision=refund_agent.RefundDecision(decision="approve_refund", amount=Decimal("600"), reason="again"),
        issued_amount=None,
        idempotent_replay=True,
        escalated_tool=False,
        eligibility_result={"eligible": False, "reason": "already_refunded"},
        fallback_reason="",
    )
    assert st3 == "completed" and dec3.decision == "deny_refund" and dec3.amount == Decimal("0.00")


class _FakeTx:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *_a):
        return False


class _FakeOrderConn:
    def __init__(self, order: dict, refund_id: int | None = None) -> None:
        self.order = dict(order)
        self.refund_id = refund_id
        self.esc_id: int | None = None

    def transaction(self):
        return _FakeTx()

    async def fetchrow(self, sql: str, *args):
        if "FROM mock_orders o" in sql:
            return {
                **self.order,
                "refund_id": self.refund_id,
                "refund_status": "issued" if self.refund_id else None,
                "escalation_id": self.esc_id,
            }
        return self.order

    async def fetchval(self, sql: str, *args):
        if "SELECT id FROM mock_refunds" in sql:
            return self.refund_id
        if "INSERT INTO mock_refunds" in sql:
            if self.refund_id is not None:
                return None
            self.refund_id = 77
            return 77
        if "INSERT INTO mock_escalations" in sql:
            if self.esc_id is not None:
                return None
            self.esc_id = 55
            return 55
        if "SELECT id FROM mock_escalations" in sql:
            return self.esc_id
        return None

    async def execute(self, sql: str, *args):
        if "SET status = 'refunded'" in sql:
            self.order["status"] = "refunded"
        elif "SET status = 'escalated'" in sql:
            self.order["status"] = "escalated"


class _FakeAcquire:
    def __init__(self, conn: _FakeOrderConn) -> None:
        self._conn = conn

    async def __aenter__(self):
        return self._conn

    async def __aexit__(self, *_a):
        return False


class _FakePool:
    def __init__(self, conn: _FakeOrderConn) -> None:
        self._conn = conn

    def acquire(self):
        return _FakeAcquire(self._conn)


def test_issue_refund_transactional_guards() -> None:
    now = datetime.now(timezone.utc)
    # Already refunded -> no double refund
    c_dup = _FakeOrderConn(
        {"order_id": "TOM-1003", "customer_name": "M", "item_name": "X", "amount_inr": Decimal("600.00"), "status": "refunded", "purchased_at": now - timedelta(days=2), "notes": ""},
        refund_id=9,
    )
    res_dup = asyncio.run(refund_agent.RefundTools(_FakePool(c_dup)).issue_refund("TOM-1003", 600.0, "dup"))
    assert res_dup["issued"] is False and res_dup["already_refunded"] is True and res_dup["refund_id"] == "9"

    # Outside 30 days -> blocked inside transaction even if LLM asks
    c_old = _FakeOrderConn(
        {"order_id": "TOM-1002", "customer_name": "K", "item_name": "Y", "amount_inr": Decimal("850.00"), "status": "delivered", "purchased_at": now - timedelta(days=45), "notes": ""},
    )
    res_old = asyncio.run(refund_agent.RefundTools(_FakePool(c_old)).issue_refund("TOM-1002", 850.0, "old"))
    assert res_old["issued"] is False and res_old["reason"] == "outside_30_day_window"

    # Over 5000 INR cap -> blocked
    c_big = _FakeOrderConn(
        {"order_id": "TOM-1004", "customer_name": "S", "item_name": "Z", "amount_inr": Decimal("8500.00"), "status": "delivered", "purchased_at": now - timedelta(days=3), "notes": ""},
    )
    res_big = asyncio.run(refund_agent.RefundTools(_FakePool(c_big)).issue_refund("TOM-1004", 8500.0, "big"))
    assert res_big["issued"] is False and res_big["requires_escalation"] is True

    # Valid order -> issued once and clamped to order total
    c_ok = _FakeOrderConn(
        {"order_id": "TOM-1001", "customer_name": "A", "item_name": "W", "amount_inr": Decimal("1200.00"), "status": "delivered", "purchased_at": now - timedelta(days=5), "notes": ""},
    )
    res_ok = asyncio.run(refund_agent.RefundTools(_FakePool(c_ok)).issue_refund("TOM-1001", 9999.0, "ok"))
    assert res_ok == {"issued": True, "refund_id": "77", "order_id": "TOM-1001", "amount_inr": 1200.0}


def test_agent_loop_sends_session_id_and_synthesizes_json_and_handles_max_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime.now(timezone.utc)
    conn = _FakeOrderConn(
        {"order_id": "TOM-1001", "customer_name": "A", "item_name": "Speaker", "amount_inr": Decimal("1200.00"), "status": "delivered", "purchased_at": now - timedelta(days=5), "notes": ""},
    )
    seen_sids: list[str | None] = []
    seen_rfs: list[dict | None] = []
    turn = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        turn["n"] += 1
        seen_sids.append(request.headers.get("x-tomato-session-id"))
        body = json.loads(request.content.decode("utf-8"))
        seen_rfs.append(body.get("response_format"))
        tid = f"trace-turn-{turn['n']}"
        if turn["n"] == 1:
            return httpx.Response(200, headers={"X-Tomato-Trace-Id": tid}, json={"choices": [{"message": {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "lookup_order", "arguments": '{"order_id":"TOM-1001"}'}}]}}]})
        if turn["n"] == 2:
            return httpx.Response(200, headers={"X-Tomato-Trace-Id": tid}, json={"choices": [{"message": {"role": "assistant", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "check_refund_eligibility", "arguments": '{"order_id":"TOM-1001"}'}}]}}]})
        if turn["n"] == 3:
            return httpx.Response(200, headers={"X-Tomato-Trace-Id": tid}, json={"choices": [{"message": {"role": "assistant", "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "issue_refund", "arguments": '{"order_id":"TOM-1001","amount_inr":1200,"reason":"damaged"}'}}]}}]})
        if turn["n"] == 4:
            # Prose finish triggers structured synthesis turn
            return httpx.Response(200, headers={"X-Tomato-Trace-Id": tid}, json={"choices": [{"message": {"role": "assistant", "content": "Refund issued for TOM-1001."}}]})
        if turn["n"] == 5:
            # Simulate upstream rejecting json_schema with 400 -> fallback to json_object
            return httpx.Response(400, headers={"X-Tomato-Trace-Id": tid}, json={"error": {"message": "unsupported"}})
        return httpx.Response(
            200,
            headers={"X-Tomato-Trace-Id": tid},
            json={"choices": [{"message": {"role": "assistant", "content": '{"decision":"approve_refund","amount":1200.0,"reason":"Eligible damaged item refunded."}'}}]},
        )

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        refund_agent.httpx,
        "AsyncClient",
        lambda *a, **kw: orig_client(*a, transport=httpx.MockTransport(_handler), **kw),
    )

    res = asyncio.run(
        refund_agent.run_refund_agent(
            order_id="TOM-1001",
            user_query="Please refund TOM-1001",
            gateway_base_url="http://127.0.0.1:8000",
            tomato_api_key="tmt_fake",
            db_pool=_FakePool(conn),
            session_id="sess-unit-001",
            max_steps=6,
        )
    )
    assert res["status"] == "completed"
    assert res["session_id"] == "sess-unit-001"
    assert res["decision"] == "approve_refund"
    assert res["amount"] == 1200.0
    assert res["refund_id"] == "77"
    assert res["idempotent_replay"] is False
    assert [t["name"] for t in res["tools_called"]] == ["lookup_order", "check_refund_eligibility", "issue_refund"]
    assert len(res["trace_ids"]) == 6
    assert seen_sids == ["sess-unit-001"] * 6
    assert seen_rfs[4]["type"] == "json_schema"
    assert seen_rfs[5]["type"] == "json_object"

    # Max-steps loop always escalates safely without refunding
    def _loop_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"X-Tomato-Trace-Id": "trace-loop"}, json={"choices": [{"message": {"role": "assistant", "tool_calls": [{"id": "c", "type": "function", "function": {"name": "lookup_order", "arguments": '{"order_id":"TOM-1001"}'}}]}}]})

    monkeypatch.setattr(
        refund_agent.httpx,
        "AsyncClient",
        lambda *a, **kw: orig_client(*a, transport=httpx.MockTransport(_loop_handler), **kw),
    )
    c_loop = _FakeOrderConn(
        {"order_id": "TOM-1001", "customer_name": "A", "item_name": "Speaker", "amount_inr": Decimal("1200.00"), "status": "delivered", "purchased_at": now - timedelta(days=5), "notes": ""},
    )
    res_max = asyncio.run(
        refund_agent.run_refund_agent(
            order_id="TOM-1001",
            user_query="Loop",
            gateway_base_url="http://127.0.0.1:8000",
            tomato_api_key="tmt_fake",
            db_pool=_FakePool(c_loop),
            max_steps=2,
        )
    )
    assert res_max["status"] == "max_steps_escalated"
    assert res_max["decision"] == "escalate"
    assert res_max["amount"] == 0.0
    assert res_max["steps_used"] == 2


def test_admin_agent_endpoints_require_auth() -> None:
    cp_app.state.settings = Settings(
        database_url="postgresql://u:p@localhost:5432/db",
        providers_config='[{"name":"groq","url":"https://api.groq.com/openai/v1","api_key_env":"GROQ_API_KEY","default_model":"openai/gpt-oss-20b"}]',
        eval_hooks_enabled=True,
        test_eval_routes_enabled=False,
        admin_api_key="m8-unit-admin-key",
    )
    client = TestClient(cp_app, raise_server_exceptions=False)
    for method, path in (
        ("GET", "/api/admin/agent/orders"),
        ("POST", "/api/admin/agent/orders/reset"),
        ("POST", "/api/admin/agent/refund"),
    ):
        kw = {"json": {"order_id": "TOM-1001"}} if path.endswith("/refund") else {}
        assert client.request(method, path, **kw).status_code == 401
        assert client.request(method, path, headers={"X-Admin-Key": "wrong"}, **kw).status_code == 401


def test_trace_worker_insert_jsonb_cast_matches_redacted_counts() -> None:
    tw_src = (ROOT_DIR / "trace_worker" / "app" / "main.py").read_text(encoding="utf-8")
    assert "$28, $29::jsonb, $30" in tw_src
    assert "$28::jsonb" not in tw_src
