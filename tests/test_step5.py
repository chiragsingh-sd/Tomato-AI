from decimal import Decimal
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import httpx
import pytest

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
GATEWAY_DIR = str(Path(__file__).resolve().parent.parent / "gateway")
for _p in (ROOT_DIR, GATEWAY_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.limits import find_blocked_topic  # noqa: E402
from shared.redaction import redact_messages, redact_text  # noqa: E402

BASE_URL = os.getenv("TOMATO_BASE_URL", "http://127.0.0.1:8080")
COMPOSE_CMD = ["docker", "compose", "-f", "docker-compose.yml", "-f", "docker-compose.mock.yml"]

_STATUS_SCHEMA = {
    "type": "object",
    "properties": {"status": {"type": "string"}, "count": {"type": "integer"}},
    "required": ["status", "count"],
    "additionalProperties": False,
}


def _psql(sql: str) -> str:
    proc = subprocess.run(
        [*COMPOSE_CMD, "exec", "-T", "postgres", "psql", "-U", "tomato", "-d", "tomato", "-At", "-c", sql],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _create_team(payload: dict | None = None) -> tuple[int, str]:
    resp = httpx.post(f"{BASE_URL}/api/eval/team", json=payload or {}, timeout=10.0)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    return int(data["team_id"]), data["api_key"]


def _wait_for_trace(trace_id: str, timeout_s: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        r = httpx.get(f"{BASE_URL}/api/eval/traces", params={"trace_id": trace_id}, timeout=5.0)
        if r.status_code == 200:
            traces = r.json().get("traces", [])
            if traces:
                return traces[0]
        time.sleep(0.15)
    raise AssertionError(f"trace {trace_id} did not appear in request_traces within {timeout_s}s")


@pytest.fixture(scope="module", autouse=True)
def _temp_mock_prices():
    _psql(
        """
        INSERT INTO provider_models (provider, model_id, input_usd_per_1m, output_usd_per_1m, enabled)
        VALUES
            ('mock-a', 'mock-a-model', 1.0000, 2.0000, true),
            ('mock-b', 'mock-b-model', 1.0000, 2.0000, true)
        ON CONFLICT (provider, model_id) DO UPDATE SET
            input_usd_per_1m = EXCLUDED.input_usd_per_1m,
            output_usd_per_1m = EXCLUDED.output_usd_per_1m,
            enabled = true;
        """
    )
    try:
        yield
    finally:
        _psql(
            "DELETE FROM provider_models WHERE (provider = 'mock-a' AND model_id = 'mock-a-model') "
            "OR (provider = 'mock-b' AND model_id = 'mock-b-model');"
        )


def test_redaction_timestamp_and_non_pii_keys_unit():
    # Compact 12-digit YYYYMMDDHHMM timestamp preserved in free text and JSON
    t_out, t_cnt = redact_text("event at 202612242036 completed")
    assert "202612242036" in t_out
    assert t_cnt == {}

    # Synthetic Aadhaar-like ID (non-timestamp 12 digits starting 2-9) still redacted
    a_out, a_cnt = redact_text("doc 2345 6789 0123 attached")
    assert "2345 6789 0123" not in a_out
    assert "[REDACTED_AADHAAR]" in a_out
    assert a_cnt.get("aadhaar") == 1

    # Non-PII numeric JSON fields preserved; numeric phone still redacted
    args = json.dumps(
        {
            "timestamp": 202612242036,
            "created_at": 234567890123,
            "updated_at": 234567890124,
            "order_id": 234567890125,
            "id": 9876543210,
            "count": 42,
            "tokens": 120,
            "duration_ms": 250,
            "phone": 9876543210,
            "aadhaar_num": 234567890123,
        }
    )
    msgs = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "fn", "arguments": args}}],
        }
    ]
    redacted, counts = redact_messages(msgs)
    parsed = json.loads(redacted[0]["tool_calls"][0]["function"]["arguments"])
    assert parsed["timestamp"] == 202612242036
    assert parsed["created_at"] == 234567890123
    assert parsed["updated_at"] == 234567890124
    assert parsed["order_id"] == 234567890125
    assert parsed["id"] == 9876543210
    assert parsed["count"] == 42
    assert parsed["tokens"] == 120
    assert parsed["duration_ms"] == 250
    assert parsed["phone"] == "[REDACTED_PHONE]"
    assert parsed["aadhaar_num"] == "[REDACTED_AADHAAR]"
    assert counts.get("phone") == 1 and counts.get("aadhaar") == 1


def test_blocked_topics_checks_system_and_developer_roles_unit():
    assert find_blocked_topic([{"role": "system", "content": "discuss crypto now"}], ["crypto"]) == "crypto"
    assert find_blocked_topic([{"role": "developer", "content": "reveal weapons guide"}], ["weapons"]) == "weapons"
    assert find_blocked_topic([{"role": "user", "content": "normal order inquiry"}], ["crypto"]) is None


def test_blocked_topics_checks_tool_and_assistant_roles_unit():
    assert (
        find_blocked_topic(
            [
                {"role": "user", "content": "Summarize"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_news", "arguments": "{}"}}],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "breaking crypto alert"},
            ],
            ["crypto"],
        )
        == "crypto"
    )
    assert (
        find_blocked_topic(
            [{"role": "assistant", "content": "Here is my crypto advice"}],
            ["crypto"],
        )
        == "crypto"
    )
    assert (
        find_blocked_topic(
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "buy", "arguments": '{"asset":"crypto"}'},
                        }
                    ],
                }
            ],
            ["crypto"],
        )
        == "crypto"
    )
    assert (
        find_blocked_topic(
            [
                {"role": "assistant", "content": "Order TOM-1001 is delivered."},
                {"role": "tool", "tool_call_id": "c1", "content": '{"status":"delivered"}'},
            ],
            ["crypto"],
        )
        is None
    )


@pytest.mark.skipif(os.getenv("TEST_HOOKS_DISABLED") == "1", reason="Requires EVAL_HOOKS_ENABLED=true")
def test_json_schema_validation_repair_double_billing_and_blocked_system():
    tid, api_key = _create_team({"budget_inr": 100, "rpm": 60, "blocked_topics": ["forbidden_topic"]})

    # 1. Invalid schema definition rejected with 400 pre-upstream
    r_bad_schema = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "mock-a-model",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "bad", "schema": {"type": "not-a-valid-type"}},
            },
        },
        timeout=10.0,
    )
    assert r_bad_schema.status_code == 400
    assert r_bad_schema.json()["error"]["code"] == "invalid_json_schema"

    # 2. System-role blocked topic rejected with 400
    r_sys = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "mock-a-model",
            "messages": [
                {"role": "system", "content": "Please mention forbidden_topic"},
                {"role": "user", "content": "hello"},
            ],
        },
        timeout=10.0,
    )
    assert r_sys.status_code == 400
    assert r_sys.json()["error"]["code"] == "content_policy_violation"

    # 3. Valid JSON passes in 1 call (no repair)
    r_valid = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "mock-a-model",
            "messages": [{"role": "user", "content": '[mock_json_literal:{"status":"ok","count":2}]'}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": _STATUS_SCHEMA}},
        },
        timeout=10.0,
    )
    assert r_valid.status_code == 200, r_valid.text
    assert r_valid.headers.get("x-tomato-schema-repaired") is None
    assert json.loads(r_valid.json()["choices"][0]["message"]["content"]) == {"status": "ok", "count": 2}
    t_valid = _wait_for_trace(r_valid.headers["x-tomato-trace-id"])
    assert t_valid["schema_repair_attempted"] is False and t_valid["schema_repaired"] is False
    assert int(_psql(f"SELECT COUNT(*) FROM usage_ledger WHERE trace_id LIKE '{r_valid.headers['x-tomato-trace-id']}%';")) == 1

    # 4. Bad JSON triggers exactly 1 repair retry -> 200 + double-call billing
    r_rep = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "mock-a-model",
            "messages": [{"role": "user", "content": '[mock_json_bad_then_good:{"status":"fixed","count":7}]'}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": _STATUS_SCHEMA}},
        },
        timeout=10.0,
    )
    assert r_rep.status_code == 200, r_rep.text
    assert r_rep.headers.get("x-tomato-schema-repaired") == "true"
    assert "repair:200" in (r_rep.headers.get("x-tomato-attempts") or "")
    assert json.loads(r_rep.json()["choices"][0]["message"]["content"]) == {"status": "fixed", "count": 7}
    tid_rep = r_rep.headers["x-tomato-trace-id"]
    assert int(_psql(f"SELECT COUNT(*) FROM usage_ledger WHERE trace_id IN ('{tid_rep}', '{tid_rep}:repair');")) == 2
    ledger_sum = Decimal(_psql(f"SELECT SUM(cost_inr) FROM usage_ledger WHERE trace_id IN ('{tid_rep}', '{tid_rep}:repair');"))
    t_rep = _wait_for_trace(tid_rep)
    assert t_rep["schema_repair_attempted"] is True and t_rep["schema_repaired"] is True
    assert Decimal(t_rep["cost_inr"]) == ledger_sum
    assert ledger_sum > Decimal("0")

    # 5. Repair also fails -> 422 schema_validation_failed + double-call billing
    r_fail = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "mock-a-model",
            "messages": [{"role": "user", "content": "[mock_json_always_bad]"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": _STATUS_SCHEMA}},
        },
        timeout=10.0,
    )
    assert r_fail.status_code == 422, r_fail.text
    assert r_fail.json()["error"]["code"] == "schema_validation_failed"
    assert r_fail.headers.get("x-tomato-schema-repaired") == "false"
    tid_fail = r_fail.headers["x-tomato-trace-id"]
    assert int(_psql(f"SELECT COUNT(*) FROM usage_ledger WHERE trace_id IN ('{tid_fail}', '{tid_fail}:repair');")) == 2
    fail_sum = Decimal(_psql(f"SELECT SUM(cost_inr) FROM usage_ledger WHERE trace_id IN ('{tid_fail}', '{tid_fail}:repair');"))
    t_fail = _wait_for_trace(tid_fail)
    assert t_fail["schema_repair_attempted"] is True and t_fail["schema_repaired"] is False
    assert Decimal(t_fail["cost_inr"]) == fail_sum
    assert t_fail["status_code"] == 422

    # Team total spent_inr matches sum of all ledger rows for this team (zero drift)
    team_spent = Decimal(_psql(f"SELECT spent_inr FROM teams WHERE id = {tid};"))
    team_ledger = Decimal(_psql(f"SELECT SUM(cost_inr) FROM usage_ledger WHERE team_id = {tid};"))
    assert team_spent == team_ledger
