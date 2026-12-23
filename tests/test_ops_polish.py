"""Ops polish tests: Stage 6B eval assertion helpers and stage6b_guardrails.jsonl integration."""

from decimal import Decimal
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.runner import evaluate_assertions, parse_sse_events  # noqa: E402

BASE_URL = os.getenv("TEST_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
POSTGRES_USER = os.getenv("POSTGRES_USER", "tomato")
POSTGRES_DB = os.getenv("POSTGRES_DB", "tomato")
GUARDRAILS_DATASET = REPO_ROOT / "evals" / "datasets" / "stage6b_guardrails.jsonl"


def _psql(sql: str) -> str:
    res = subprocess.run(
        [
            "docker",
            "compose",
            "-f",
            "docker-compose.yml",
            "-f",
            "docker-compose.mock.yml",
            "exec",
            "-T",
            "postgres",
            "psql",
            "-U",
            POSTGRES_USER,
            "-d",
            POSTGRES_DB,
            "-t",
            "-A",
            "-c",
            sql,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


@pytest.fixture
def _seed_mock_prices():
    if os.getenv("TEST_HOOKS_DISABLED") == "1":
        yield
        return
    _psql(
        """
        INSERT INTO provider_models (provider, model_id, input_usd_per_1m, output_usd_per_1m, enabled)
        VALUES
            ('mock-a', 'mock-a-model', 1.0000, 2.0000, true),
            ('mock-b', 'mock-b-model', 1.0000, 2.0000, true)
        ON CONFLICT (provider, model_id) DO UPDATE SET
            input_usd_per_1m = EXCLUDED.input_usd_per_1m,
            output_usd_per_1m = EXCLUDED.output_usd_per_1m,
            enabled = EXCLUDED.enabled;
        """
    )
    try:
        yield
    finally:
        _psql("DELETE FROM provider_models WHERE (provider = 'mock-a' AND model_id = 'mock-a-model') OR (provider = 'mock-b' AND model_id = 'mock-b-model');")


def test_ops_polish_assertion_helpers_unit():
    # stream_done: false fails if [DONE] received; passes when absent; stream_error_code matches
    sse_err, done_err = parse_sse_events(
        b'data: {"error":{"message":"blocked","type":"invalid_request_error","code":"output_policy_violation"}}\n\n'
    )
    assert done_err is False
    assert (
        evaluate_assertions(
            {"stream_done": False, "stream_error_code": "output_policy_violation"},
            status_code=200,
            headers={"content-type": "text/event-stream"},
            json_body=None,
            sse_events=sse_err,
            sse_saw_done=done_err,
        )
        == []
    )
    assert (
        len(
            evaluate_assertions(
                {"stream_done": False},
                status_code=200,
                headers={"content-type": "text/event-stream"},
                json_body=None,
                sse_events=sse_err,
                sse_saw_done=True,
            )
        )
        == 1
    )
    assert (
        len(
            evaluate_assertions(
                {"stream_error_code": "other_code"},
                status_code=200,
                headers={"content-type": "text/event-stream"},
                json_body=None,
                sse_events=sse_err,
                sse_saw_done=False,
            )
        )
        == 1
    )
    # Non-SSE response still fails stream_error_code explicitly
    assert (
        len(
            evaluate_assertions(
                {"stream_error_code": "output_policy_violation"},
                status_code=200,
                headers={"content-type": "application/json"},
                json_body={},
                sse_events=None,
            )
        )
        == 1
    )

    # json_contains / json_not_contains / raw_body_not_contains
    body = {"choices": [{"message": {"content": "ok [REDACTED_API_KEY]"}}]}
    assert (
        evaluate_assertions(
            {
                "json_contains": {"choices.0.message.content": ["[REDACTED_API_KEY]"]},
                "json_not_contains": {"choices.0.message.content": "tmt_Secret123"},
                "raw_body_not_contains": ["tmt_Secret123"],
            },
            status_code=200,
            headers={},
            json_body=body,
            raw_body_text=json.dumps(body),
        )
        == []
    )
    leak_fails = evaluate_assertions(
        {
            "json_contains": {"choices.0.message.content": "MISSING"},
            "json_not_contains": {"choices.0.message.content": "REDACTED"},
            "raw_body_not_contains": ["[REDACTED_API_KEY]"],
        },
        status_code=200,
        headers={},
        json_body=body,
        raw_body_text=json.dumps(body),
    )
    assert len(leak_fails) == 3


@pytest.mark.skipif(os.getenv("TEST_HOOKS_DISABLED") == "1", reason="Requires EVAL_HOOKS_ENABLED=true")
def test_stage6b_guardrails_eval_dataset_integration(_seed_mock_prices, tmp_path: Path):
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "evals.runner",
            "--dataset",
            str(GUARDRAILS_DATASET),
            "--base-url",
            BASE_URL,
            "--mode",
            "mock",
            "--output-dir",
            str(tmp_path),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    json_files = list(tmp_path.glob("*.json"))
    md_files = list(tmp_path.glob("*.md"))
    assert len(json_files) == 1 and len(md_files) == 1

    raw_json = json_files[0].read_text(encoding="utf-8")
    md_text = md_files[0].read_text(encoding="utf-8")
    report = json.loads(raw_json)
    s = report["summary"]
    assert s["total"] == 5
    assert s["executed"] == 5
    assert s["passed"] == 5
    assert s["skipped"] == 0
    assert s["pass_rate"] == 1.0
    assert Decimal(s["total_cost_inr"]) > Decimal("0")

    for forbidden in ("tmt_", "evalout@example.com", "CONFIDENTIAL_BANANA_99", "SECRETWORD"):
        assert forbidden not in raw_json
        assert forbidden not in md_text
