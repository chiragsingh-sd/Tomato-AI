"""Stage 6A tests: automated eval runner unit, mock-stack integration, and hooks-disabled checks."""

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

from evals.runner import (  # noqa: E402
    EvalCaseResult,
    EvalStepResult,
    build_report_dict,
    check_thresholds,
    evaluate_assertions,
    load_dataset,
    parse_sse_events,
    percentile_nearest_rank,
    render_markdown_report,
    run_eval,
    strip_mock_headers,
    summarize_results,
)

BASE_URL = os.getenv("TEST_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
POSTGRES_USER = os.getenv("POSTGRES_USER", "tomato")
POSTGRES_DB = os.getenv("POSTGRES_DB", "tomato")
DATASET_PATH = REPO_ROOT / "evals" / "datasets" / "stage6a_core.jsonl"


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


def test_dataset_loader_validates_jsonl_and_required_fields(tmp_path: Path):
    cases = load_dataset(DATASET_PATH)
    assert len(cases) == 12
    assert len({c["id"] for c in cases}) == 12

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not-json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        load_dataset(bad_json)

    missing_steps = tmp_path / "missing.jsonl"
    missing_steps.write_text(json.dumps({"id": "c1", "category": "x", "steps": []}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="steps"):
        load_dataset(missing_steps)

    dup_id = tmp_path / "dup.jsonl"
    row = json.dumps(
        {
            "id": "same",
            "category": "x",
            "steps": [{"name": "s1", "request": {"method": "POST", "path": "/v1/chat/completions"}}],
        }
    )
    dup_id.write_text(f"{row}\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_dataset(dup_id)


def test_assertion_evaluator_stream_usage_tool_calls_and_decimal_cost():
    raw_sse = (
        b'data: {"choices":[{"index":0,"delta":{"content":"hi","tool_calls":[{"index":0,"id":"c1","function":{"name":"lookup","arguments":"{\\"order_id\\":"}}]},"finish_reason":null}],"usage":null}\n\n'
        b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"TOM-1\\"}"}}]},"finish_reason":"tool_calls"}]}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}\n\n'
        b"data: [DONE]\n\n"
    )
    events, saw_done = parse_sse_events(raw_sse)
    assert saw_done is True

    # Null usage must NOT be counted as a usage chunk; fragmented JSON args must reassemble
    failures = evaluate_assertions(
        {
            "status": 200,
            "stream_done": True,
            "stream_has_text": True,
            "stream_usage_chunks": 1,
            "tool_calls_finish_reason": "tool_calls",
            "tool_calls_valid_json": True,
            "trace_cost_equals_usage_delta": True,
        },
        status_code=200,
        headers={"content-type": "text/event-stream"},
        json_body=None,
        sse_events=events,
        sse_saw_done=saw_done,
        trace={"cost_inr": "0.123456"},
        usage_delta_inr=Decimal("0.123456"),
    )
    assert failures == []

    # Cost mismatch caught with Decimal precision
    mismatch = evaluate_assertions(
        {"trace_cost_equals_usage_delta": True},
        status_code=200,
        headers={},
        json_body={},
        trace={"cost_inr": "0.123457"},
        usage_delta_inr=Decimal("0.123456"),
    )
    assert len(mismatch) == 1 and "0.123457" in mismatch[0]

    # Missing usage_delta_inr must fail explicitly instead of silently skipping
    missing_delta = evaluate_assertions(
        {"trace_cost_equals_usage_delta": True},
        status_code=200,
        headers={},
        json_body={},
        trace={"cost_inr": "0"},
        usage_delta_inr=None,
    )
    assert len(missing_delta) == 1 and "delta" in missing_delta[0].lower()

    # Stream-only assertion on non-SSE response must fail explicitly
    non_sse = evaluate_assertions(
        {"stream_done": True},
        status_code=200,
        headers={"content-type": "application/json"},
        json_body={"ok": True},
        sse_events=None,
    )
    assert len(non_sse) == 1 and "SSE" in non_sse[0]


def test_percentiles_summary_skip_math_and_thresholds():
    assert percentile_nearest_rank([], 50) is None
    assert percentile_nearest_rank([42], 95) == 42
    assert percentile_nearest_rank([10, 20, 30, 40, 50], 50) == 30
    assert percentile_nearest_rank([10, 20, 30, 40, 50], 95) == 50

    # All skipped -> executed == 0 -> pass_rate == 0.0 -> threshold fails
    skipped_only = [EvalCaseResult(case_id="a", category="x", status="skipped", skip_reason="mock_only")]
    s0 = summarize_results(skipped_only)
    assert s0["total"] == 1 and s0["executed"] == 0 and s0["skipped"] == 1 and s0["pass_rate"] == 0.0
    assert check_thresholds(s0, min_pass_rate=0.0) != []

    # Skipped cases never inflate pass_rate
    mixed = [
        EvalCaseResult(
            case_id="p",
            category="c",
            status="passed",
            steps=[EvalStepResult(name="s", status="passed", latency_ms=100, cost_inr=Decimal("0.50"))],
            cost_inr=Decimal("0.50"),
        ),
        EvalCaseResult(
            case_id="f",
            category="c",
            status="failed",
            steps=[EvalStepResult(name="s", status="failed", latency_ms=200, cost_inr=Decimal("0.25"))],
            cost_inr=Decimal("0.25"),
        ),
        EvalCaseResult(case_id="sk", category="c", status="skipped", skip_reason="skip"),
    ]
    sm = summarize_results(mixed)
    assert sm["executed"] == 2 and sm["passed"] == 1 and sm["failed"] == 1 and sm["skipped"] == 1
    assert sm["pass_rate"] == 0.5
    assert Decimal(sm["total_cost_inr"]) == Decimal("0.75")
    assert check_thresholds(sm, min_pass_rate=0.5, max_p95_ms=250, max_cost_inr=Decimal("0.75")) == []
    assert len(check_thresholds(sm, min_pass_rate=0.6)) == 1
    assert len(check_thresholds(sm, min_pass_rate=0.5, max_p95_ms=150)) == 1
    assert len(check_thresholds(sm, min_pass_rate=0.5, max_cost_inr=Decimal("0.50"))) == 1


def test_live_mode_requires_confirm_and_strips_mock_headers(tmp_path: Path):
    code, report, _j, _m = run_eval(
        dataset_path=DATASET_PATH,
        base_url=BASE_URL,
        mode="live",
        confirm_live=False,
        api_key=None,
        output_dir=tmp_path,
        reset_state=False,
        trace_timeout_s=5.0,
        min_pass_rate=1.0,
        max_p95_ms=None,
        max_cost_inr=None,
    )
    assert code == 1 and report == {}

    stripped = strip_mock_headers(
        {"X-Mock-Fail-Map": "mock-a=503", "x-mock-delay-ms": "200", "Content-Type": "application/json"}
    )
    assert stripped == {"Content-Type": "application/json"}


def test_report_redacts_secrets_and_pii():
    fake_key = "tmt_" + "ReportSecret999"
    fake_email = "reportuser@example.com"
    case = EvalCaseResult(
        case_id="leak_test",
        category="privacy",
        status="failed",
        failures=[f"Unexpected error echoing {fake_key} and {fake_email}"],
        steps=[
            EvalStepResult(
                name="s1",
                status="failed",
                failures=[f"detail {fake_key} {fake_email}"],
            )
        ],
    )
    summary = summarize_results([case])
    report = build_report_dict(
        run_id="unit-run",
        mode="mock",
        dataset_path="dummy.jsonl",
        base_url="http://127.0.0.1:8080",
        summary=summary,
        threshold_failures=[f"bad {fake_key}"],
        case_results=[case],
    )
    json_blob = json.dumps(report)
    md_blob = render_markdown_report(report)
    for text in (json_blob, md_blob):
        assert fake_key not in text
        assert fake_email not in text
        assert "[REDACTED_API_KEY]" in text
        assert "[REDACTED_EMAIL]" in text


@pytest.mark.skipif(
    os.getenv("TEST_HOOKS_DISABLED") == "1",
    reason="Requires EVAL_HOOKS_ENABLED=true",
)
def test_eval_runner_integration_repeat_run_idempotent(_seed_mock_prices, tmp_path: Path):
    for run_num in (1, 2):
        out_dir = tmp_path / f"run_{run_num}"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "evals.runner",
                "--dataset",
                str(DATASET_PATH),
                "--base-url",
                BASE_URL,
                "--mode",
                "mock",
                "--output-dir",
                str(out_dir),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, f"run {run_num} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        json_files = list(out_dir.glob("*.json"))
        md_files = list(out_dir.glob("*.md"))
        assert len(json_files) == 1 and len(md_files) == 1

        report = json.loads(json_files[0].read_text(encoding="utf-8"))
        md_text = md_files[0].read_text(encoding="utf-8")
        s = report["summary"]
        assert s["total"] == 12
        assert s["executed"] == 12
        assert s["skipped"] == 0
        assert s["passed"] == 12
        assert s["pass_rate"] == 1.0
        assert Decimal(s["total_cost_inr"]) > Decimal("0")

        raw_json = json_files[0].read_text(encoding="utf-8")
        for forbidden in ("tmt_", "evaluser@example.com", "9876543210", "4111 1111 1111 1111", "123-45-6789", "ABCDE1234F", "2345 6789 0123"):
            assert forbidden not in raw_json
            assert forbidden not in md_text


@pytest.mark.skipif(
    os.getenv("TEST_HOOKS_DISABLED") != "1",
    reason="Run separately with EVAL_HOOKS_ENABLED=false and TEST_HOOKS_DISABLED=1",
)
def test_eval_runner_hooks_disabled_clean_error_when_disabled(tmp_path: Path):
    env = os.environ.copy()
    env.pop("EVAL_API_KEY", None)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "evals.runner",
            "--dataset",
            str(DATASET_PATH),
            "--base-url",
            BASE_URL,
            "--mode",
            "mock",
            "--output-dir",
            str(tmp_path),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0
    assert "Traceback" not in proc.stderr
    assert "EVAL_HOOKS_ENABLED" in proc.stderr or "Eval hooks unavailable" in proc.stderr
