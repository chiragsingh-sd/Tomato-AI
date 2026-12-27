"""Focused unit tests for M6b eval-runner defects and Render GATEWAY_INTERNAL_URL fix."""

from __future__ import annotations

import asyncio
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
for _p in (str(ROOT_DIR), str(CP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evals import runner  # noqa: E402
from render.supervisor import DEFAULT_GATEWAY_INTERNAL_URL, build_child_env  # noqa: E402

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

_saved_app_mods = {k: v for k, v in sys.modules.items() if k == "app" or k.startswith("app.")}
for _k in list(_saved_app_mods):
    sys.modules.pop(_k, None)
if str(CP_DIR) in sys.path:
    sys.path.remove(str(CP_DIR))
sys.path.insert(0, str(CP_DIR))

from app.config import Settings  # noqa: E402
from app.main import app as cp_app  # noqa: E402

for _k in [k for k in sys.modules if k == "app" or k.startswith("app.")]:
    sys.modules.pop(_k, None)
sys.modules.update(_saved_app_mods)


def test_percentile_nearest_rank_exact_values_and_guards() -> None:
    vals = [120, 40, 200, 10, 90, 150, 30, 180, 60, 110, 20, 140, 80, 190, 50, 170, 70, 160, 100, 130]
    p50 = runner.percentile_nearest_rank(vals, 50)
    p95 = runner.percentile_nearest_rank(vals, 95)
    assert p50 == 100
    assert p95 == 190
    assert p95 >= p50 > min(vals)

    assert runner.percentile_nearest_rank([], 50) is None
    assert runner.percentile_nearest_rank([42], 50) == 42
    assert runner.percentile_nearest_rank([42], 95) == 42
    assert runner.percentile_nearest_rank([10, 20, 30], 0) == 10

    for bad in (-1, 101, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            runner.percentile_nearest_rank([10, 20], bad)  # type: ignore[arg-type]


def test_cost_per_1k_requests_and_summary_aggregation() -> None:
    # Formula: (total_cost_inr / non_error_count) * 1000 quantized to 6 decimal places
    assert runner.compute_cost_per_1k_requests(Decimal("0.012345"), 4) == "3.086250"
    assert runner.compute_cost_per_1k_requests(Decimal("0.005000"), 2) == "2.500000"
    assert runner.compute_cost_per_1k_requests(Decimal("0.000000"), 0) is None
    assert runner.compute_cost_per_1k_requests(Decimal("0.100000"), 0) is None

    cells = [
        {
            "prompt_version": 1,
            "model": "m1",
            "total": 4,
            "passed": 2,
            "failed": 0,
            "errors": 2,
            "accuracy": 0.5,
            "p95_ms": 120,
            "total_cost_inr": "0.004000",
            "cost_per_1k_requests": "2.000000",
        },
        {
            "prompt_version": 2,
            "model": "m1",
            "total": 4,
            "passed": 0,
            "failed": 0,
            "errors": 4,
            "accuracy": 0.0,
            "p95_ms": None,
            "total_cost_inr": "0.000000",
            "cost_per_1k_requests": None,
        },
    ]
    summary = runner.summarize_matrix_cells(cells, [1, 2], ["m1"])
    assert summary["total_cases"] == 8
    assert summary["total_errors"] == 6
    assert summary["total_non_error"] == 2
    assert summary["total_cost_inr"] == "0.004000"
    # Divides by non-error count (2), NOT total cases (8)
    assert summary["cost_per_1k_requests"] == "2.000000"
    assert summary["best_accuracy"]["cost_per_1k_requests"] == "2.000000"

    all_err_summary = runner.summarize_matrix_cells([cells[1]], [2], ["m1"])
    assert all_err_summary["cost_per_1k_requests"] is None
    assert all_err_summary["best_accuracy"] is None
    assert all_err_summary["lowest_cost"] is None
    assert all_err_summary["fastest_p95"] is None
    assert len(all_err_summary["cells_with_errors"]) == 1

    # Partial-error cell vs all-error cell with lower p95/cost: all-error cell MUST be excluded!
    mixed_cells = [
        {**cells[0], "p95_ms": 500, "total_cost_inr": "0.010000"},
        {**cells[1], "p95_ms": 100, "total_cost_inr": "0.000000"},
    ]
    mixed_summary = runner.summarize_matrix_cells(mixed_cells, [1, 2], ["m1"])
    assert mixed_summary["fastest_p95"]["prompt_version"] == 1
    assert mixed_summary["fastest_p95"]["has_errors"] is True
    assert mixed_summary["lowest_cost"]["prompt_version"] == 1
    assert mixed_summary["best_accuracy"]["prompt_version"] == 1
    assert len(mixed_summary["cells_with_errors"]) == 2


def test_matrix_eval_retries_429_and_503_with_backoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds = tmp_path / "retry.jsonl"
    ds.write_text(
        json.dumps(
            {
                "case_id": "r1",
                "variables": {"order_id": "ORD-1"},
                "messages": [{"role": "user", "content": "Ack ORD-1"}],
                "expect": {"non_empty": True, "contains_ci": ["ORD-1"]},
            }
        ),
        encoding="utf-8",
    )
    seq = [
        httpx.Response(429, headers={"Retry-After": "0.05"}, json={"error": {"code": "rate_limit"}}),
        httpx.Response(503, json={"error": {"code": "providers_busy"}}),
        httpx.Response(
            200,
            headers={"X-Tomato-Trace-Id": "tr-retry-ok"},
            json={
                "choices": [{"message": {"content": "ORD-1 ok"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        ),
    ]
    calls = {"n": 0}

    async def _handler(_request: httpx.Request) -> httpx.Response:
        resp = seq[calls["n"]]
        calls["n"] += 1
        return resp

    orig_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        runner.httpx,
        "AsyncClient",
        lambda *a, **kw: orig_async_client(*a, transport=httpx.MockTransport(_handler), **kw),
    )
    report = asyncio.run(
        runner.run_matrix_eval_async(
            dataset_path=ds,
            base_url="http://127.0.0.1:8000",
            api_key="tmt_fake_key",
            prompt_name="p",
            prompt_versions=[1],
            models=["m1"],
            max_transient_retries=2,
            retry_base_backoff_s=0.01,
        )
    )
    assert calls["n"] == 3
    cell = report["cells"][0]
    assert cell["passed"] == 1
    assert cell["errors"] == 0
    assert cell["has_errors"] is False
    assert cell["cases"][0]["attempts"] == 3


def test_run_status_classification_all_and_partial_errors() -> None:
    all_err_cells = [
        {
            "total": 2,
            "errors": 2,
            "cases": [
                {"status": "error", "failures": ["ConnectError"]},
                {"status": "error", "failures": ["ConnectError"]},
            ],
        }
    ]
    st, err = runner.classify_eval_run_outcome(all_err_cells)
    assert st == "failed"
    assert err == "All 2 cases errored (ConnectError: 2)"

    partial_cells = [
        {
            "total": 2,
            "errors": 1,
            "cases": [
                {"status": "passed", "failures": []},
                {"status": "error", "failures": ["HTTP 429"]},
            ],
        }
    ]
    st2, err2 = runner.classify_eval_run_outcome(partial_cells)
    assert st2 == "completed"
    assert err2 == "1 of 2 cases errored (HTTP 429: 1)"

    clean_cells = [{"total": 2, "errors": 0, "cases": [{"status": "passed"}, {"status": "failed"}]}]
    assert runner.classify_eval_run_outcome(clean_cells) == ("completed", None)


def test_matrix_eval_connect_error_and_partial_and_percentiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds = tmp_path / "mini_live.jsonl"
    rows = [
        {
            "case_id": f"c{i}",
            "variables": {"order_id": f"ORD-{i}"},
            "max_tokens": 120,
            "messages": [{"role": "user", "content": f"Ack ORD-{i}"}],
            "expect": {"non_empty": True, "contains_ci": [f"ORD-{i}"], "max_chars": 200},
        }
        for i in range(1, 5)
    ]
    ds.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    # 1) All ConnectError -> failed with concise error and None cost_per_1k_requests
    def _fail_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    orig_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        runner.httpx,
        "AsyncClient",
        lambda *a, **kw: orig_async_client(*a, transport=httpx.MockTransport(_fail_handler), **kw),
    )
    report_fail = asyncio.run(
        runner.run_matrix_eval_async(
            dataset_path=ds,
            base_url="http://127.0.0.1:8000",
            api_key="tmt_fake_key",
            prompt_name="refund-triage",
            prompt_versions=[1],
            models=["m1"],
        )
    )
    status_fail, err_fail = runner.classify_eval_run_outcome(report_fail["cells"])
    assert status_fail == "failed"
    assert err_fail == "All 4 cases errored (ConnectError: 4)"
    assert "tmt_fake_key" not in err_fail
    assert report_fail["cells"][0]["cost_per_1k_requests"] is None
    assert report_fail["summary"]["cost_per_1k_requests"] is None

    # 2) Clean run with deterministic varied latencies verifies p50/p95 use 50/95 (not 0.50/0.95)
    delays = [0.005, 0.040, 0.090, 0.180]
    seen_max_tokens: list[int | None] = []
    call_idx = {"n": 0}

    async def _ok_handler(request: httpx.Request) -> httpx.Response:
        idx = call_idx["n"]
        call_idx["n"] += 1
        await asyncio.sleep(delays[idx])
        body = json.loads(request.content.decode("utf-8"))
        seen_max_tokens.append(body.get("max_tokens"))
        return httpx.Response(
            200,
            headers={"X-Tomato-Trace-Id": f"trace-{idx + 1}"},
            json={
                "choices": [{"message": {"content": f"Acknowledged ORD-{idx + 1}"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    async def _fake_cost(_trace_id: str) -> tuple[Decimal, int]:
        return Decimal("0.002500"), 15

    monkeypatch.setattr(
        runner.httpx,
        "AsyncClient",
        lambda *a, **kw: orig_async_client(*a, transport=httpx.MockTransport(_ok_handler), **kw),
    )
    report_ok = asyncio.run(
        runner.run_matrix_eval_async(
            dataset_path=ds,
            base_url="http://127.0.0.1:8000",
            api_key="tmt_fake_key",
            prompt_name="refund-triage",
            prompt_versions=[1],
            models=["m1"],
            cost_lookup_fn=_fake_cost,
        )
    )
    cell = report_ok["cells"][0]
    assert seen_max_tokens == [120, 120, 120, 120]
    assert cell["passed"] == 4
    assert cell["errors"] == 0
    case_lats = sorted(c["latency_ms"] for c in cell["cases"])
    # For 4 sorted items, nearest-rank p50 = item[1], p95 = item[3] (0.50/0.95 bug returned item[0] for both!)
    assert cell["p50_ms"] == case_lats[1]
    assert cell["p95_ms"] == case_lats[3]
    assert cell["p95_ms"] >= cell["p50_ms"] > case_lats[0]
    assert cell["total_cost_inr"] == "0.010000"
    assert cell["cost_per_1k_requests"] == "2.500000"
    assert cell["total_tokens"] == 60
    assert runner.classify_eval_run_outcome(report_ok["cells"]) == ("completed", None)


def test_admin_datasets_endpoint_auth_and_path_traversal() -> None:
    cp_app.state.settings = Settings(
        database_url="postgresql://u:p@localhost:5432/db",
        providers_config='[{"name":"groq","url":"https://api.groq.com/openai/v1","api_key_env":"GROQ_API_KEY","default_model":"openai/gpt-oss-20b"}]',
        eval_hooks_enabled=True,
        test_eval_routes_enabled=False,
        admin_api_key="unit-admin-secret",
        evals_datasets_dir=str(ROOT_DIR / "evals" / "datasets"),
    )
    client = TestClient(cp_app, raise_server_exceptions=False)

    assert client.get("/api/admin/evals/datasets").status_code == 401
    assert client.get("/api/admin/evals/datasets", headers={"X-Admin-Key": "wrong"}).status_code == 401

    r = client.get("/api/admin/evals/datasets", headers={"X-Admin-Key": "unit-admin-secret"})
    assert r.status_code == 200, r.text
    by_name = {d["name"]: d for d in r.json()["datasets"]}
    assert "prompt_matrix.jsonl" in by_name
    assert by_name["prompt_matrix.jsonl"]["mock_only"] is True
    assert by_name["prompt_matrix.jsonl"]["case_count"] == 4
    assert by_name["prompt_matrix.jsonl"]["kind"] == "matrix"
    assert "prompt_matrix_live.jsonl" in by_name
    assert by_name["prompt_matrix_live.jsonl"]["mock_only"] is False
    assert by_name["prompt_matrix_live.jsonl"]["case_count"] == 4
    assert by_name["prompt_matrix_live.jsonl"]["kind"] == "matrix"

    for bad_name in ("../secret.jsonl", "..\\secret.jsonl", "/etc/passwd.jsonl", "sub/file.jsonl"):
        rb = client.post(
            "/api/admin/evals/runs",
            headers={"X-Admin-Key": "unit-admin-secret"},
            json={
                "prompt_name": "refund-triage",
                "prompt_versions": [1],
                "models": ["openai/gpt-oss-20b"],
                "dataset_name": bad_name,
            },
        )
        assert rb.status_code == 400, (bad_name, rb.status_code, rb.text)

    rm = client.post(
        "/api/admin/evals/runs",
        headers={"X-Admin-Key": "unit-admin-secret"},
        json={
            "prompt_name": "refund-triage",
            "prompt_versions": [1],
            "models": ["openai/gpt-oss-20b"],
            "dataset_name": "does_not_exist.jsonl",
        },
    )
    assert rm.status_code == 404, rm.text


def test_supervisor_gateway_internal_url_default_and_override() -> None:
    env_default = build_child_env({"PORT": "10000"}, "/app/svc_control_plane", "control-plane")
    assert env_default["GATEWAY_INTERNAL_URL"] == DEFAULT_GATEWAY_INTERNAL_URL == "http://127.0.0.1:8000"
    assert env_default["PYTHONPATH"] == "/app/svc_control_plane:/app"

    env_override = build_child_env(
        {"PORT": "10000", "GATEWAY_INTERNAL_URL": "http://127.0.0.1:9000"},
        "/app/svc_control_plane",
        "control-plane",
    )
    assert env_override["GATEWAY_INTERNAL_URL"] == "http://127.0.0.1:9000"

    env_gw = build_child_env({"PORT": "10000"}, "/app/svc_gateway", "gateway")
    assert "GATEWAY_INTERNAL_URL" not in env_gw
