"""G2 Concurrent SSE & Non-Stream Load Test for the Tomato AI Gateway.

Measures end-to-end latency (p50/p95), TTFT, throughput, error rate, and
estimates gateway overhead vs. a direct mock-provider baseline.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import json
import math
import os
import time
from typing import Any

import httpx


def percentile_nearest_rank(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct * len(ordered)))
    return round(ordered[rank - 1], 2)


@dataclass
class Sample:
    ok: bool
    status_code: int
    total_ms: float
    ttft_ms: float


async def _one_request(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    stream: bool,
) -> Sample:
    async with sem:
        t0 = time.perf_counter()
        ttft_ms = 0.0
        try:
            if stream:
                async with client.stream("POST", url, headers=headers, json=body) as resp:
                    if resp.status_code != 200:
                        await resp.aread()
                        return Sample(False, resp.status_code, (time.perf_counter() - t0) * 1000.0, 0.0)
                    saw_done = False
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        if ttft_ms == 0.0:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        if line.strip() == "data: [DONE]":
                            saw_done = True
                    total_ms = (time.perf_counter() - t0) * 1000.0
                    return Sample(saw_done, resp.status_code, total_ms, ttft_ms or total_ms)
            else:
                resp = await client.post(url, headers=headers, json=body)
                total_ms = (time.perf_counter() - t0) * 1000.0
                return Sample(resp.status_code == 200, resp.status_code, total_ms, total_ms)
        except Exception:
            total_ms = (time.perf_counter() - t0) * 1000.0
            return Sample(False, 0, total_ms, ttft_ms)


async def run_load_test(
    *,
    base_url: str,
    api_key: str | None,
    concurrency: int,
    total_requests: int,
    stream: bool,
    baseline_url: str | None = None,
    num_teams: int = 1,
) -> dict[str, Any]:
    clean_base = base_url.rstrip("/")
    team_ids: list[int] = []
    api_keys: list[str] = []
    if api_key:
        api_keys = [api_key]
    else:
        count = max(1, int(num_teams))
        async with httpx.AsyncClient(timeout=15.0) as client:
            for _ in range(count):
                r = await client.post(
                    f"{clean_base}/api/eval/team",
                    json={"rpm": 120, "budget_inr": 100.0, "token_budget": 100_000},
                )
                if r.status_code != 200:
                    raise RuntimeError(f"Failed to create load-test eval team: HTTP {r.status_code}")
                d = r.json()
                team_ids.append(int(d["team_id"]))
                api_keys.append(d["api_key"])

    team_id: int | None = team_ids[0] if len(team_ids) == 1 else None
    headers_pool = [
        {
            "Authorization": f"Bearer {k}",
            "X-Tomato-Cache-Control": "no-cache",
        }
        for k in api_keys
    ]
    body = {
        "model": "mock-a-model",
        "stream": stream,
        "messages": [{"role": "user", "content": "load test ping message"}],
    }
    if stream:
        body["stream_options"] = {"include_usage": True}

    limits = httpx.Limits(max_connections=max(100, concurrency * 2), max_keepalive_connections=max(50, concurrency))
    sem = asyncio.Semaphore(concurrency)

    # Warmup 5 sequential/small requests so connection pool & DB/Redis are warm
    async with httpx.AsyncClient(timeout=30.0, limits=limits) as client:
        await asyncio.gather(
            *[
                _one_request(client, sem, f"{clean_base}/v1/chat/completions", headers_pool[i % len(headers_pool)], body, stream)
                for i in range(min(5, concurrency))
            ]
        )

        wall_t0 = time.perf_counter()
        samples = await asyncio.gather(
            *[
                _one_request(client, sem, f"{clean_base}/v1/chat/completions", headers_pool[i % len(headers_pool)], body, stream)
                for i in range(total_requests)
            ]
        )
        wall_s = max(0.001, time.perf_counter() - wall_t0)

        baseline_samples: list[Sample] = []
        if baseline_url:
            b_url = f"{baseline_url.rstrip('/')}/v1/chat/completions"
            b_headers = {"Content-Type": "application/json"}
            baseline_samples = await asyncio.gather(
                *[_one_request(client, sem, b_url, b_headers, body, stream) for _ in range(total_requests)]
            )

    ok_samples = [s for s in samples if s.ok]
    totals = [s.total_ms for s in ok_samples]
    ttfts = [s.ttft_ms for s in ok_samples]
    p50 = percentile_nearest_rank(totals, 0.50)
    p95 = percentile_nearest_rank(totals, 0.95)
    ttft_p50 = percentile_nearest_rank(ttfts, 0.50)
    ttft_p95 = percentile_nearest_rank(ttfts, 0.95)

    b_totals = [s.total_ms for s in baseline_samples if s.ok]
    b_p50 = percentile_nearest_rank(b_totals, 0.50) if b_totals else None
    b_p95 = percentile_nearest_rank(b_totals, 0.95) if b_totals else None

    return {
        "team_id": team_id,
        "num_teams": len(api_keys),
        "concurrency": concurrency,
        "total_requests": total_requests,
        "stream": stream,
        "succeeded": len(ok_samples),
        "failed": len(samples) - len(ok_samples),
        "error_rate": round((len(samples) - len(ok_samples)) / max(1, len(samples)), 6),
        "wall_seconds": round(wall_s, 3),
        "throughput_rps": round(len(ok_samples) / wall_s, 2),
        "total_p50_ms": p50,
        "total_p95_ms": p95,
        "ttft_p50_ms": ttft_p50,
        "ttft_p95_ms": ttft_p95,
        "baseline_p50_ms": b_p50,
        "baseline_p95_ms": b_p95,
        "overhead_p50_ms": round(max(0.0, p50 - b_p50), 2) if b_p50 is not None else None,
        "overhead_p95_ms": round(max(0.0, p95 - b_p95), 2) if b_p95 is not None else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Tomato AI Gateway Load Test")
    parser.add_argument("--url", default=os.getenv("TOMATO_BASE_URL", "http://127.0.0.1:8080"))
    parser.add_argument("--api-key", default=os.getenv("TOMATO_API_KEY"))
    parser.add_argument("--concurrency", type=int, default=50)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--stream", action="store_true", default=True)
    parser.add_argument("--no-stream", dest="stream", action="store_false")
    parser.add_argument("--baseline-url", default=None, help="Optional direct mock URL for overhead subtraction")
    parser.add_argument("--num-teams", type=int, default=1, help="Number of isolated eval teams when --api-key is omitted (default: 1)")
    args = parser.parse_args()

    report = asyncio.run(
        run_load_test(
            base_url=args.url,
            api_key=args.api_key,
            concurrency=args.concurrency,
            total_requests=args.requests,
            stream=args.stream,
            baseline_url=args.baseline_url,
            num_teams=args.num_teams,
        )
    )
    print(json.dumps(report, indent=2))
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
