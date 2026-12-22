import hashlib
import os
import subprocess

import httpx
import pytest
from openai import AuthenticationError, OpenAI

BASE_URL = os.getenv("TEST_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
POSTGRES_USER = os.getenv("POSTGRES_USER", "tomato")
POSTGRES_DB = os.getenv("POSTGRES_DB", "tomato")


def _create_team(payload: dict | None = None, send_empty_body: bool = False) -> str:
    if send_empty_body:
        resp = httpx.post(f"{BASE_URL}/api/eval/team", content=b"", timeout=10.0)
    elif payload is None:
        resp = httpx.post(f"{BASE_URL}/api/eval/team", timeout=10.0)
    else:
        resp = httpx.post(f"{BASE_URL}/api/eval/team", json=payload, timeout=10.0)
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert isinstance(body.get("api_key"), str) and body["api_key"].startswith("tmt_")
    return body["api_key"]


def test_eval_providers():
    resp = httpx.get(f"{BASE_URL}/api/eval/providers", timeout=10.0)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert "providers" in data
    assert set(data["providers"]) == {"mock-a", "mock-b"}


def test_eval_team_accepts_no_body_and_empty_body():
    key_no_body = _create_team(payload=None)
    key_empty_body = _create_team(send_empty_body=True)
    key_empty_json = _create_team(payload={})
    key_with_limits = _create_team(
        payload={"rpm": 60, "budget_inr": 500.0, "blocked_topics": ["politics"]}
    )
    assert len({key_no_body, key_empty_body, key_empty_json, key_with_limits}) == 4


def test_models_endpoint():
    api_key = _create_team()
    resp = httpx.get(
        f"{BASE_URL}/v1/models",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=10.0,
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["object"] == "list"
    ids = [m["id"] for m in body["data"]]
    assert "auto" in ids
    assert "mock-a-model" in ids
    assert "mock-b-model" in ids


def test_models_endpoint_requires_auth():
    resp = httpx.get(f"{BASE_URL}/v1/models", timeout=10.0)
    assert resp.status_code == 401
    err = resp.json()
    assert err["error"]["type"] == "authentication_error"
    assert err["error"]["code"] == "invalid_api_key"


def test_chat_completions_non_streaming_sdk():
    api_key = _create_team({"rpm": 120, "budget_inr": 1000})
    client = OpenAI(base_url=f"{BASE_URL}/v1", api_key=api_key)

    resp = client.chat.completions.create(
        model="auto",
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "first message"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "hello from stage 1"},
        ],
    )
    assert resp.model == "mock-a-model"
    assert resp.choices[0].message.role == "assistant"
    assert resp.choices[0].message.content == "hello from stage 1"
    assert resp.choices[0].finish_reason == "stop"


def test_chat_completions_unknown_model_accepted():
    api_key = _create_team()
    client = OpenAI(base_url=f"{BASE_URL}/v1", api_key=api_key)

    resp = client.chat.completions.create(
        model="some-unknown-future-model",
        messages=[{"role": "user", "content": "echo me"}],
    )
    assert resp.model == "mock-a-model"
    assert resp.choices[0].message.content == "echo me"


def test_chat_completions_streaming_sdk():
    api_key = _create_team()
    client = OpenAI(base_url=f"{BASE_URL}/v1", api_key=api_key)

    stream = client.chat.completions.create(
        model="auto",
        messages=[{"role": "user", "content": "streaming echo test"}],
        stream=True,
    )
    collected = []
    finish_reasons = []
    for chunk in stream:
        delta = chunk.choices[0].delta
        if delta.content:
            collected.append(delta.content)
        if chunk.choices[0].finish_reason:
            finish_reasons.append(chunk.choices[0].finish_reason)

    assert "".join(collected) == "streaming echo test"
    assert "stop" in finish_reasons


def test_chat_completions_streaming_ends_with_done_marker():
    api_key = _create_team()
    with httpx.stream(
        "POST",
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "auto",
            "stream": True,
            "messages": [{"role": "user", "content": "sse done check"}],
        },
        timeout=10.0,
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        assert resp.headers.get("x-accel-buffering") == "no"
        lines = [line for line in resp.iter_lines() if line]
    assert lines[-1] == "data: [DONE]"


def test_bad_key_returns_401_openai_error_shape():
    resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": "Bearer tmt_definitely_invalid"},
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        timeout=10.0,
    )
    assert resp.status_code == 401
    err = resp.json()
    assert "error" in err
    for field in ("message", "type", "param", "code"):
        assert field in err["error"]
    assert err["error"]["type"] == "authentication_error"
    assert err["error"]["code"] == "invalid_api_key"

    client = OpenAI(base_url=f"{BASE_URL}/v1", api_key="tmt_definitely_invalid")
    with pytest.raises(AuthenticationError):
        client.chat.completions.create(
            model="auto",
            messages=[{"role": "user", "content": "hi"}],
        )


def test_missing_auth_header_returns_401_openai_error_shape():
    resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        timeout=10.0,
    )
    assert resp.status_code == 401
    err = resp.json()
    assert set(err["error"].keys()) == {"message", "type", "param", "code"}
    assert err["error"]["type"] == "authentication_error"
    assert err["error"]["code"] == "invalid_api_key"


def test_revoked_key_returns_401():
    raw_key = _create_team()
    key_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    subprocess.run(
        [
            "docker",
            "compose",
            "exec",
            "-T",
            "postgres",
            "psql",
            "-U",
            POSTGRES_USER,
            "-d",
            POSTGRES_DB,
            "-c",
            f"UPDATE api_keys SET revoked_at = NOW() WHERE key_hash = '{key_hash}';",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {raw_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        timeout=10.0,
    )
    assert resp.status_code == 401
    err = resp.json()
    assert err["error"]["type"] == "authentication_error"
    assert err["error"]["code"] == "invalid_api_key"


def test_key_is_hashed_in_database():
    raw_key = _create_team({"rpm": 30, "budget_inr": 250.5, "blocked_topics": ["spam"]})
    expected_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
    expected_prefix = raw_key[:12]

    result = subprocess.run(
        [
            "docker",
            "compose",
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
            "-F",
            "|",
            "-c",
            f"SELECT key_prefix, key_hash FROM api_keys WHERE key_hash = '{expected_hash}';",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    row = result.stdout.strip()
    assert row == f"{expected_prefix}|{expected_hash}"
    assert raw_key not in row


@pytest.mark.skipif(
    os.getenv("TEST_HOOKS_DISABLED") != "1",
    reason="Run separately with EVAL_HOOKS_ENABLED=false and TEST_HOOKS_DISABLED=1",
)
def test_eval_hooks_return_404_when_disabled():
    r_team = httpx.post(f"{BASE_URL}/api/eval/team", timeout=10.0)
    r_prov = httpx.get(f"{BASE_URL}/api/eval/providers", timeout=10.0)
    assert r_team.status_code == 404
    assert r_prov.status_code == 404
