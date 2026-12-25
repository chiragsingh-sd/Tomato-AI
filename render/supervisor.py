"""Single-container supervisor for Render free tier (control-plane, gateway, trace-worker, caddy).

Starts control-plane first so migrations and model seeding finish before gateway and trace-worker boot.
If any child process exits unexpectedly, all remaining children are terminated and the supervisor
exits non-zero so Render restarts the container.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s supervisor %(message)s")
logger = logging.getLogger("supervisor")

_SHUTDOWN = False


def _handle_signal(signum: int, _frame: object) -> None:
    global _SHUTDOWN
    logger.info("received signal=%s, shutting down", signum)
    _SHUTDOWN = True


def _terminate_all(procs: list[tuple[str, subprocess.Popen[bytes]]]) -> None:
    for name, proc in procs:
        if proc.poll() is None:
            logger.info("terminating child=%s pid=%s", name, proc.pid)
            proc.terminate()
    deadline = time.monotonic() + 5.0
    for name, proc in procs:
        if proc.poll() is None:
            remaining = max(0.1, deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                logger.warning("killing child=%s pid=%s", name, proc.pid)
                proc.kill()


def _wait_for_http(name: str, url: str, proc: subprocess.Popen[bytes], timeout_s: float = 60.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and not _SHUTDOWN:
        if proc.poll() is not None:
            logger.error("%s exited early rc=%s", name, proc.returncode)
            return False
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.5)
    return False


DEFAULT_GATEWAY_INTERNAL_URL = "http://127.0.0.1:8000"


def build_child_env(base_env: dict[str, str], cwd: str, service_name: str) -> dict[str, str]:
    """Build per-child env, defaulting control-plane's GATEWAY_INTERNAL_URL to loopback."""
    env = base_env.copy()
    env["PYTHONPATH"] = f"{cwd}:/app"
    if service_name == "control-plane":
        env.setdefault("GATEWAY_INTERNAL_URL", DEFAULT_GATEWAY_INTERNAL_URL)
    return env


def main() -> int:
    global _SHUTDOWN
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    base_env = os.environ.copy()
    base_env.setdefault("PORT", "8080")
    procs: list[tuple[str, subprocess.Popen[bytes]]] = []

    def _spawn(name: str, cmd: list[str], cwd: str) -> subprocess.Popen[bytes]:
        env = build_child_env(base_env, cwd, name)
        logger.info("starting child=%s", name)
        proc = subprocess.Popen(cmd, cwd=cwd, env=env)
        procs.append((name, proc))
        return proc

    cp_proc = _spawn(
        "control-plane",
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8001", "--workers", "1"],
        "/app/svc_control_plane",
    )
    if not _wait_for_http("control-plane", "http://127.0.0.1:8001/health", cp_proc):
        _terminate_all(procs)
        return 1

    gw_proc = _spawn(
        "gateway",
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000", "--workers", "1"],
        "/app/svc_gateway",
    )
    if not _wait_for_http("gateway", "http://127.0.0.1:8000/health", gw_proc):
        _terminate_all(procs)
        return 1

    _spawn(
        "trace-worker",
        [sys.executable, "-m", "app.main"],
        "/app/svc_trace_worker",
    )
    _spawn(
        "caddy",
        ["caddy", "run", "--config", "/app/Caddyfile.render", "--adapter", "caddyfile"],
        "/app",
    )

    exit_code = 0
    try:
        while not _SHUTDOWN:
            for name, proc in procs:
                rc = proc.poll()
                if rc is not None:
                    logger.error("child=%s exited unexpectedly rc=%s; exiting container", name, rc)
                    exit_code = 1
                    _SHUTDOWN = True
                    break
            time.sleep(0.5)
    finally:
        _terminate_all(procs)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
