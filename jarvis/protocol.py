"""Shared v1 protocol constants, token helpers, payload validation, and host metrics."""
from __future__ import annotations

import hashlib
import hmac
import os
import pathlib
import re
import secrets
import subprocess
from urllib.parse import urlparse

PROTOCOL_VERSION = "v1"
MAX_BODY_BYTES = 1024 * 1024
DEFAULT_RING_BYTES = 256 * 1024
DEFAULT_POLL_TIMEOUT_S = 25
APPROVAL_TTL_S = 120
MAX_LOG_READ_BYTES = 65536

TIERS = ("tier0", "tier1", "tier2")
POLICY_MODES = ("observe_only", "named_tasks", "sandbox_exec")
ALLOWED_TASK_TYPES = (
    "host_metrics",
    "job_start",
    "job_status",
    "job_logs",
    "job_inspect",
    "job_cancel",
    "read_file",
)
MUTATING_TASK_TYPES = frozenset({"job_start", "job_cancel"})
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def generate_token() -> str:
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def verify_token(token: str, expected_hash: str) -> bool:
    if not token or not expected_hash:
        return False
    return hmac.compare_digest(hash_token(token), expected_hash)


def write_token_file(path: str | pathlib.Path, token: str) -> pathlib.Path:
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(token.strip() + "\n")
    os.chmod(target, 0o600)
    return target


def load_token_file(path: str | pathlib.Path) -> str:
    target = pathlib.Path(path)
    token = target.read_text(encoding="utf-8").strip()
    if not token:
        raise ValueError(f"token file {target} is empty")
    return token


def validate_server_url(url: str, *, allow_insecure_http: bool = False) -> tuple[str, str, int, str]:
    """Parse and enforce HTTPS for non-loopback endpoints."""
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    host = parsed.hostname or ""
    if scheme not in ("http", "https") or not host:
        raise ValueError(f"invalid server URL: {url!r}")
    if scheme == "http" and host not in LOOPBACK_HOSTS and not allow_insecure_http:
        raise ValueError(f"refusing plaintext http:// to non-loopback host {host!r}; use https://")
    port = parsed.port or (443 if scheme == "https" else 80)
    base_path = parsed.path.rstrip("/")
    return scheme, host, port, base_path


def validate_task_payload(task_type: str, params: dict | None) -> dict:
    if task_type not in ALLOWED_TASK_TYPES:
        raise ValueError(f"unsupported task_type: {task_type!r}")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise ValueError("params must be a JSON object")

    clean = dict(params)
    if task_type == "host_metrics":
        if "detailed" in clean:
            if type(clean["detailed"]) is not bool:
                raise ValueError("host_metrics detailed must be a boolean")
        if "units" in clean and clean["units"] is not None:
            units = clean["units"]
            if not isinstance(units, list) or len(units) > 32:
                raise ValueError("host_metrics units must be a list of at most 32 strings")
            valid_units = []
            for u in units:
                if not isinstance(u, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9@._-]{0,127}", u):
                    raise ValueError(f"invalid systemd unit name: {u!r}")
                valid_units.append(u)
            clean["units"] = valid_units
    elif task_type == "job_start":
        task_name = clean.get("task_name")
        argv = clean.get("argv")
        has_name = isinstance(task_name, str) and bool(task_name.strip())
        has_argv = (
            isinstance(argv, list)
            and bool(argv)
            and all(isinstance(x, str) and "\x00" not in x for x in argv)
        )
        if not has_name and not has_argv:
            raise ValueError("job_start requires non-empty task_name or argv list")
        if has_name:
            clean["task_name"] = task_name.strip()
    elif task_type in ("job_status", "job_logs", "job_inspect", "job_cancel"):
        job_id = clean.get("job_id")
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError(f"{task_type} requires non-empty job_id")
        clean["job_id"] = job_id.strip()
        if task_type == "job_logs":
            offset = clean.get("offset", 0)
            max_bytes = clean.get("max_bytes", 16384)
            if type(offset) is not int or offset < 0:
                raise ValueError("job_logs offset must be a non-negative integer")
            if type(max_bytes) is not int or max_bytes <= 0 or max_bytes > MAX_LOG_READ_BYTES:
                raise ValueError(f"job_logs max_bytes must be 1..{MAX_LOG_READ_BYTES}")
            clean["offset"] = offset
            clean["max_bytes"] = max_bytes
    elif task_type == "read_file":
        rel = clean.get("path")
        if not isinstance(rel, str) or not rel.strip() or "\x00" in rel:
            raise ValueError("read_file requires non-empty relative path")
        clean["path"] = rel.strip()
        max_bytes = clean.get("max_bytes", 16384)
        if type(max_bytes) is not int or max_bytes <= 0 or max_bytes > MAX_LOG_READ_BYTES:
            raise ValueError(f"read_file max_bytes must be 1..{MAX_LOG_READ_BYTES}")
        clean["max_bytes"] = max_bytes
    return clean


def _read_self_rss_kb() -> int | None:
    try:
        for line in pathlib.Path("/proc/self/status").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1])
    except (OSError, ValueError):
        pass
    return None


def _read_meminfo_kb() -> tuple[int | None, int | None]:
    total = avail = None
    try:
        for line in pathlib.Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                total = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail = int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return total, avail


def _read_gpu_metrics() -> list[dict] | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        gpus = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                gpus.append({
                    "name": parts[0],
                    "util_pct": int(float(parts[1])),
                    "mem_used_mb": int(float(parts[2])),
                    "mem_total_mb": int(float(parts[3])),
                    "temp_c": int(float(parts[4])),
                })
        return gpus or None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def read_host_metrics(include_gpu: bool = False) -> dict:
    load1 = load5 = load15 = None
    try:
        parts = pathlib.Path("/proc/loadavg").read_text(encoding="utf-8").split()
        if len(parts) >= 3:
            load1, load5, load15 = float(parts[0]), float(parts[1]), float(parts[2])
    except (OSError, ValueError):
        pass
    uptime_s = None
    try:
        uptime_s = float(pathlib.Path("/proc/uptime").read_text(encoding="utf-8").split()[0])
    except (OSError, ValueError, IndexError):
        pass
    mem_total_kb, mem_avail_kb = _read_meminfo_kb()
    metrics = {
        "rss_kb": _read_self_rss_kb(),
        "load1": load1,
        "load5": load5,
        "load15": load15,
        "mem_total_kb": mem_total_kb,
        "mem_avail_kb": mem_avail_kb,
        "uptime_s": uptime_s,
    }
    if include_gpu:
        metrics["gpus"] = _read_gpu_metrics()
    return metrics
