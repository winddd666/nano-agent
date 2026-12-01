"""Tier-1/2 zero-fork Keep-Alive Python worker reusing nano-agent JobManager."""
from __future__ import annotations

import argparse
import http.client
import json
import pathlib
import ssl
import sys
import threading
import time

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from jobs import JobManager  # noqa: E402
from .protocol import (  # noqa: E402
    DEFAULT_POLL_TIMEOUT_S,
    DEFAULT_RING_BYTES,
    MAX_LOG_READ_BYTES,
    load_token_file,
    read_host_metrics,
    validate_server_url,
)
from .ring_buffer import RingBuffer  # noqa: E402

_BLOCKED_BASENAMES = frozenset({".env", "id_rsa", "id_ed25519"})


class PersistentHTTPClient:
    """Single-connection HTTP(S) Keep-Alive client with strict TLS and zero subprocess forks."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 35.0,
        allow_insecure_http: bool = False,
        ca_cert: str | pathlib.Path | None = None,
    ):
        scheme, host, port, base_path = validate_server_url(base_url, allow_insecure_http=allow_insecure_http)
        self.scheme = scheme
        self.host = host
        self.port = port
        self.base_path = base_path
        self.timeout_s = timeout_s
        if scheme == "https":
            self._ssl_ctx = ssl.create_default_context(cafile=str(ca_cert)) if ca_cert else ssl.create_default_context()
        else:
            self._ssl_ctx = None
        self._conn: http.client.HTTPConnection | None = None
        self._lock = threading.Lock()

    def _connect(self) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host, self.port, timeout=self.timeout_s, context=self._ssl_ctx
            )
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    def post_json(self, path: str, payload: dict, *, token: str) -> tuple[int, dict]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        full_path = f"{self.base_path}{path}"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "Connection": "keep-alive",
        }
        with self._lock:
            last_err: Exception | None = None
            for _attempt in range(2):
                if self._conn is None:
                    self._conn = self._connect()
                try:
                    self._conn.request("POST", full_path, body=body, headers=headers)
                    resp = self._conn.getresponse()
                    raw = resp.read()
                    parsed = json.loads(raw.decode("utf-8")) if raw else {}
                    return resp.status, parsed
                except (http.client.HTTPException, OSError, TimeoutError, json.JSONDecodeError) as exc:
                    last_err = exc
                    try:
                        self._conn.close()
                    except Exception:
                        pass
                    self._conn = None
            assert last_err is not None
            raise last_err


class PythonWorker:
    """Tier-1/2 worker: bounded RingBuffer logs + JobManager live SIGUSR2 stacks + local policy wall."""

    def __init__(
        self,
        *,
        server_url: str | None = None,
        server_urls: list[str] | None = None,
        worker_id: str,
        token: str,
        tier: str = "tier1",
        policy_mode: str = "observe_only",
        named_tasks: dict[str, list[str]] | None = None,
        allowed_roots: list[str | pathlib.Path] | None = None,
        workspace_dir: str | pathlib.Path = ".",
        ring_bytes: int = DEFAULT_RING_BYTES,
        max_jobs: int = 4,
        poll_timeout_s: int = DEFAULT_POLL_TIMEOUT_S,
        allow_insecure_http: bool = False,
        ca_cert: str | pathlib.Path | None = None,
    ):
        if tier not in ("tier1", "tier2"):
            raise ValueError(f"PythonWorker expects tier1 or tier2, got {tier!r}")
        if policy_mode not in ("observe_only", "named_tasks", "sandbox_exec"):
            raise ValueError(f"invalid policy_mode: {policy_mode!r}")

        urls = [u.strip().rstrip("/") for u in (server_urls or []) if u and u.strip()]
        if not urls and server_url:
            urls = [server_url.strip().rstrip("/")]
        if not urls:
            raise ValueError("at least one server URL is required")

        self.server_urls = urls
        self._hub_index = 0
        self.worker_id = worker_id
        self.token = token
        self.tier = tier
        self.policy_mode = policy_mode
        self.named_tasks = {k: list(v) for k, v in (named_tasks or {}).items()}
        self.allowed_roots = [pathlib.Path(p).resolve() for p in (allowed_roots or [])]
        self.workspace_dir = pathlib.Path(workspace_dir).resolve()
        self.ring_bytes = ring_bytes
        self.poll_timeout_s = poll_timeout_s

        self._clients = [
            PersistentHTTPClient(
                u,
                timeout_s=float(poll_timeout_s) + 10.0,
                allow_insecure_http=allow_insecure_http,
                ca_cert=ca_cert,
            )
            for u in self.server_urls
        ]
        self.jobs = JobManager(
            cwd=self.workspace_dir,
            max_jobs=max_jobs,
            output_limit=16 * 1024 * 1024,
            live_diag=True,
            stop_with_sigint=True,
        )
        self._job_lock = threading.Lock()
        self._rings: dict[str, RingBuffer] = {}
        self._file_pos: dict[str, int] = {}

    @property
    def active_server_url(self) -> str:
        return self.server_urls[self._hub_index]

    @property
    def client(self) -> PersistentHTTPClient:
        return self._clients[self._hub_index]

    def _rotate_hub(self) -> None:
        if len(self._clients) <= 1:
            return
        self.client.close()
        self._hub_index = (self._hub_index + 1) % len(self._clients)

    def _sync_ring_locked(self, job_id: str) -> RingBuffer:
        record = self.jobs.records[job_id]
        ring = self._rings.setdefault(job_id, RingBuffer(self.ring_bytes))
        pos = self._file_pos.get(job_id, 0)
        path = record.get("_path")
        if path is not None and path.is_file():
            with path.open("rb") as fh:
                fh.seek(pos)
                chunk = fh.read()
                if chunk:
                    ring.append(chunk)
                    self._file_pos[job_id] = pos + len(chunk)
        return ring

    def _active_job_summaries(self) -> list[dict]:
        with self._job_lock:
            self.jobs.poll()
            out = []
            for jid, rec in self.jobs.records.items():
                self._sync_ring_locked(jid)
                if rec["status"] == "running":
                    out.append({"job_id": jid, "label": rec["label"], "status": rec["status"]})
            return out

    def _safe_read_file(self, rel_path: str, max_bytes: int) -> dict:
        if not self.allowed_roots:
            raise PermissionError("policy_denied: read_file disabled (no allowed_roots)")
        if rel_path.startswith("/") or "\x00" in rel_path:
            raise ValueError("path must be relative")
        parts = pathlib.PurePosixPath(rel_path).parts
        if not parts or any(p in ("", ".", "..") for p in parts):
            raise ValueError("path traversal rejected")
        if parts[-1] in _BLOCKED_BASENAMES or parts[-1].startswith(".env.") or ".ssh" in parts:
            raise PermissionError("policy_denied: sensitive filename blocked")

        for root in self.allowed_roots:
            candidate = root
            symlink_found = False
            for part in parts:
                candidate = candidate / part
                if candidate.is_symlink():
                    symlink_found = True
                    break
            if symlink_found:
                raise PermissionError("policy_denied: symlinks are rejected")
            if candidate.is_file():
                resolved = candidate.resolve(strict=True)
                if resolved != root and root not in resolved.parents:
                    raise PermissionError("policy_denied: path outside allowed root")
                limit = min(int(max_bytes), MAX_LOG_READ_BYTES)
                with resolved.open("rb") as fh:
                    raw = fh.read(limit + 1)
                truncated = len(raw) > limit
                content = raw[:limit].decode("utf-8", errors="replace")
                return {"path": rel_path, "content": content, "truncated": truncated}
        raise FileNotFoundError(f"file not found in allowed_roots: {rel_path}")

    def execute_task(self, task: dict) -> tuple[bool, dict | None, str]:
        ttype = task.get("type", "")
        params = task.get("params") or {}
        try:
            if ttype == "host_metrics":
                return True, read_host_metrics(include_gpu=(self.tier == "tier2")), ""

            if ttype == "read_file":
                return True, self._safe_read_file(params["path"], params.get("max_bytes", 16384)), ""

            if ttype == "job_start":
                if self.policy_mode == "observe_only":
                    return False, None, "policy_denied: observe_only worker refuses job_start"
                task_name = params.get("task_name")
                raw_argv = params.get("argv")
                if self.policy_mode == "named_tasks":
                    if not task_name or task_name not in self.named_tasks:
                        return False, None, f"policy_denied: unknown named_task {task_name!r}"
                    argv = list(self.named_tasks[task_name])
                    label = task_name
                else:  # sandbox_exec
                    if task_name and task_name in self.named_tasks:
                        argv = list(self.named_tasks[task_name])
                        label = task_name
                    elif raw_argv:
                        argv = list(raw_argv)
                        label = argv[0]
                    else:
                        return False, None, "policy_denied: missing task_name or argv"
                with self._job_lock:
                    job_id = self.jobs.start(argv, label=label, cwd=self.workspace_dir)
                    self._rings[job_id] = RingBuffer(self.ring_bytes)
                    self._file_pos[job_id] = 0
                    snap = self.jobs.snapshot(job_id)
                return True, snap, ""

            if ttype == "job_status":
                jid = params["job_id"]
                with self._job_lock:
                    self.jobs.poll()
                    if jid not in self.jobs.records:
                        return False, None, f"unknown job_id: {jid}"
                    ring = self._sync_ring_locked(jid)
                    snap = self.jobs.snapshot(jid)
                    snap["total_bytes"] = ring.total_written
                return True, snap, ""

            if ttype == "job_logs":
                jid = params["job_id"]
                with self._job_lock:
                    self.jobs.poll()
                    if jid not in self.jobs.records:
                        return False, None, f"unknown job_id: {jid}"
                    ring = self._sync_ring_locked(jid)
                    status = self.jobs.records[jid]["status"]
                    data = ring.read_from(params.get("offset", 0), params.get("max_bytes", 16384))
                    data["status"] = status
                return True, data, ""

            if ttype == "job_inspect":
                jid = params["job_id"]
                with self._job_lock:
                    self.jobs.poll()
                    if jid not in self.jobs.records:
                        return False, None, f"unknown job_id: {jid}"
                    self._sync_ring_locked(jid)
                    snap = self.jobs.snapshot(jid)
                    diag = self.jobs._sample_live_diag(jid)
                return True, {"job": snap, "live_diag": diag}, ""

            if ttype == "job_cancel":
                if self.policy_mode == "observe_only":
                    return False, None, "policy_denied: observe_only worker refuses job_cancel"
                jid = params["job_id"]
                with self._job_lock:
                    self.jobs.poll()
                    if jid not in self.jobs.records:
                        return False, None, f"unknown job_id: {jid}"
                    self.jobs._stop(jid, "requested")
                    self._sync_ring_locked(jid)
                    snap = self.jobs.snapshot(jid)
                return True, snap, ""

            return False, None, f"unsupported task type: {ttype}"
        except Exception as exc:
            return False, None, f"{type(exc).__name__}: {exc}"

    def register(self) -> None:
        caps = ["host_metrics", "job_status", "job_logs", "job_inspect"]
        if self.allowed_roots:
            caps.append("read_file")
        if self.policy_mode != "observe_only":
            caps.extend(["job_start", "job_cancel"])
        if self.tier == "tier2":
            caps.append("gpu_metrics")
        payload = {
            "tier": self.tier,
            "policy_mode": self.policy_mode,
            "capabilities": caps,
            "named_tasks": sorted(self.named_tasks),
            "metrics": read_host_metrics(include_gpu=False),
            "active_jobs": self._active_job_summaries(),
        }
        status, data = self.client.post_json("/api/v1/worker/register", payload, token=self.token)
        if status != 200:
            raise RuntimeError(f"register failed status={status}: {data}")

    def run_once(self) -> int:
        payload = {
            "timeout_s": self.poll_timeout_s,
            "metrics": read_host_metrics(include_gpu=False),
            "active_jobs": self._active_job_summaries(),
        }
        status, data = self.client.post_json("/api/v1/worker/poll", payload, token=self.token)
        if status == 401:
            raise PermissionError("worker token rejected/revoked (401)")
        if status != 200:
            raise RuntimeError(f"poll failed status={status}: {data}")
        tasks = data.get("tasks") or []
        for task in tasks:
            ok, res, err = self.execute_task(task)
            self.client.post_json(
                "/api/v1/worker/result",
                {
                    "task_id": task["task_id"],
                    "ok": ok,
                    "data": res,
                    "error": err,
                    "metrics": read_host_metrics(include_gpu=False),
                },
                token=self.token,
            )
        return len(tasks)

    def run_forever(self, stop_event: threading.Event | None = None) -> None:
        stop = stop_event or threading.Event()
        backoff = 0.5
        registered = False
        fail_streak = 0
        try:
            while not stop.is_set():
                try:
                    if not registered:
                        self.register()
                        registered = True
                    self.run_once()
                    backoff = 0.5
                    fail_streak = 0
                except PermissionError:
                    break
                except Exception:
                    registered = False
                    fail_streak += 1
                    if len(self._clients) > 1:
                        self._rotate_hub()
                        if fail_streak < len(self._clients):
                            continue
                    if stop.wait(backoff):
                        break
                    backoff = min(backoff * 2.0, 10.0)
        finally:
            self.close()

    def close(self) -> None:
        for c in self._clients:
            c.close()
        with self._job_lock:
            self.jobs.close("worker_shutdown")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Nano Jarvis Tier-1/2 Python Worker")
    parser.add_argument("--server", help="Single control plane URL")
    parser.add_argument("--servers", help="Comma-separated control plane URLs for active-standby failover")
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--token-file", required=True)
    parser.add_argument("--ca-cert", help="Optional PEM CA certificate path for HTTPS pinning")
    parser.add_argument("--config", help="JSON config file with policy_mode, named_tasks, allowed_roots, workspace_dir")
    parser.add_argument("--tier", choices=("tier1", "tier2"), default="tier1")
    parser.add_argument("--allow-insecure-loopback", action="store_true")
    args = parser.parse_args(argv)

    cfg = {}
    if args.config:
        cfg = json.loads(pathlib.Path(args.config).read_text(encoding="utf-8"))

    urls: list[str] = []
    if args.servers:
        urls = [u.strip() for u in args.servers.split(",") if u.strip()]
    elif cfg.get("servers"):
        urls = [str(u).strip() for u in cfg["servers"] if str(u).strip()]
    elif args.server:
        urls = [args.server]
    if not urls:
        parser.error("either --servers, --server, or config.servers is required")

    worker = PythonWorker(
        server_urls=urls,
        worker_id=args.worker_id,
        token=load_token_file(args.token_file),
        tier=args.tier,
        policy_mode=cfg.get("policy_mode", "observe_only"),
        named_tasks=cfg.get("named_tasks"),
        allowed_roots=cfg.get("allowed_roots"),
        workspace_dir=cfg.get("workspace_dir", "."),
        ring_bytes=int(cfg.get("ring_bytes", DEFAULT_RING_BYTES)),
        max_jobs=int(cfg.get("max_jobs", 4)),
        poll_timeout_s=int(cfg.get("poll_timeout_s", DEFAULT_POLL_TIMEOUT_S)),
        allow_insecure_http=args.allow_insecure_loopback or bool(cfg.get("allow_insecure_loopback", False)),
        ca_cert=args.ca_cert or cfg.get("ca_cert"),
    )
    stop_ev = threading.Event()
    try:
        worker.run_forever(stop_ev)
    except KeyboardInterrupt:
        stop_ev.set()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
