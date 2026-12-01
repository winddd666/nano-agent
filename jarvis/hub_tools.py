"""HTTPS Hub client and nano-agent ToolRegistry tools for the multi-machine cluster."""
from __future__ import annotations

import json
import os
import pathlib
import ssl
import urllib.error
import urllib.request

from tool_registry import Parameter, Tool

DEFAULT_CLUSTER_DIR = pathlib.Path.home() / ".local" / "state" / "nano-jarvis-cluster"
DEFAULT_HUB_URLS = ("https://127.0.0.1:18780",)


class HubClient:
    """Admin API client with CA pinning and automatic multi-hub failover."""

    def __init__(
        self,
        hub_urls: list[str] | tuple[str, ...],
        admin_token: str,
        *,
        ca_cert: str | pathlib.Path | None = None,
        timeout_s: float = 20.0,
    ):
        self.hub_urls = [u.strip().rstrip("/") for u in hub_urls if u and u.strip()]
        if not self.hub_urls:
            raise ValueError("hub_urls cannot be empty")
        if not admin_token or not admin_token.strip():
            raise ValueError("admin_token cannot be empty")
        self.admin_token = admin_token.strip()
        self.timeout_s = float(timeout_s)
        self._ssl_ctx = ssl.create_default_context(cafile=str(ca_cert)) if ca_cert else ssl.create_default_context()

    @classmethod
    def from_cluster_dir(
        cls,
        cluster_dir: str | pathlib.Path = DEFAULT_CLUSTER_DIR,
        hub_urls: list[str] | tuple[str, ...] | None = None,
    ) -> "HubClient":
        base = pathlib.Path(cluster_dir)
        tok = (base / "admin.token").read_text(encoding="utf-8").strip()
        ca = base / "ca.crt"
        resolved_urls: list[str] | tuple[str, ...] | None = hub_urls
        if not resolved_urls:
            env_urls = os.environ.get("JARVIS_HUB_URLS", "")
            parsed_env = [u.strip() for u in env_urls.split(",") if u.strip()]
            if parsed_env:
                resolved_urls = parsed_env
        if not resolved_urls:
            hubs_file = base / "hubs.json"
            if hubs_file.is_file():
                raw_hubs = json.loads(hubs_file.read_text(encoding="utf-8"))
                candidates = raw_hubs.get("hub_urls") if isinstance(raw_hubs, dict) else raw_hubs
                if isinstance(candidates, list):
                    parsed_file = [str(u).strip() for u in candidates if isinstance(u, str) and u.strip()]
                    if parsed_file:
                        resolved_urls = parsed_file
        return cls(
            resolved_urls or DEFAULT_HUB_URLS,
            tok,
            ca_cert=ca if ca.is_file() else None,
        )

    def _request(self, method: str, path: str, payload: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        headers = {"Authorization": f"Bearer {self.admin_token}"}
        if data is not None:
            headers["Content-Type"] = "application/json"

        last_err: Exception | None = None
        for base in self.hub_urls:
            req = urllib.request.Request(f"{base}{path}", data=data, method=method, headers=headers)
            ctx = self._ssl_ctx if base.startswith("https://") else None
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s, context=ctx) as resp:
                    raw = resp.read().decode("utf-8")
                    return resp.status, (json.loads(raw) if raw else {})
            except urllib.error.HTTPError as exc:
                raw = exc.read().decode("utf-8", errors="replace")
                try:
                    parsed = json.loads(raw) if raw else {}
                except json.JSONDecodeError:
                    parsed = {"error": raw}
                return exc.code, parsed
            except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError) as exc:
                last_err = exc
                continue
        raise RuntimeError(f"所有控制面 Hub 不可达: {last_err}")

    def list_workers(self) -> list[dict]:
        code, data = self._request("GET", "/api/v1/workers")
        if code != 200:
            raise RuntimeError(f"list_workers failed HTTP {code}: {data}")
        return data.get("workers") or []

    def run_readonly_task(
        self,
        worker_id: str,
        task_type: str,
        params: dict | None = None,
        *,
        wait_s: float = 12.0,
    ) -> dict:
        code, data = self._request(
            "POST",
            f"/api/v1/workers/{worker_id}/tasks",
            {
                "type": task_type,
                "params": params or {},
                "require_approval": False,
                "wait_s": wait_s,
            },
        )
        if code not in (200, 201):
            raise RuntimeError(f"{task_type} @ {worker_id} HTTP {code}: {data.get('error', data)}")
        return data

    def request_approval(self, worker_id: str, task_type: str, params: dict | None = None) -> dict:
        code, data = self._request(
            "POST",
            f"/api/v1/workers/{worker_id}/tasks",
            {
                "type": task_type,
                "params": params or {},
                "require_approval": True,
                "approved": False,
            },
        )
        if code != 202:
            raise RuntimeError(f"request_approval HTTP {code}: {data.get('error', data)}")
        return data

    def approve(self, approval_id: str, *, wait_s: float = 12.0) -> dict:
        code, data = self._request("POST", f"/api/v1/approvals/{approval_id}/approve", {"wait_s": wait_s})
        if code not in (200, 201):
            raise RuntimeError(f"approve HTTP {code}: {data.get('error', data)}")
        return data

    def reject(self, approval_id: str) -> dict:
        code, data = self._request("POST", f"/api/v1/approvals/{approval_id}/reject", {})
        if code != 200:
            raise RuntimeError(f"reject HTTP {code}: {data.get('error', data)}")
        return data


class MultiMachineTools:
    """Exposes read-only multi-machine tools plus HITL approval-gated action proposals."""

    def __init__(self, hub: HubClient):
        self.hub = hub
        self.pending_approvals: list[dict] = []

    def _list_workers(self) -> str:
        try:
            workers = self.hub.list_workers()
        except Exception as exc:
            return f"错误：{exc}"
        summary = []
        for w in workers:
            m = w.get("metrics") or {}
            rss_kb = m.get("rss_kb")
            summary.append({
                "worker_id": w.get("worker_id"),
                "online": w.get("online"),
                "tier": w.get("tier"),
                "policy_mode": w.get("policy_mode"),
                "rss_mb": round(rss_kb / 1024, 2) if isinstance(rss_kb, (int, float)) else None,
                "load1": m.get("load1"),
                "named_tasks": w.get("named_tasks") or [],
                "active_jobs": w.get("active_jobs") or [],
            })
        return json.dumps({"workers": summary}, ensure_ascii=False)

    def _call_readonly(self, worker_id: str, task_type: str, params: dict | None = None) -> str:
        try:
            res = self.hub.run_readonly_task(worker_id, task_type, params or {})
        except Exception as exc:
            return f"错误：{exc}"
        if res.get("status") != "completed":
            return f"错误：{res.get('error') or res.get('status')}"
        payload = res.get("result")
        if isinstance(payload, dict):
            return json.dumps({"worker_id": worker_id, **payload}, ensure_ascii=False)
        return json.dumps({"worker_id": worker_id, "result": payload}, ensure_ascii=False)

    def _host_metrics(
        self,
        worker_id: str,
        detailed: bool = False,
        units: list[str] | None = None,
    ) -> str:
        params: dict = {"detailed": bool(detailed)}
        if units:
            params["units"] = list(units)
        return self._call_readonly(worker_id, "host_metrics", params)

    def _remote_read_file(self, worker_id: str, path: str, max_bytes: int = 16384) -> str:
        return self._call_readonly(worker_id, "read_file", {"path": path, "max_bytes": max_bytes})

    def _remote_job_status(self, worker_id: str, job_id: str) -> str:
        return self._call_readonly(worker_id, "job_status", {"job_id": job_id})

    def _remote_job_logs(
        self,
        worker_id: str,
        job_id: str,
        offset: int = 0,
        max_bytes: int = 16384,
    ) -> str:
        return self._call_readonly(
            worker_id,
            "job_logs",
            {"job_id": job_id, "offset": offset, "max_bytes": max_bytes},
        )

    def _remote_job_inspect(self, worker_id: str, job_id: str) -> str:
        return self._call_readonly(worker_id, "job_inspect", {"job_id": job_id})

    def _propose_remote_action(
        self,
        worker_id: str,
        action: str,
        reason: str,
        task_name: str | None = None,
        job_id: str | None = None,
    ) -> str:
        if action not in ("job_start", "job_cancel"):
            return "错误：action 只能是 job_start 或 job_cancel。"
        if action == "job_start":
            if not task_name or not task_name.strip():
                return "错误：job_start 必须提供白名单 task_name。"
            params = {"task_name": task_name.strip()}
        else:
            if not job_id or not job_id.strip():
                return "错误：job_cancel 必须提供 job_id。"
            params = {"job_id": job_id.strip()}

        try:
            apr = self.hub.request_approval(worker_id, action, params)
        except Exception as exc:
            return f"错误：{exc}"

        record = {
            "approval_id": apr["approval_id"],
            "worker_id": worker_id,
            "action": action,
            "params": params,
            "reason": reason,
            "expires_at": apr.get("expires_at"),
        }
        self.pending_approvals.append(record)
        return (
            f"已创建待确认操作申请（approval_id={record['approval_id']}，尚未执行）：\n"
            f"- 目标机器: {worker_id}\n"
            f"- 动作: {action} {json.dumps(params, ensure_ascii=False)}\n"
            f"- 理由: {reason}\n"
            "请立即停止调用修改类工具，并向用户清晰列出上述操作，等待用户回复 ok 确认。"
        )

    def tools(self) -> list[Tool]:
        return [
            Tool(
                "list_workers",
                "列出集群内所有机器的在线状态、tier、本地权限策略、探针内存、负载、白名单任务和运行中后台任务。",
                {},
                self._list_workers,
                concurrency="shared",
            ),
            Tool(
                "host_metrics",
                "读取指定机器的实时系统与硬件指标；tier2 机器（如 nju-beast）会附带 GPU 显存、利用率和温度。传 detailed=true 或 units 可看磁盘/网卡与服务状态。",
                {
                    "worker_id": Parameter("目标 worker_id，例如 vps-dmit、nju-beast、laptop-arch。"),
                    "detailed": Parameter("是否采集磁盘/网卡/CPU累计值等详尽遥测。", "boolean", required=False),
                    "units": Parameter("可选只读查询的 systemd unit 名称列表。", "string_array", required=False),
                },
                self._host_metrics,
                concurrency="shared",
            ),
            Tool(
                "remote_read_file",
                "在允许读文件的机器（如 laptop-arch）的白名单目录内只读读取相对路径文本。",
                {
                    "worker_id": Parameter("目标 worker_id。"),
                    "path": Parameter("白名单目录内的相对文件路径。"),
                    "max_bytes": Parameter("最多读取字节数（1..65536）。", "integer", required=False),
                },
                self._remote_read_file,
                concurrency="shared",
            ),
            Tool(
                "remote_job_status",
                "查询指定机器上后台任务的状态与退出码。",
                {
                    "worker_id": Parameter("目标 worker_id。"),
                    "job_id": Parameter("任务编号，如 job-1。"),
                },
                self._remote_job_status,
                concurrency="shared",
            ),
            Tool(
                "remote_job_logs",
                "按字节偏移从指定机器的 256 KiB 环形缓冲读取任务增量输出。",
                {
                    "worker_id": Parameter("目标 worker_id。"),
                    "job_id": Parameter("任务编号，如 job-1。"),
                    "offset": Parameter("非负起始字节偏移。", "integer", required=False),
                    "max_bytes": Parameter("最多读取字节数（1..65536）。", "integer", required=False),
                },
                self._remote_job_logs,
                concurrency="shared",
            ),
            Tool(
                "remote_job_inspect",
                "按需带外诊断指定机器上运行中的任务：返回 CPU 活性，tier1/2 还会触发 SIGUSR2 返回活跃 Python 叶节点调用栈。",
                {
                    "worker_id": Parameter("目标 worker_id。"),
                    "job_id": Parameter("任务编号，如 job-1。"),
                },
                self._remote_job_inspect,
                concurrency="shared",
            ),
            Tool(
                "propose_remote_action",
                "提议变更类远程操作（job_start 启动白名单任务，或 job_cancel 优雅取消任务）。只提交人类审批，不会立即执行。",
                {
                    "worker_id": Parameter("目标 worker_id。"),
                    "action": Parameter("job_start 或 job_cancel。"),
                    "reason": Parameter("向用户解释为何需要执行该操作。"),
                    "task_name": Parameter("当 action=job_start 时必填的白名单任务名。", required=False),
                    "job_id": Parameter("当 action=job_cancel 时必填的任务编号。", required=False),
                },
                self._propose_remote_action,
                concurrency="exclusive",
            ),
        ]
