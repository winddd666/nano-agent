"""Jarvis orchestration brain built on nano-agent ToolRegistry, ToolScheduler, RequestContext, and model.chat."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import pathlib
import sys

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from context import DEFAULT_TOOL_OUTPUT_CHARS, RequestContext  # noqa: E402
from events import EventSink  # noqa: E402
from model import chat as default_chat  # noqa: E402
from scheduler import ToolScheduler  # noqa: E402
from tool_registry import ToolRegistry  # noqa: E402

from .hub_tools import HubClient, MultiMachineTools  # noqa: E402
from .session import MemoryStore, SessionStore  # noqa: E402
from .skills import SkillStore  # noqa: E402

DEFAULT_SKILLS_DIR = pathlib.Path(__file__).resolve().parent / "skills"

_BASE_SYSTEM_PROMPT = """你是个人多机助手 Jarvis（运行于自研 nano-agent 控制内核之上），统一用中文回复。
核心原则：
1. 事实纪律：只陈述工具实际返回的在线状态、指标、日志、调用栈和文件内容；严禁编造数字或未调用工具的内容。
2. 工具使用：
   - 查集群概览用 `list_workers`，查单机指标/GPU/服务用 `host_metrics`（多个只读调用会并发执行）。
   - 查任务状态用 `remote_job_status`，读增量日志用 `remote_job_logs`，看卡死原因或 Python 实时调用栈用 `remote_job_inspect`。
   - 读白名单机器文件用 `remote_read_file`；需要操作规范时先 `skill_list` 再按需 `skill_load`。
   - 长工具输出若被节选，可用 `read_tool_result` 按字符偏移取回原文。
3. 变更审批边界（铁律）：
   - 任何启动或取消远程任务（`job_start` / `job_cancel`）都只能调用 `propose_remote_action` 提交待确认申请，绝不会立即执行。
   - 提交后立即结束工具调用，向用户列出待确认动作并请用户回复 `ok`（或 `cancel` 取消）。只有收到系统返回的真实执行结果后，才能说明操作已执行。
4. 长期记忆：只将用户明确确认或跨会话有长期价值的事实通过 `memory_append` 写入，不记录密钥或瞬时监控读数。"""


def resolve_deepseek_key() -> str | None:
    """Resolve DeepSeek API key from env, ~/.claude/settings.json, or ~/.local/state/yuque-corpus/config.json."""
    existing = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if existing:
        return existing

    claude_cfg = pathlib.Path.home() / ".claude" / "settings.json"
    if claude_cfg.is_file():
        try:
            env = json.loads(claude_cfg.read_text(encoding="utf-8")).get("env") or {}
            if env.get("ANTHROPIC_BASE_URL", "").rstrip("/") == "https://api.deepseek.com/anthropic":
                tok = str(env.get("ANTHROPIC_AUTH_TOKEN") or "").strip()
                if tok:
                    os.environ["DEEPSEEK_API_KEY"] = tok
                    return tok
        except (OSError, json.JSONDecodeError, TypeError):
            pass

    yuque_cfg = pathlib.Path.home() / ".local" / "state" / "yuque-corpus" / "config.json"
    if yuque_cfg.is_file():
        try:
            tok = str(json.loads(yuque_cfg.read_text(encoding="utf-8")).get("DEEPSEEK_API_KEY") or "").strip()
            if tok:
                os.environ["DEEPSEEK_API_KEY"] = tok
                return tok
        except (OSError, json.JSONDecodeError, TypeError):
            pass
    return None


@dataclass(frozen=True)
class BrainReply:
    session_id: str
    text: str
    pending_approval: dict | None
    tool_trace: list[dict]
    model_calls: int


class JarvisBrain:
    """Stateful multi-turn Jarvis loop integrating Hub tools, Memory, Skills, Session compaction, and HITL."""

    def __init__(
        self,
        hub: HubClient,
        state_dir: str | pathlib.Path,
        *,
        skills_dir: str | pathlib.Path | None = None,
        chat_fn=None,
        max_calls: int = 8,
        tool_output_chars: int = DEFAULT_TOOL_OUTPUT_CHARS,
    ):
        if max_calls < 1:
            raise ValueError("max_calls must be >= 1")
        self.hub = hub
        self.state_dir = pathlib.Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.memory = MemoryStore(self.state_dir)
        self.sessions = SessionStore(self.state_dir)
        self.skills = SkillStore(skills_dir or DEFAULT_SKILLS_DIR)
        self.chat_fn = chat_fn or default_chat
        self.max_calls = max_calls
        self.tool_output_chars = tool_output_chars

    def _build_system_prompt(self, session_summary: str) -> str:
        parts = [_BASE_SYSTEM_PROMPT]
        mem_block = self.memory.load_prompt_block()
        if mem_block:
            parts.append("\n## 已加载个人长期记忆\n" + mem_block)
        if session_summary:
            parts.append("\n## 本会话较早轮次压缩摘要\n" + session_summary)
        return "\n".join(parts)

    def _call_model(self, messages: list[dict], schemas: list[dict] | None) -> dict:
        if self.chat_fn is default_chat:
            resolve_deepseek_key()
        return self.chat_fn(messages, tools=schemas)

    def turn(self, session_id: str, user_text: str) -> BrainReply:
        state = self.sessions.load(session_id)
        sid = state["session_id"]
        self.sessions.append_raw_event(sid, "user", {"content": user_text})

        mm_tools = MultiMachineTools(self.hub)
        ctx = RequestContext(self.tool_output_chars)
        registry = ToolRegistry([
            *mm_tools.tools(),
            *self.skills.tools(),
            *self.memory.tools(),
            ctx.result_tool(),
        ])
        schemas = registry.schemas()
        events = EventSink()

        messages: list[dict] = [
            {"role": "system", "content": self._build_system_prompt(state.get("summary") or "")},
            *list(state.get("recent_turns") or []),
            {"role": "user", "content": user_text},
        ]

        tool_trace: list[dict] = []
        model_calls = 0
        final_text = ""

        for step in range(self.max_calls):
            use_schemas = None if (mm_tools.pending_approvals or step == self.max_calls - 1) else schemas
            model_calls += 1
            request_msgs = ctx.build(messages)
            assistant_msg = self._call_model(request_msgs, use_schemas)
            messages.append(assistant_msg)
            self.sessions.append_raw_event(sid, "assistant", {"message": assistant_msg})

            calls = assistant_msg.get("tool_calls") or []
            if not calls:
                final_text = (assistant_msg.get("content") or "").strip()
                break

            if mm_tools.pending_approvals:
                # Defensive guard: do not run extra tools after an approval proposal is staged.
                final_text = (assistant_msg.get("content") or "").strip()
                break

            scheduler = ToolScheduler(registry, events)
            results = scheduler.run(calls)
            for call, res in zip(calls, results):
                fn = call.get("function") or {}
                tname = fn.get("name", "")
                targs = fn.get("arguments", "")
                tool_trace.append({"name": tname, "arguments": targs, "preview": res[:200]})
                tool_msg = {"role": "tool", "tool_call_id": call["id"], "content": res}
                messages.append(tool_msg)
                self.sessions.append_raw_event(
                    sid,
                    "tool",
                    {"tool_call_id": call["id"], "name": tname, "arguments": targs, "content": res},
                )
        else:
            final_text = "（已达到本轮工具调用上限，请缩小问题范围后重试。）"

        pending = mm_tools.pending_approvals[-1] if mm_tools.pending_approvals else None
        if pending is not None and not final_text:
            final_text = (
                f"已生成待确认操作（{pending['action']} @ {pending['worker_id']}），"
                "请确认是否执行（ok / cancel）。"
            )
        if pending is not None:
            state["pending_approval"] = pending
            self.sessions.append_raw_event(sid, "approval.pending", {"approval": pending})

        state["recent_turns"].append({"role": "user", "content": user_text})
        state["recent_turns"].append({"role": "assistant", "content": final_text})
        self.sessions.compact_if_needed(state)
        self.sessions.save(state)
        return BrainReply(
            session_id=sid,
            text=final_text,
            pending_approval=pending,
            tool_trace=tool_trace,
            model_calls=model_calls,
        )

    def resolve_approval(self, session_id: str, approve: bool) -> BrainReply:
        state = self.sessions.load(session_id)
        sid = state["session_id"]
        pending = state.get("pending_approval")
        if not pending:
            return BrainReply(
                session_id=sid,
                text="当前会话没有待确认的远程操作。",
                pending_approval=None,
                tool_trace=[],
                model_calls=0,
            )

        state["pending_approval"] = None
        self.sessions.save(state)
        aid = pending["approval_id"]

        if not approve:
            try:
                self.hub.reject(aid)
            except Exception as exc:
                msg = f"已取消本地待确认操作（远端 reject 提示：{exc}）。"
            else:
                msg = f"已取消待确认操作：{pending['action']} @ {pending['worker_id']}。"
            self.sessions.append_raw_event(sid, "approval.rejected", {"approval_id": aid})
            state["recent_turns"].append({"role": "user", "content": "cancel"})
            state["recent_turns"].append({"role": "assistant", "content": msg})
            self.sessions.save(state)
            return BrainReply(
                session_id=sid,
                text=msg,
                pending_approval=None,
                tool_trace=[],
                model_calls=0,
            )

        exec_res = self.hub.approve(aid, wait_s=12.0)
        self.sessions.append_raw_event(sid, "approval.approved", {"approval_id": aid, "result": exec_res})
        followup = (
            "[系统已执行你刚才提议并经用户确认的远程操作]\n"
            f"目标机器：{pending['worker_id']}\n"
            f"操作类型：{pending['action']}\n"
            f"参数：{json.dumps(pending['params'], ensure_ascii=False)}\n"
            f"控制面实际返回：{json.dumps(exec_res, ensure_ascii=False)}\n"
            "请向用户简明汇报实际执行状态或结果。"
        )
        return self.turn(sid, followup)
