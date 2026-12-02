"""Unit tests for jarvis.telegram_bot (allowlist, commands, HITL inline buttons, chunking, token redaction)."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from jarvis.brain import BrainReply, JarvisBrain
from jarvis.telegram_bot import JarvisTelegramBot, TelegramAPI, chunk_telegram_text, markdown_to_telegram_html


class _FakeTGAPI:
    def __init__(self):
        self.sent: list[dict] = []
        self.callbacks: list[tuple[str, str]] = []

    def send_message(
        self,
        chat_id: int,
        text: str,
        *,
        reply_markup: dict | None = None,
        parse_mode: str | None = None,
    ) -> dict:
        self.sent.append({"chat_id": chat_id, "text": text, "reply_markup": reply_markup, "parse_mode": parse_mode})
        return {"message_id": len(self.sent)}

    def answer_callback_query(self, callback_query_id: str, text: str = "") -> None:
        self.callbacks.append((callback_query_id, text))


class _FakeHub:
    def __init__(self):
        self.approved: list[str] = []
        self.rejected: list[str] = []

    def list_workers(self):
        return []

    def approve(self, approval_id: str, wait_s: float = 12.0):
        self.approved.append(approval_id)
        return {"ok": True, "approval_id": approval_id, "status": "succeeded"}

    def reject(self, approval_id: str):
        self.rejected.append(approval_id)
        return {"ok": True}


class TelegramBotUnitTests(unittest.TestCase):
    def test_chunk_telegram_text_splits_cleanly(self):
        long_text = "\n".join(f"line-{i:04d} " + ("x" * 60) for i in range(100))
        chunks = chunk_telegram_text(long_text, max_len=500)
        self.assertGreater(len(chunks), 5)
        for c in chunks:
            self.assertLessEqual(len(c), 500)

    def test_allowlist_blocks_strangers_and_routes_owner_commands(self):
        calls = []

        def resident_fn(messages, tools=None):
            calls.append(("resident", messages[-1]["content"]))
            return {"role": "assistant", "content": "daily answer"}

        def smart_fn(messages, tools=None):
            calls.append(("smart", messages[-1]["content"]))
            return {"role": "assistant", "content": "smart answer"}

        with tempfile.TemporaryDirectory() as tmp:
            brain = JarvisBrain(
                hub=_FakeHub(),
                state_dir=tmp,
                chat_fn=resident_fn,
                smart_chat_fn=smart_fn,
            )
            try:
                brain.core.upsert_project("jarvis", name="Jarvis")
                brain.core.create_session(session_id="ls-tg-test", project_slug="jarvis", title="TG Test")
                api = _FakeTGAPI()
                bot = JarvisTelegramBot(api, brain, allowed_user_ids={10001})

                # Non-owner must be silently ignored
                handled = bot.handle_update({"message": {"from": {"id": 99999}, "chat": {"id": 99999}, "text": "hi"}})
                self.assertFalse(handled)
                self.assertEqual(api.sent, [])
                self.assertEqual(calls, [])

                # Owner /sessions command
                self.assertTrue(
                    bot.handle_update({"message": {"from": {"id": 10001}, "chat": {"id": 10001}, "text": "/sessions"}})
                )
                self.assertIn("ls-tg-test", api.sent[-1]["text"])

                # Owner daily & /think turns
                self.assertTrue(
                    bot.handle_update({"message": {"from": {"id": 10001}, "chat": {"id": 10001}, "text": "hello"}})
                )
                self.assertTrue(
                    bot.handle_update({"message": {"from": {"id": 10001}, "chat": {"id": 10001}, "text": "/think plan"}})
                )
                self.assertEqual(calls, [("resident", "hello"), ("smart", "plan")])
                self.assertEqual(api.sent[-2]["text"], "daily answer")
                self.assertEqual(api.sent[-1]["text"], "smart answer")
            finally:
                brain.close()

    def test_hitl_inline_keyboard_and_callback_approve(self):
        with tempfile.TemporaryDirectory() as tmp:
            hub = _FakeHub()
            brain = JarvisBrain(
                hub=hub,
                state_dir=tmp,
                chat_fn=lambda msgs, tools=None: {"role": "assistant", "content": "executed"},
            )
            try:
                # Stub a pending approval reply directly
                orig_turn = brain.turn
                brain.turn = lambda sid, text, **kw: BrainReply(
                    session_id=sid,
                    text="请确认是否执行",
                    pending_approval={"approval_id": "apr-123", "worker_id": "nju-beast", "action": "job_start", "params": {}},
                    tool_trace=[],
                    model_calls=1,
                )
                api = _FakeTGAPI()
                bot = JarvisTelegramBot(api, brain, allowed_user_ids={10001})

                bot.handle_update({"message": {"from": {"id": 10001}, "chat": {"id": 10001}, "text": "run job"}})
                markup = api.sent[-1]["reply_markup"]
                self.assertIsNotNone(markup)
                self.assertEqual(markup["inline_keyboard"][0][0]["callback_data"], "approve:apr-123")
                self.assertEqual(markup["inline_keyboard"][0][1]["callback_data"], "reject:apr-123")

                # Persist pending_approval in session store & restore real turn for followup
                st = brain.sessions.load("tg-10001")
                st["pending_approval"] = {"approval_id": "apr-123", "worker_id": "nju-beast", "action": "job_start", "params": {}}
                brain.sessions.save(st)
                brain.turn = orig_turn

                # Stranger callback ignored
                self.assertFalse(
                    bot.handle_update({
                        "callback_query": {
                            "id": "cb-bad",
                            "from": {"id": 88888},
                            "data": "approve:apr-123",
                            "message": {"chat": {"id": 10001}},
                        }
                    })
                )
                self.assertEqual(hub.approved, [])

                # Owner callback executes approve
                self.assertTrue(
                    bot.handle_update({
                        "callback_query": {
                            "id": "cb-ok",
                            "from": {"id": 10001},
                            "data": "approve:apr-123",
                            "message": {"chat": {"id": 10001}},
                        }
                    })
                )
                self.assertEqual(hub.approved, ["apr-123"])
                self.assertEqual(api.sent[-1]["text"], "executed")
            finally:
                brain.close()

    def test_markdown_to_telegram_html_renders_common_constructs(self):
        md = (
            "## 状态概览\n"
            "- **nju-beast**: `online` <ok>\n"
            "- *延迟*: ~~旧值~~ [文档](https://example.com/a?x=1&y=2)\n"
            "> 提示信息\n"
            "```python\nprint(1 < 2)\n```"
        )
        rendered = markdown_to_telegram_html(md)
        self.assertIn("<b>状态概览</b>", rendered)
        self.assertIn("<b>nju-beast</b>: <code>online</code> &lt;ok&gt;", rendered)
        self.assertIn("<i>延迟</i>: <s>旧值</s>", rendered)
        self.assertIn('<a href="https://example.com/a?x=1&amp;y=2">文档</a>', rendered)
        self.assertIn("<blockquote>提示信息</blockquote>", rendered)
        self.assertIn('<pre><code class="language-python">print(1 &lt; 2)</code></pre>', rendered)

    def test_markdown_table_renders_as_aligned_pre_block(self):
        narrow = "| Node | State |\n| :--- | :--- |\n| dmit | ok |\n| beast | ok |"
        r_narrow = markdown_to_telegram_html(narrow)
        self.assertIn("<pre>", r_narrow)
        self.assertIn("dmit  | ok", r_narrow)

        wide = (
            "| 节点 | 状态 | 详细角色说明 |\n"
            "| :--- | :--- | :--- |\n"
            "| nju-beast | online | RTX 5060 Ti 16GB 算力开发机 |\n"
        )
        r_wide = markdown_to_telegram_html(wide)
        self.assertIn("<pre>", r_wide)
        self.assertIn("nju-beast | online | RTX 5060 Ti 16GB 算力开发机", r_wide)
        self.assertNotIn("| :--- |", r_wide)

    def test_telegram_api_redacts_token_on_network_error(self):
        api = TelegramAPI("123456:SUPER_SECRET_TG_TOKEN", api_base="http://127.0.0.1:1", timeout_s=0.2)
        with self.assertRaises(RuntimeError) as ctx:
            api.get_me()
        self.assertNotIn("SUPER_SECRET_TG_TOKEN", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
