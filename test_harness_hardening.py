"""Tests for harness hardening: final-slot synthesis, doom-loop guard, and model.py env overrides."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import threading
import unittest
from unittest.mock import patch

import agent
import model


class HarnessHardeningTests(unittest.TestCase):
    def test_model_env_override_and_reasoning_content_strip(self):
        captured = {}

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                captured["path"] = self.path
                captured["auth"] = self.headers.get("Authorization")
                captured["body"] = json.loads(self.rfile.read(length).decode("utf-8"))
                payload = {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "ok-from-custom",
                                "reasoning_content": "hidden chain",
                            },
                        }
                    ]
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        httpd = HTTPServer(("127.0.0.1", 0), _Handler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            with patch.dict(
                os.environ,
                {
                    "NANO_AGENT_ENDPOINT": f"http://127.0.0.1:{port}/v1",
                    "NANO_AGENT_MODEL": "qoder-team/qfmodel",
                    "NANO_AGENT_API_KEY": "",
                },
                clear=False,
            ):
                msg = model.chat([{"role": "user", "content": "ping"}])
            self.assertEqual(captured["path"], "/v1/chat/completions")
            self.assertEqual(captured["body"]["model"], "qoder-team/qfmodel")
            self.assertEqual(msg["content"], "ok-from-custom")
            self.assertNotIn("reasoning_content", msg)
        finally:
            httpd.shutdown()
            httpd.server_close()
            t.join(timeout=2.0)

    def test_final_slot_tool_calls_ignored_and_synthesized(self):
        call_idx = 0

        def fake_chat(messages, tools=None, **kwargs):
            nonlocal call_idx
            call_idx += 1
            if tools == [] and any("已达步数上限，请勿调用任何工具" in str(m.get("content", "")) for m in messages):
                return {"role": "assistant", "content": "已基于前序工具结果完成最终总结。"}
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{call_idx}",
                        "type": "function",
                        "function": {"name": "list_files", "arguments": "{}"},
                    }
                ],
            }

        with patch.object(agent, "chat", fake_chat):
            report = agent.run_agent("检查材料", max_calls=4, review=False, ergonomic_v5=True)
        self.assertEqual(report["status"], "answered")
        self.assertIn("最终总结", report["answer"])
        self.assertTrue(any(e["type"] == "actor.final_slot_tool_calls_ignored" for e in report["events"]))

    def test_doom_loop_warning_emitted_on_repeated_identical_tool_error(self):
        step = 0

        def fake_chat(messages, tools=None, **kwargs):
            nonlocal step
            step += 1
            if any("检测到对" in str(m.get("content", "")) and "连续失败" in str(m.get("content", "")) for m in messages):
                return {"role": "assistant", "content": "收到熔断提醒，停止重试。"}
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"err_{step}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": "nonexistent_xyz.md"})},
                    }
                ],
            }

        with patch.object(agent, "chat", fake_chat):
            report = agent.run_agent("读不存在的文件", max_calls=6, review=False)
        self.assertEqual(report["status"], "answered")
        self.assertIn("停止重试", report["answer"])
        self.assertTrue(any(e["type"] == "actor.doom_loop_warning" for e in report["events"]))


if __name__ == "__main__":
    unittest.main()
