import contextlib
import io
import unittest
from unittest.mock import patch

import httpx
from _env import isolated_user_config

from medsegreport import cli
from medsegreport.logging_conf import log_file_path
from medsegreport.report.llm import LLMError, OpenAICompatClient

SECRET = "sk-dummy00000000000000000000001701"


class LoggingTests(unittest.TestCase):
    def setUp(self):
        self._ctx = isolated_user_config()
        self._ctx.__enter__()

    def tearDown(self):
        self._ctx.__exit__(None, None, None)

    def test_llm_transient_disconnect_is_logged_and_retried(self):
        calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            if len(calls) == 1:
                raise httpx.RemoteProtocolError("Server disconnected without sending a response")
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"impression":"ok"}'}}]})

        cfg = {"base_url": "https://api.deepseek.com", "api_key": SECRET, "model": "deepseek-flash",
               "thinking": "disabled", "send_images": True, "timeout": 10}
        original = httpx.Client

        def fake_client(**kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return original(**kwargs)

        with patch("medsegreport.report.llm.httpx.Client", side_effect=fake_client):
            text = OpenAICompatClient(cfg).chat("prompt", [b"PNGDATA"])

        self.assertEqual(text, '{"impression":"ok"}')
        self.assertEqual(len(calls), 2)
        log_text = log_file_path().read_text(encoding="utf-8")
        for needle in ("LLM 请求开始", "LLM 传输异常", "RemoteProtocolError",
                       "Server disconnected without sending a response", "LLM 请求成功"):
            self.assertIn(needle, log_text)
        self.assertNotIn(SECRET, log_text)

    def test_llm_http_failure_is_logged_without_key(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, text=f"invalid api key {SECRET}")

        cfg = {"base_url": "https://api.deepseek.com", "api_key": SECRET, "model": "deepseek-flash",
               "timeout": 10, "max_attempts": 1}
        original = httpx.Client

        def fake_client(**kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return original(**kwargs)

        stderr = io.StringIO()
        with patch("medsegreport.report.llm.httpx.Client", side_effect=fake_client):
            with contextlib.redirect_stderr(stderr):
                with self.assertRaises(LLMError):
                    OpenAICompatClient(cfg).chat("prompt")

        log_text = log_file_path().read_text(encoding="utf-8")
        self.assertIn("LLM 调用失败", log_text)
        self.assertIn("HTTP 401", log_text)
        self.assertNotIn(SECRET, log_text)
        self.assertNotIn(SECRET, stderr.getvalue())

    def test_cli_writes_operation_log(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli.main(["llm-config", "--show"]), 0)
        self.assertTrue(log_file_path().exists())
        self.assertIn("命令开始 cmd=llm-config", log_file_path().read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
