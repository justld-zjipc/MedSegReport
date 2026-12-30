import contextlib
import io
import json
import os
import stat
import unittest
from unittest.mock import patch

import httpx
from _env import isolated_user_config
from fastapi.testclient import TestClient

from medsegreport import cli
from medsegreport.config import (
    clear_user_config,
    load_config,
    public_llm_config,
    save_user_config,
    user_config_path,
)
from medsegreport.report.llm import LLMError, OpenAICompatClient
from medsegreport.web.app import app

SECRET = "sk-dummy00000000000000000000001701"


class LLMConfigTests(unittest.TestCase):
    def setUp(self):
        self._ctx = isolated_user_config()
        self._ctx.__enter__()

    def tearDown(self):
        self._ctx.__exit__(None, None, None)

    def test_user_config_persistence_and_permissions(self):
        save_user_config({"enabled": True, "base_url": "https://api.deepseek.com/",
                          "model": "deepseek-flash", "api_key": SECRET, "thinking": "disabled"})
        path = user_config_path()
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)
        cfg = load_config()
        self.assertTrue(cfg["llm"]["enabled"])
        self.assertEqual(cfg["llm"]["base_url"], "https://api.deepseek.com")
        self.assertEqual(cfg["llm"]["api_key"], SECRET)
        self.assertEqual(cfg["llm"]["thinking"], "disabled")
        self.assertEqual(cfg["llm"]["api_key_source"], "user")
        public = public_llm_config(cfg)
        self.assertNotIn(SECRET, json.dumps(public, ensure_ascii=False))
        self.assertEqual(public["api_key_masked"], "sk-dum********1701")
        self.assertTrue(public["has_api_key"])

    def test_env_overrides_user_config(self):
        save_user_config({"enabled": True, "model": "deepseek-flash", "api_key": SECRET})
        with patch.dict(os.environ, {"MEDSEGREPORT_LLM_MODEL": "custom-model",
                                     "MEDSEGREPORT_LLM_API_KEY": "sk-env-key"}):
            cfg = load_config()
        self.assertEqual(cfg["llm"]["model"], "custom-model")
        self.assertEqual(cfg["llm"]["api_key"], "sk-env-key")
        self.assertEqual(cfg["llm"]["api_key_source"], "env")
        self.assertEqual(cfg["llm"]["config_source"], "env")

    def test_api_key_keep_and_clear(self):
        save_user_config({"api_key": SECRET})
        save_user_config({"model": "deepseek-flash"})
        self.assertEqual(load_config()["llm"]["api_key"], SECRET)
        save_user_config({"api_key": ""})
        self.assertEqual(load_config()["llm"]["api_key"], "")
        self.assertEqual(public_llm_config(load_config())["api_key_source"], "none")

    def test_llm_client_thinking_and_send_images(self):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(request.content)
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"impression":"ok"}'}}]})

        cfg = {"base_url": "https://api.deepseek.com", "api_key": SECRET, "model": "deepseek-flash",
               "thinking": "disabled", "send_images": False, "timeout": 10}
        original = httpx.Client

        def fake_client(**kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return original(**kwargs)

        with patch("medsegreport.report.llm.httpx.Client", side_effect=fake_client):
            text = OpenAICompatClient(cfg).chat("prompt", [b"PNGDATA"])
        self.assertEqual(text, '{"impression":"ok"}')
        self.assertEqual(captured["body"]["thinking"], {"type": "disabled"})
        self.assertEqual(captured["body"]["messages"][1]["content"], [{"type": "text", "text": "prompt"}])

        def fail_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, text=f"invalid key {SECRET}")

        def fake_fail_client(**kwargs):
            kwargs["transport"] = httpx.MockTransport(fail_handler)
            return original(**kwargs)

        with patch("medsegreport.report.llm.httpx.Client", side_effect=fake_fail_client):
            with self.assertRaises(LLMError) as ctx:
                OpenAICompatClient(cfg).chat("prompt")
        self.assertNotIn(SECRET, str(ctx.exception))

    def test_web_api_state_and_llm_config(self):
        client = TestClient(app)
        state = client.get("/api/state").json()
        self.assertNotIn(SECRET, json.dumps(state, ensure_ascii=False))
        self.assertFalse(state["llm"]["enabled"])

        saved = client.put("/api/llm/config", json={
            "enabled": True, "base_url": "https://api.deepseek.com", "model": "deepseek-flash",
            "api_key": SECRET, "thinking": "disabled", "send_images": True,
        })
        self.assertEqual(saved.status_code, 200)
        self.assertNotIn(SECRET, saved.text)
        self.assertEqual(saved.json()["api_key_masked"], "sk-dum********1701")
        self.assertTrue(client.get("/api/state").json()["llm"]["enabled"])

        with patch("medsegreport.web.app.OpenAICompatClient.chat", return_value="OK"):
            tested = client.post("/api/llm/test", json={})
        self.assertEqual(tested.status_code, 200)
        self.assertEqual(tested.json()["reply"], "OK")

        bad = client.put("/api/llm/config", json={"base_url": "ftp://bad"})
        self.assertEqual(bad.status_code, 422)

        cleared = client.delete("/api/llm/config")
        self.assertEqual(cleared.status_code, 200)
        self.assertFalse(cleared.json()["has_api_key"])

    def test_cli_llm_config_show_masks_key(self):
        save_user_config({"enabled": True, "api_key": SECRET, "model": "deepseek-flash"})
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli.main(["llm-config", "--show"]), 0)
        out = buf.getvalue()
        self.assertNotIn(SECRET, out)
        self.assertIn("sk-dum********1701", out)

    def test_clear_user_config(self):
        save_user_config({"enabled": True, "api_key": SECRET})
        clear_user_config()
        self.assertFalse(user_config_path().exists())
        self.assertFalse(load_config()["llm"]["enabled"])


if __name__ == "__main__":
    unittest.main()
