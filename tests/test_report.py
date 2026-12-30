import json
import tempfile
import unittest
from pathlib import Path

import httpx
from _env import isolated_user_config

from medsegreport.config import load_config
from medsegreport.contracts import KeySlice, LabelStat, QuantResult
from medsegreport.report.llm import OpenAICompatClient
from medsegreport.report.prompt import parse_json_response
from medsegreport.report.service import generate_report


def _quant() -> QuantResult:
    return QuantResult(
        case_id="case_001",
        image_file="case_001.nii.gz",
        shape=[8, 8, 8],
        spacing_mm=[1.0, 1.0, 1.0],
        modality=["MRI"],
        labels=[LabelStat(label=1, name="A", voxels=27, volume_ml=0.027,
                          volume_ratio=0.05, bbox_vox=[1, 1, 1, 4, 4, 4],
                          centroid_mm=[2.0, 2.0, 2.0], components=1)],
        total_foreground_voxels=27,
        total_foreground_volume_ml=0.027,
        key_slices=[KeySlice(axis="axial", index=2, foreground_voxels=9, file="key_slices/axial_002.png")],
        model={"name": "demo", "version": "0.1.0", "backend": "nnunet"},
        disclaimer="AI 生成草稿，仅供科研与教学参考，需由临床医师复核，禁止直接用于诊疗决策。",
    )


class ReportTests(unittest.TestCase):
    def setUp(self):
        self._ctx = isolated_user_config()
        self._ctx.__enter__()

    def tearDown(self):
        self._ctx.__exit__(None, None, None)

    def test_llm_client_sends_text_and_image(self):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["body"] = json.loads(request.content)
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"impression":"ok"}'}}]})

        cfg = {"base_url": "https://example.com/v1", "api_key": "secret", "model": "vlm-test", "timeout": 10}
        client = OpenAICompatClient(cfg)
        original = httpx.Client

        def fake_client(**kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return original(**kwargs)

        import medsegreport.report.llm as llm_mod
        llm_mod.httpx.Client = fake_client
        try:
            text = client.chat("prompt", [b"PNGDATA"])
        finally:
            llm_mod.httpx.Client = original
        self.assertEqual(text, '{"impression":"ok"}')
        self.assertEqual(captured["url"], "https://example.com/v1/chat/completions")
        parts = captured["body"]["messages"][1]["content"]
        self.assertEqual(parts[0]["type"], "text")
        self.assertEqual(parts[1]["type"], "image_url")
        self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(parse_json_response(text), {"impression": "ok"})

    def test_report_disabled_by_default(self):
        cfg = load_config()
        report = generate_report(_quant(), cfg=cfg)
        self.assertEqual(report.status, "disabled")
        self.assertTrue(report.review_required)
        self.assertIn("禁止直接用于诊疗决策", report.disclaimer)

    def test_report_failure_degrades(self):
        cfg = load_config()
        cfg["llm"].update(enabled=True, base_url="http://127.0.0.1:1/v1", api_key="", timeout=1)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "key_slices").mkdir()
            (Path(tmp) / "key_slices" / "axial_002.png").write_bytes(b"\x89PNG")
            report = generate_report(_quant(), slices_dir=Path(tmp), cfg=cfg)
        self.assertEqual(report.status, "failed")
        self.assertTrue(report.error)
        self.assertTrue(report.review_required)


if __name__ == "__main__":
    unittest.main()
