"""Tests for interactive slice filtering, on-demand rendering and manual report picking."""
from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
from _env import isolated_user_config
from fastapi.testclient import TestClient

from medsegreport.config import save_user_config
from medsegreport.infer.slices import (
    DISPLAY_MODES,
    SliceSource,
    render_slice,
    select_slice_indices,
    volume_window,
)
from medsegreport.storage import write_json_atomic
from medsegreport.web.app import app


def _make_run(rdir: Path, shape=(8, 10, 12), zooms=(1.0, 1.0, 2.0)):
    rdir.mkdir(parents=True, exist_ok=True)
    img = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape) * 0.1
    mask = np.zeros(shape, dtype=np.int16)
    mask[1:7, 2:8, 3:6] = 1
    mask[1:5, 1:4, 7:10] = 2
    nib.save(nib.Nifti1Image(img, np.diag([*zooms, 1.0])), str(rdir / "input.nii.gz"))
    nib.save(nib.Nifti1Image(mask, np.diag([*zooms, 1.0])), str(rdir / "mask.nii.gz"))
    quant = {
        "case_id": "demo",
        "image_file": "demo.nii.gz",
        "shape": list(shape),
        "spacing_mm": list(zooms),
        "modality": ["MRI"],
        "labels": [
            {"label": 1, "name": "A", "voxels": 108, "volume_ml": 0.216,
             "volume_ratio": 0.1, "bbox_vox": [1, 2, 3, 7, 8, 6],
             "centroid_mm": [4.0, 5.0, 9.0], "components": 1},
            {"label": 2, "name": "B", "voxels": 36, "volume_ml": 0.072,
             "volume_ratio": 0.03, "bbox_vox": [1, 1, 7, 5, 4, 10],
             "centroid_mm": [3.0, 2.5, 16.0], "components": 1},
        ],
        "total_foreground_voxels": 144,
        "total_foreground_volume_ml": 0.288,
        "key_slices": [],
        "model": {"name": "demo", "version": "0.1.0", "backend": "nnunet"},
        "disclaimer": "AI 生成草稿，仅供科研与教学参考，需由临床医师复核，禁止直接用于诊疗决策。",
    }
    write_json_atomic(rdir / "quant.json", quant)
    write_json_atomic(rdir / "meta.json", {"task": "infer", "status": "done", "run_id": rdir.name})
    return quant


class SliceWorkbenchTests(unittest.TestCase):
    def setUp(self):
        self._ctx = isolated_user_config()
        self._ctx.__enter__()
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._old_runs = os.environ.get("MEDSEGREPORT_RUNS_DIR")
        os.environ["MEDSEGREPORT_RUNS_DIR"] = str(self.root / "runs")
        self.rdir = self.root / "runs" / "infer-demo"
        _make_run(self.rdir)
        self.source = SliceSource(self.rdir, {"A": 1, "B": 2}, [1.0, 1.0, 2.0])

    def tearDown(self):
        if self._old_runs is None:
            os.environ.pop("MEDSEGREPORT_RUNS_DIR", None)
        else:
            os.environ["MEDSEGREPORT_RUNS_DIR"] = self._old_runs
        self._tmp.cleanup()
        self._ctx.__exit__(None, None, None)

    def test_select_indices_step_threshold_sort_and_peak(self):
        areas = np.array([0, 0, 3, 10, 5, 0, 7])
        idx, peak = select_slice_indices(areas, step=2, min_area=4, sort="index")
        self.assertEqual(peak, 3)
        self.assertEqual(idx, [3, 4, 6])
        idx, _ = select_slice_indices(areas, step=1, min_area=3, sort="area")
        self.assertEqual(idx, [3, 6, 4, 2])

    def test_volume_window_and_three_display_modes(self):
        img = np.ones((10, 10), dtype=np.float32) * 5
        img[0, 0] = 100
        lo, hi = volume_window(img, (1.0, 99.0))
        self.assertAlmostEqual(lo, 5.0, places=4)
        self.assertLess(hi, 100.0)
        msk = np.zeros((10, 10), dtype=np.int16)
        msk[2:5, 2:5] = 1
        for mode in DISPLAY_MODES:
            pil = render_slice(img, msk, {"A": 1}, lo=0.0, hi=10.0,
                               spacing=[1.0, 1.0], axis_name="axial", index=4,
                               area=9, mode=mode)
            self.assertGreaterEqual(pil.width, 270)
            self.assertGreater(pil.height, 36)
        with self.assertRaises(ValueError):
            render_slice(img, msk, {"A": 1}, lo=0.0, hi=10.0, spacing=[1.0, 1.0],
                         axis_name="axial", index=4, area=9, mode="bad")

    def test_slice_source_info_and_cache(self):
        result = self.source.info("axial", step=2, min_area=0, sort="index", limit=36)
        self.assertEqual(result.depth, 12)
        self.assertEqual(result.step, 2)
        self.assertEqual([i.index for i in result.items], [0, 2, 3, 4, 6, 8, 10])
        self.assertIn(result.peak_index, [i.index for i in result.items])
        self.assertTrue(any(i.is_peak for i in result.items))
        self.assertEqual(result.items[0].coordinate_mm, 0.0)
        path = self.source.cache_path("axial", result.peak_index)
        self.assertTrue(path.is_file())
        self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(self.source.key_slice("axial", result.peak_index).foreground_voxels,
                         int(self.source.areas("axial")[result.peak_index]))
        with self.assertRaises(IndexError):
            self.source.render("axial", 999)

    def test_web_slice_endpoints_and_manual_report(self):
        client = TestClient(app)
        listing = client.get("/api/runs/infer-demo/slices", params={"axis": "axial", "step": 2, "min_area": 1})
        self.assertEqual(listing.status_code, 200)
        data = listing.json()
        self.assertEqual(data["axis"], "axial")
        self.assertTrue(data["items"])
        item = data["items"][0]
        image = client.get(f"/api/runs/infer-demo/slice-image/{item['axis']}/{item['index']}")
        self.assertEqual(image.status_code, 200)
        self.assertEqual(image.headers["content-type"], "image/png")
        self.assertEqual(image.content[:8], b"\x89PNG\r\n\x1a\n")
        preview = client.get("/api/runs/infer-demo/slice-image/axial/4", params={"target": 512})
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(client.get("/api/runs/infer-demo/slices", params={"axis": "bad"}).status_code, 422)
        self.assertEqual(client.get("/api/runs/infer-demo/slice-image/axial/999").status_code, 404)

        save_user_config({
            "enabled": True, "base_url": "https://example.com/v1", "model": "vlm-test",
            "api_key": "sk-test", "max_slices": 2, "send_images": True,
        })
        captured = {}

        def fake_chat(self, prompt, images=None, system_prompt=None):
            captured["prompt"] = prompt
            captured["images"] = images or []
            captured["system_prompt"] = system_prompt
            return ('{"findings":["测试所见"],"diagnosis":"影像诊断倾向",'
                    '"differential":"鉴别诊断","basis":"诊断依据"}')

        picks = [{"axis": "axial", "index": 4}, {"axis": "coronal", "index": 5}]
        with patch("medsegreport.report.llm.OpenAICompatClient.chat", autospec=True, side_effect=fake_chat):
            too_many = client.post("/api/runs/infer-demo/report",
                                   json={"slices": picks + [{"axis": "sagittal", "index": 3}]})
            self.assertEqual(too_many.status_code, 422)
            resp = client.post("/api/runs/infer-demo/report", json={"slices": picks})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "generated")
        self.assertEqual([(s["axis"], s["index"]) for s in body["selected_slices"]],
                         [("axial", 4), ("coronal", 5)])
        self.assertEqual(len(captured["images"]), 2)
        self.assertIn('"index": 4', captured["prompt"])
        saved = json.loads((self.rdir / "report.json").read_text())
        self.assertEqual(saved["selected_slices"], body["selected_slices"])

    def test_web_templates_page_and_selected_slices_zip(self):
        client = TestClient(app)
        page = client.get("/templates")
        self.assertEqual(page.status_code, 200)
        self.assertIn("报告模板管理", page.text)
        self.assertEqual(client.get("/api/runs/infer-demo/selected-slices.zip").status_code, 422)
        self.assertEqual(client.get("/api/runs/infer-demo/selected-slices.zip",
                                    params={"keys": "bad"}).status_code, 422)
        resp = client.get("/api/runs/infer-demo/selected-slices.zip",
                          params={"keys": "axial:4,coronal:5,axial:4"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["content-type"], "application/zip")
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            self.assertEqual(sorted(zf.namelist()), ["axial_004_overlay.png", "coronal_005_overlay.png"])

    def test_web_infer_defaults_to_manual_report(self):
        import inspect

        from medsegreport.web import app as app_mod
        sig = inspect.signature(app_mod.api_infer)
        self.assertFalse(sig.parameters["with_report"].default.default)

    def test_multichannel_run_slices(self):
        from medsegreport.infer.slices import input_channel_paths, input_image_path

        affine = np.diag([1.0, 1.0, 2.0, 1.0])
        ch0 = self.rdir / "input_0000.nii.gz"
        (self.rdir / "input.nii.gz").rename(ch0)
        ch1 = self.rdir / "input_0001.nii.gz"
        nib.save(nib.Nifti1Image(np.full((8, 10, 12), 7.0, dtype=np.float32), affine), str(ch1))
        self.assertEqual(input_channel_paths(self.rdir), [ch0, ch1])
        self.assertEqual(input_image_path(self.rdir), ch0)
        source = SliceSource(self.rdir, {"background": 0, "A": 1, "B": 2}, [1.0, 1.0, 2.0])
        self.assertEqual(source.image.shape, (8, 10, 12))

        client = TestClient(app)
        self.assertEqual(client.get("/api/runs/infer-demo/slices").status_code, 200)
        img = client.get("/api/runs/infer-demo/slice-image/axial/4")
        self.assertEqual(img.status_code, 200)
        self.assertTrue(img.content.startswith(b"\x89PNG"))
        zip_resp = client.get("/api/runs/infer-demo/selected-slices.zip", params={"keys": "axial:4"})
        self.assertEqual(zip_resp.status_code, 200)

    def test_web_token_auth(self):
        client = TestClient(app)
        old = os.environ.get("MEDSEGREPORT_WEB_TOKEN")
        os.environ["MEDSEGREPORT_WEB_TOKEN"] = "secret-token"
        try:
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.get("/api/state").status_code, 401)
            self.assertEqual(
                client.get("/api/state", headers={"X-Auth-Token": "secret-token"}).status_code, 200)
            self.assertEqual(
                client.get("/api/state", params={"token": "secret-token"}).status_code, 200)
            self.assertEqual(
                client.get("/api/state", headers={"X-Auth-Token": "wrong"}).status_code, 401)
            self.assertEqual(
                client.get("/api/runs/infer-demo/slice-image/axial/4").status_code, 401)
        finally:
            if old is None:
                os.environ.pop("MEDSEGREPORT_WEB_TOKEN", None)
            else:
                os.environ["MEDSEGREPORT_WEB_TOKEN"] = old


if __name__ == "__main__":
    unittest.main()
