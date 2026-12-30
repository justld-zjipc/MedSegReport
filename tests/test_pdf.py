"""Tests for PDF report export (core renderer, CLI and Web)."""
from __future__ import annotations

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import nibabel as nib
import numpy as np
from _env import isolated_user_config
from fastapi.testclient import TestClient

from medsegreport import cli
from medsegreport.contracts import KeySlice, QuantResult, ReportResult
from medsegreport.report.pdf import render_report_pdf, write_report_pdf
from medsegreport.storage import write_json_atomic
from medsegreport.web.app import app


def _quant() -> QuantResult:
    return QuantResult(
        case_id="case_pdf",
        image_file="case_pdf.nii.gz",
        shape=[8, 8, 8],
        spacing_mm=[1.0, 1.0, 1.0],
        modality=["MRI"],
        labels=[{
            "label": 1, "name": "Anterior", "voxels": 27, "volume_ml": 0.027,
            "volume_ratio": 0.05, "bbox_vox": [1, 1, 1, 4, 4, 4],
            "centroid_mm": [2.0, 2.0, 2.0], "components": 1,
        }],
        total_foreground_voxels=27,
        total_foreground_volume_ml=0.027,
        key_slices=[KeySlice(axis="axial", index=2, foreground_voxels=9, file="slice_cache/axial_002_overlay.png")],
        model={"name": "demo", "version": "0.1.0", "backend": "nnunet"},
        disclaimer="AI 生成草稿，仅供科研与教学参考，需由临床医师复核，禁止直接用于诊疗决策。",
    )


def _report(selected: list[KeySlice] | None = None, status: str = "generated") -> ReportResult:
    return ReportResult(
        status=status, case_id="case_pdf",
        model={"name": "demo", "version": "0.1.0", "backend": "nnunet"},
        provider={"model": "vlm-test", "base_url": "https://example.com/v1"},
        findings=["测试所见 <安全转义>"], impression="测试印象",
        recommendation="人工复核", uncertainty="样本量有限",
        disclaimer="AI 生成草稿，仅供科研与教学参考，需由临床医师复核，禁止直接用于诊疗决策。",
        quant_file="quant.json", selected_slices=selected or [],
    )


class PdfExportTests(unittest.TestCase):
    def setUp(self):
        self._ctx = isolated_user_config()
        self._ctx.__enter__()
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._old_runs = os.environ.get("MEDSEGREPORT_RUNS_DIR")
        os.environ["MEDSEGREPORT_RUNS_DIR"] = str(self.root / "runs")
        self.rdir = self.root / "runs" / "infer-pdf"
        self.rdir.mkdir(parents=True)
        write_json_atomic(self.rdir / "quant.json", _quant().model_dump())
        write_json_atomic(self.rdir / "meta.json", {"task": "infer", "status": "done", "run_id": "infer-pdf"})
        nib.save(nib.Nifti1Image(np.ones((8, 8, 8), dtype=np.float32), np.eye(4)), str(self.rdir / "input.nii.gz"))
        mask = np.zeros((8, 8, 8), dtype=np.int16)
        mask[1:4, 1:4, 1:4] = 1
        nib.save(nib.Nifti1Image(mask, np.eye(4)), str(self.rdir / "mask.nii.gz"))
        cache = self.rdir / "slice_cache"
        cache.mkdir()
        # Minimal valid 1x1 PNG so reportlab can embed it.
        (cache / "axial_002_overlay.png").write_bytes(
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
            b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
        )

    def tearDown(self):
        if self._old_runs is None:
            os.environ.pop("MEDSEGREPORT_RUNS_DIR", None)
        else:
            os.environ["MEDSEGREPORT_RUNS_DIR"] = self._old_runs
        self._tmp.cleanup()
        self._ctx.__exit__(None, None, None)

    def test_render_pdf_with_chinese_and_selected_slice(self):
        selected = _quant().key_slices
        blob = render_report_pdf(_quant(), _report(selected), slices_dir=self.rdir)
        self.assertTrue(blob.startswith(b"%PDF-"))
        self.assertIn(b"STSong-Light", blob)
        self.assertIn(b"/Subtype /Image", blob)
        no_image = render_report_pdf(_quant(), _report(), slices_dir=self.rdir)
        self.assertNotIn(b"/Subtype /Image", no_image)

    def test_write_report_pdf_and_cli(self):
        write_json_atomic(self.rdir / "report.json", _report(_quant().key_slices).model_dump())
        out = write_report_pdf(self.rdir / "quant.json")
        self.assertEqual(out, self.rdir / "report.pdf")
        self.assertTrue(out.read_bytes().startswith(b"%PDF-"))
        custom = self.rdir / "custom.pdf"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["pdf", "--run", str(self.rdir), "--out", str(custom)])
        self.assertEqual(rc, 0)
        self.assertIn("PDF 已生成", buf.getvalue())
        self.assertTrue(custom.is_file())
        self.assertEqual(cli.main(["pdf"]), 2)
        (self.rdir / "report.json").unlink()
        self.assertEqual(cli.main(["pdf", "--run", str(self.rdir)]), 1)

    def test_web_pdf_endpoint(self):
        client = TestClient(app)
        self.assertEqual(client.get("/api/runs/infer-pdf/report.pdf").status_code, 404)
        write_json_atomic(self.rdir / "report.json", _report(_quant().key_slices).model_dump())
        resp = client.get("/api/runs/infer-pdf/report.pdf")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["content-type"], "application/pdf")
        self.assertIn("attachment", resp.headers["content-disposition"])
        self.assertTrue(resp.content.startswith(b"%PDF-"))
        self.assertIn(b"/Subtype /Image", resp.content)


if __name__ == "__main__":
    unittest.main()
