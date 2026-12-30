"""Tests for department + exam report templates, Web CRUD, CLI and PDF rendering."""
from __future__ import annotations

import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from _env import isolated_user_config
from fastapi.testclient import TestClient

from medsegreport import cli
from medsegreport.contracts import QuantResult
from medsegreport.report.pdf import render_report_pdf
from medsegreport.report.prompt import build_system_prompt, legacy_fields, parse_sections
from medsegreport.report.service import generate_report
from medsegreport.report.templates import (
    compose_template,
    delete_template,
    export_template,
    get_template,
    import_template,
    load_templates,
    resolve_template,
    save_template,
    validate_template,
)
from medsegreport.storage import write_json_atomic
from medsegreport.web.app import app


def _quant() -> QuantResult:
    return QuantResult(
        case_id="case_tpl", image_file="case_tpl.nii.gz", shape=[8, 8, 8],
        spacing_mm=[1.0, 1.0, 1.0], modality=["MRI"],
        labels=[{"label": 1, "name": "A", "voxels": 27, "volume_ml": 0.027,
                 "volume_ratio": 0.05, "bbox_vox": [1, 1, 1, 4, 4, 4],
                 "centroid_mm": [2.0, 2.0, 2.0], "components": 1}],
        total_foreground_voxels=27, total_foreground_volume_ml=0.027,
        key_slices=[], model={"name": "demo", "version": "0.1.0", "backend": "nnunet"},
        disclaimer="AI 生成草稿，仅供科研与教学参考，需由临床医师复核，禁止直接用于诊疗决策。",
    )


class TemplateTests(unittest.TestCase):
    def setUp(self):
        self._ctx = isolated_user_config()
        self._ctx.__enter__()
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._old_user_tpl = os.environ.get("MEDSEGREPORT_USER_TEMPLATES")
        self._old_runs = os.environ.get("MEDSEGREPORT_RUNS_DIR")
        os.environ["MEDSEGREPORT_USER_TEMPLATES"] = str(self.root / "templates")
        os.environ["MEDSEGREPORT_RUNS_DIR"] = str(self.root / "runs")
        self.rdir = self.root / "runs" / "infer-tpl"
        _make_run(self.rdir)

    def tearDown(self):
        for key, old in (("MEDSEGREPORT_USER_TEMPLATES", self._old_user_tpl),
                         ("MEDSEGREPORT_RUNS_DIR", self._old_runs)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self._tmp.cleanup()
        self._ctx.__exit__(None, None, None)

    def test_builtin_catalog_and_composition(self):
        depts = load_templates("departments")
        exams = load_templates("exams")
        self.assertEqual([d["id"] for d in depts],
                         ["cardiac", "colon", "general", "neuro", "pancreas", "prostate", "spleen"])
        self.assertEqual([e["id"] for e in exams],
                         ["cardiac_mri", "colon_ct", "general_segmentation", "hippocampus_mri",
                          "pancreas_ct", "prostate_mri", "spleen_ct"])
        self.assertTrue(all(d["builtin"] for d in depts))
        for kind, items in (("departments", depts), ("exams", exams)):
            for item in items:
                self.assertEqual(validate_template(kind, item)["id"], item["id"])
        for dept_id, exam_id in (("prostate", "prostate_mri"), ("spleen", "spleen_ct"),
                                 ("colon", "colon_ct"), ("cardiac", "cardiac_mri"),
                                 ("pancreas", "pancreas_ct")):
            composed = resolve_template(f"{dept_id}:{exam_id}")
            self.assertIn("diagnosis", [f.key for f in composed.fields])
            self.assertIn("disease_scope", build_system_prompt(composed))
        default = resolve_template(None)
        self.assertEqual([f.key for f in default.fields],
                         ["findings", "lesion_summary", "reference_comparison", "diagnosis",
                          "differential", "basis", "uncertainty"])
        neuro = resolve_template("neuro:hippocampus_mri")
        self.assertIn("laterality", [f.key for f in neuro.fields])
        self.assertIn("reference_comparison", [f.key for f in neuro.fields])
        self.assertEqual(neuro.ref.department_name, "神经影像科")
        self.assertEqual(neuro.ref.version, "2.0/2.1")
        self.assertTrue(neuro.department["disease_scope"])
        self.assertIn("disease_scope", depts[0])
        with self.assertRaises(ValueError):
            resolve_template("bad")
        with self.assertRaises(ValueError):
            compose_template("general", "missing")
        with self.assertRaises(ValueError):
            compose_template("cardiac", "pancreas_ct")
        with self.assertRaises(ValueError):
            compose_template("neuro", "prostate_mri")
        self.assertIsNotNone(compose_template("neuro", "general_segmentation"))

    def test_validation_and_user_crud_import_export(self):
        with self.assertRaises(ValueError):
            validate_template("departments", {"id": "bad id!", "name": "x"})
        with self.assertRaises(ValueError):
            validate_template("exams", {"id": "e1", "name": "E", "fields": []})
        with self.assertRaises(ValueError):
            validate_template("exams", {"id": "e1", "name": "E", "fields": [
                {"key": "a", "title": "A"}, {"key": "a", "title": "重复"}]})
        with self.assertRaises(ValueError):
            save_template("departments", {"id": "general", "name": "覆盖内置"})
        save_template("departments", {"id": "cardio", "name": "心内科", "role": "心脏影像助手", "version": "2.0"})
        self.assertEqual(get_template("departments", "cardio")["role"], "心脏影像助手")
        bundle = export_template("departments", "cardio")
        self.assertEqual(bundle["kind"], "departments")
        self.assertTrue(delete_template("departments", "cardio"))
        self.assertIsNone(get_template("departments", "cardio"))
        self.assertEqual(import_template(bundle)["name"], "心内科")
        with self.assertRaises(ValueError):
            delete_template("departments", "general")

    def test_prompt_and_schema_parsing(self):
        tpl = resolve_template("neuro:hippocampus_mri")
        system = build_system_prompt(tpl)
        self.assertIn("不得编造病史", system)
        self.assertIn("诊断倾向与鉴别诊断", system)
        self.assertIn("disease_scope", system)
        self.assertIn("神经影像科", system)
        self.assertIn("laterality", system)
        raw = ('{"findings":["左海马体积 1.8 mL"],"laterality":"左侧为主",'
               '"diagnosis":"海马体硬化可能","differential":"萎缩与占位","basis":"体积与形态"}')
        sections = parse_sections(raw, tpl.fields)
        self.assertEqual([s.key for s in sections],
                         ["findings", "laterality", "reference_comparison", "diagnosis",
                          "differential", "basis", "uncertainty"])
        self.assertEqual(legacy_fields(sections)["findings"], ["左海马体积 1.8 mL"])
        self.assertEqual(legacy_fields(sections)["impression"], "海马体硬化可能")
        with self.assertRaises(ValueError):
            parse_sections('{"findings":["a"]}', tpl.fields)

    def test_generate_report_with_template_and_pdf(self):
        tpl = resolve_template("neuro:hippocampus_mri")
        raw = ('{"findings":["左海马 1.8 mL","右海马 1.7 mL"],"laterality":"左侧略大",'
               '"diagnosis":"海马体萎缩/硬化倾向","differential":"占位性病变、单纯萎缩",'
               '"basis":"体积与前后分部表现","uncertainty":"单病例，无病史"}')

        def fake_chat(self, prompt, images=None, system_prompt=None):
            self.last_system = system_prompt
            return raw

        cfg = _llm_cfg()
        with patch("medsegreport.report.llm.OpenAICompatClient.chat", autospec=True, side_effect=fake_chat):
            report = generate_report(_quant(), slices_dir=self.rdir, cfg=cfg,
                                     quant_file="quant.json", template=tpl)
        self.assertEqual(report.status, "generated")
        self.assertEqual(report.template.exam_id, "hippocampus_mri")
        self.assertEqual(report.findings, ["左海马 1.8 mL", "右海马 1.7 mL"])
        self.assertEqual(report.impression, "海马体萎缩/硬化倾向")
        self.assertIn("laterality", [s.key for s in report.sections])
        blob = render_report_pdf(_quant(), report, slices_dir=self.rdir)
        self.assertTrue(blob.startswith(b"%PDF-"))
        write_json_atomic(self.rdir / "report.json", report.model_dump())

    def test_web_template_endpoints_and_cli(self):
        client = TestClient(app)
        cat = client.get("/api/templates").json()
        self.assertEqual(cat["default"]["department_id"], "general")
        self.assertEqual(len(cat["exams"]), 7)
        dept = {"id": " thorax ", "name": "胸部影像科", "version": "1.1", "role": "胸部影像助手"}
        saved = client.post("/api/templates", json={"kind": "departments", "template": dept})
        self.assertEqual(saved.status_code, 200)
        self.assertEqual(saved.json()["id"], "thorax")
        self.assertEqual(client.post("/api/templates", json={"kind": "departments", "template": {"id": "general", "name": "x"}}).status_code, 422)
        exported = client.get("/api/templates/departments/thorax/export").json()
        self.assertEqual(exported["template"]["role"], "胸部影像助手")
        updated = client.put("/api/templates/departments/thorax", json={"name": "胸部影像科", "version": "1.2", "role": "复核"})
        self.assertEqual(updated.status_code, 200)
        self.assertEqual(updated.json()["version"], "1.2")
        self.assertEqual(client.post("/api/templates/import", json={"kind": "bad", "template": {}}).status_code, 422)
        self.assertEqual(client.delete("/api/templates/departments/thorax").status_code, 200)
        self.assertEqual(client.delete("/api/templates/departments/general").status_code, 403)
        self.assertEqual(client.post("/api/templates/import", json=exported).status_code, 200)
        self.assertEqual(client.delete("/api/templates/departments/thorax").status_code, 200)

        raw = ('{"findings":["所见A"],"laterality":"左侧","diagnosis":"诊断倾向A",'
               '"differential":"鉴别B","basis":"依据C"}')
        with patch("medsegreport.report.llm.OpenAICompatClient.chat",
                   autospec=True, side_effect=lambda self, p, images=None, system_prompt=None: raw):
            resp = client.post(f"/api/runs/{self.rdir.name}/report",
                               json={"slices": [], "department_id": "neuro", "exam_id": "hippocampus_mri"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["template"]["exam_id"], "hippocampus_mri")
        pdf = client.get(f"/api/runs/{self.rdir.name}/report.pdf")
        self.assertEqual(pdf.status_code, 200)
        self.assertTrue(pdf.content.startswith(b"%PDF-"))
        self.assertEqual(client.post(f"/api/runs/{self.rdir.name}/report",
                                     json={"department_id": "none", "exam_id": "none"}).status_code, 422)

        with patch("medsegreport.report.llm.OpenAICompatClient.chat",
                   autospec=True, side_effect=lambda self, p, images=None, system_prompt=None: raw):
            buf = StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["report", "--quant", str(self.rdir / "quant.json"),
                               "--template", "neuro:hippocampus_mri"])
        self.assertEqual(rc, 0)
        self.assertIn('"hippocampus_mri"', buf.getvalue())
        err = StringIO()
        with redirect_stdout(err):
            self.assertEqual(cli.main(["report", "--quant", str(self.rdir / "quant.json"),
                                       "--template", "invalid"]), 2)


def _make_run(rdir: Path):
    rdir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(rdir / "quant.json", _quant().model_dump())
    write_json_atomic(rdir / "meta.json", {"task": "infer", "status": "done", "run_id": rdir.name})


def _llm_cfg() -> dict:
    from medsegreport.config import load_config
    cfg = load_config()
    cfg["llm"].update(enabled=True, base_url="https://example.com/v1", model="vlm-test",
                      api_key="sk-test", max_slices=3, send_images=False, timeout=10)
    return cfg


if __name__ == "__main__":
    unittest.main()
