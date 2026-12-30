import json
import os
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
from _env import isolated_user_config

import medsegreport.infer.pipeline as pipeline
from medsegreport.contracts import ModelSpec


class FakeBackend:
    name = "fake"

    def predict(self, image_paths, weights_dir, out_mask, spec):
        img = nib.load(str(image_paths[0]))
        data = np.asarray(img.dataobj, dtype=np.float32)
        mask = np.zeros(data.shape, dtype=np.int16)
        mask[1:3, 1:3, 1:3] = 1
        nib.save(nib.Nifti1Image(mask, img.affine, img.header), str(out_mask))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self._ctx = isolated_user_config()
        self._ctx.__enter__()

    def tearDown(self):
        self._ctx.__exit__(None, None, None)

    def test_infer_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "sample.nii.gz"
            nib.save(nib.Nifti1Image(np.ones((6, 6, 6), dtype=np.float32), np.eye(4)), str(img_path))
            spec = ModelSpec(name="demo", version="0.1.0", dataset="demo", labels={"background": 0, "A": 1})
            old_runs = os.environ.get("MEDSEGREPORT_RUNS_DIR")
            os.environ["MEDSEGREPORT_RUNS_DIR"] = str(root / "runs")
            orig_backend, orig_model = pipeline.get_backend, pipeline.load_model
            pipeline.get_backend = lambda name: FakeBackend()
            pipeline.load_model = lambda name, version: (spec, root / "weights")
            try:
                meta = pipeline.infer_file(img_path, "demo", "0.1.0", run_id="test-run")
                rdir = root / "runs" / "test-run"
                self.assertEqual(meta["status"], "done")
                for name in ("meta.json", "input.nii.gz", "mask.nii.gz", "quant.json", "report.json"):
                    self.assertTrue((rdir / name).exists(), name)
                quant = json.loads((rdir / "quant.json").read_text())
                self.assertEqual(quant["labels"][0]["voxels"], 8)
                self.assertEqual(len(quant["key_slices"]), 3)
            finally:
                pipeline.get_backend, pipeline.load_model = orig_backend, orig_model
                if old_runs is None:
                    os.environ.pop("MEDSEGREPORT_RUNS_DIR", None)
                else:
                    os.environ["MEDSEGREPORT_RUNS_DIR"] = old_runs

    def test_multichannel_and_4d_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            affine = np.eye(4)
            ch0 = root / "case_0000.nii.gz"
            ch1 = root / "case_0001.nii.gz"
            nib.save(nib.Nifti1Image(np.ones((6, 6, 6), dtype=np.float32), affine), str(ch0))
            nib.save(nib.Nifti1Image(np.full((6, 6, 6), 2.0, dtype=np.float32), affine), str(ch1))
            volume4d = root / "case_4d.nii.gz"
            nib.save(nib.Nifti1Image(np.stack([np.ones((6, 6, 6), np.float32),
                                               np.full((6, 6, 6), 2.0, np.float32)], axis=-1), affine), str(volume4d))
            spec = ModelSpec(name="demo", version="0.1.0", dataset="demo", labels={"background": 0, "A": 1})
            old_runs = os.environ.get("MEDSEGREPORT_RUNS_DIR")
            os.environ["MEDSEGREPORT_RUNS_DIR"] = str(root / "runs")
            orig_backend, orig_model = pipeline.get_backend, pipeline.load_model
            pipeline.get_backend = lambda name: FakeBackend()
            pipeline.load_model = lambda name, version: (spec, root / "weights")
            try:
                meta = pipeline.infer_file([ch0, ch1], "demo", "0.1.0", run_id="multi", with_report=False)
                rdir = root / "runs" / "multi"
                self.assertEqual(meta["status"], "done")
                self.assertTrue((rdir / "input_0000.nii.gz").exists())
                self.assertTrue((rdir / "input_0001.nii.gz").exists())
                self.assertEqual(json.loads((rdir / "quant.json").read_text())["labels"][0]["voxels"], 8)

                meta = pipeline.infer_file(volume4d, "demo", "0.1.0", run_id="fourd", with_report=False)
                self.assertEqual(meta["status"], "done")
                self.assertTrue((root / "runs" / "fourd" / "input_0001.nii.gz").exists())

                bad = root / "bad.nii.gz"
                nib.save(nib.Nifti1Image(np.ones((5, 5, 5), dtype=np.float32), affine), str(bad))
                with self.assertRaises(ValueError):
                    pipeline.infer_file([ch0, bad], "demo", "0.1.0", run_id="bad", with_report=False)
            finally:
                pipeline.get_backend, pipeline.load_model = orig_backend, orig_model
                if old_runs is None:
                    os.environ.pop("MEDSEGREPORT_RUNS_DIR", None)
                else:
                    os.environ["MEDSEGREPORT_RUNS_DIR"] = old_runs

    def test_web_infer_multiple_uploads(self):
        from fastapi.testclient import TestClient

        from medsegreport.web.app import app

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            affine = np.eye(4)
            payloads = []
            for idx in range(2):
                src = root / f"case_{idx:04d}.nii.gz"
                nib.save(nib.Nifti1Image(np.full((6, 6, 6), idx + 1.0, dtype=np.float32), affine), str(src))
                payloads.append(("file", (f"case_{idx:04d}.nii.gz", src.read_bytes(), "application/gzip")))
            spec = ModelSpec(name="demo", version="0.1.0", dataset="demo", labels={"background": 0, "A": 1})
            old_runs = os.environ.get("MEDSEGREPORT_RUNS_DIR")
            os.environ["MEDSEGREPORT_RUNS_DIR"] = str(root / "runs")
            orig_backend, orig_model = pipeline.get_backend, pipeline.load_model
            orig_submit = __import__("medsegreport.web.app", fromlist=["submit_gpu"]).submit_gpu
            pipeline.get_backend = lambda name: FakeBackend()
            pipeline.load_model = lambda name, version: (spec, root / "weights")
            __import__("medsegreport.web.app", fromlist=["submit_gpu"]).submit_gpu = (
                lambda task, fn, **kwargs: fn()
            )
            try:
                resp = TestClient(app).post(
                    "/api/infer", files=payloads,
                    data={"model": "demo", "version": "0.1.0"},
                )
                self.assertEqual(resp.status_code, 200, resp.text)
                self.assertEqual(resp.json()["status"], "done")
                run = root / "runs" / resp.json()["run_id"]
                self.assertTrue((run / "input_0001.nii.gz").exists())
                self.assertEqual(list(run.glob("upload_*")), [])
            finally:
                pipeline.get_backend, pipeline.load_model = orig_backend, orig_model
                __import__("medsegreport.web.app", fromlist=["submit_gpu"]).submit_gpu = orig_submit
                if old_runs is None:
                    os.environ.pop("MEDSEGREPORT_RUNS_DIR", None)
                else:
                    os.environ["MEDSEGREPORT_RUNS_DIR"] = old_runs

    def test_modality_from_dataset_spec(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            ddir = data_dir / "datasets" / "demo-ct"
            ddir.mkdir(parents=True)
            (ddir / "dataset.yaml").write_text(
                "name: demo-ct\nmodality: [CT]\nchannels:\n  '0': CT\nlabels:\n  background: 0\n  A: 1\n")
            img_path = root / "case.nii.gz"
            nib.save(nib.Nifti1Image(np.ones((6, 6, 6), dtype=np.float32), np.eye(4)), str(img_path))
            spec = ModelSpec(name="demo-ct-model", version="0.1.0", dataset="demo-ct",
                             labels={"background": 0, "A": 1})
            old_data = os.environ.get("MEDSEGREPORT_DATA_DIR")
            old_runs = os.environ.get("MEDSEGREPORT_RUNS_DIR")
            os.environ["MEDSEGREPORT_DATA_DIR"] = str(data_dir)
            os.environ["MEDSEGREPORT_RUNS_DIR"] = str(root / "runs")
            orig_backend, orig_model = pipeline.get_backend, pipeline.load_model
            pipeline.get_backend = lambda name: FakeBackend()
            pipeline.load_model = lambda name, version: (spec, root / "weights")
            try:
                pipeline.infer_file(img_path, "demo-ct-model", "0.1.0", run_id="modality", with_report=False)
                quant = json.loads((root / "runs" / "modality" / "quant.json").read_text())
                self.assertEqual(quant["modality"], ["CT"])
            finally:
                pipeline.get_backend, pipeline.load_model = orig_backend, orig_model
                for key, old in (("MEDSEGREPORT_DATA_DIR", old_data), ("MEDSEGREPORT_RUNS_DIR", old_runs)):
                    if old is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = old


if __name__ == "__main__":
    unittest.main()
