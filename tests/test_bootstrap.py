"""Bootstrap 自动准备：状态机、下载校验、幂等跳过与示例病例索引。"""
from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import unittest
import zipfile
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import httpx

from medsegreport.models import bootstrap
from medsegreport.storage import model_dir, samples_root


@contextmanager
def isolated_data_dir():
    old = os.environ.get("MEDSEGREPORT_DATA_DIR")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["MEDSEGREPORT_DATA_DIR"] = str(Path(tmp) / "data")
        try:
            yield Path(tmp) / "data"
        finally:
            if old is None:
                os.environ.pop("MEDSEGREPORT_DATA_DIR", None)
            else:
                os.environ["MEDSEGREPORT_DATA_DIR"] = old


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fake_model_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("plans.json", json.dumps({"configurations": {"3d_fullres": {}}}))
        zf.writestr("dataset.json", json.dumps({"labels": {"background": 0, "lesion": 1}}))
        zf.writestr("fold_0/checkpoint_best.safetensors", b"checkpoint-bytes")
    return buf.getvalue()


def _bootstrap_client(files: dict[str, bytes]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        for remote, blob in files.items():
            if path.endswith("/" + remote):
                return httpx.Response(200, content=blob)
        return httpx.Response(404, content=b"not found")

    return httpx.Client(transport=httpx.MockTransport(handler))


def _fake_import_fn(**kwargs):
    spec_dir = model_dir(kwargs["name"], kwargs["version"])
    spec_dir.mkdir(parents=True, exist_ok=True)
    (spec_dir / "model.yaml").write_text("name: x\n", encoding="utf-8")
    return {"name": kwargs["name"], "version": kwargs["version"]}


def _write_model_marker(name: str = "m", version: str = "0.1.0") -> None:
    spec_dir = model_dir(name, version)
    spec_dir.mkdir(parents=True, exist_ok=True)
    (spec_dir / "model.yaml").write_text(
        f"name: {name}\nversion: {version}\nbackend: nnunet\ndataset: ds\nlabels:\n  background: 0\n",
        encoding="utf-8",
    )


class BootstrapStateTest(unittest.TestCase):
    def test_state_default_and_needed(self):
        with isolated_data_dir():
            state = bootstrap.read_state()
            self.assertEqual(state["status"], "idle")
            self.assertTrue(bootstrap.bootstrap_needed())

    def test_needed_false_when_models_and_samples_ready(self):
        with isolated_data_dir():
            _write_model_marker("test-model", "0.1.0")
            dest = samples_root() / "test-model"
            dest.mkdir(parents=True)
            (dest / "sample_000.nii.gz").write_bytes(b"content")
            plans = [{"model": "test-model", "paths": ["samples/test-case/sample_000.nii.gz"]}]
            with mock.patch.object(bootstrap, "SAMPLE_PLANS", plans):
                self.assertFalse(bootstrap.bootstrap_needed())

    def test_needed_true_when_model_exists_but_sample_missing(self):
        with isolated_data_dir():
            _write_model_marker("test-model", "0.1.0")
            plans = [{"model": "test-model", "paths": ["samples/test-case/sample_000.nii.gz"]}]
            with mock.patch.object(bootstrap, "SAMPLE_PLANS", plans):
                self.assertTrue(bootstrap.bootstrap_needed())

    def test_maybe_start_disabled_by_env(self):
        with isolated_data_dir():
            old = os.environ.get("MEDSEGREPORT_AUTO_DOWNLOAD")
            os.environ["MEDSEGREPORT_AUTO_DOWNLOAD"] = "0"
            try:
                state = bootstrap.maybe_start()
                self.assertEqual(state["status"], "idle")
            finally:
                if old is None:
                    os.environ.pop("MEDSEGREPORT_AUTO_DOWNLOAD", None)
                else:
                    os.environ["MEDSEGREPORT_AUTO_DOWNLOAD"] = old

    def test_maybe_start_skips_when_models_and_samples_ready(self):
        with isolated_data_dir():
            _write_model_marker("test-model", "0.1.0")
            dest = samples_root() / "test-model"
            dest.mkdir(parents=True)
            (dest / "sample_000.nii.gz").write_bytes(b"content")
            plans = [{"model": "test-model", "paths": ["samples/test-case/sample_000.nii.gz"]}]
            with mock.patch.object(bootstrap, "SAMPLE_PLANS", plans):
                state = bootstrap.maybe_start(force=True)
                self.assertNotEqual(state["status"], "running")


class RunBootstrapTest(unittest.TestCase):
    def _plans(self) -> tuple[list[dict], list[dict]]:
        models = [{"zip": "models/test-0.1.0.zip", "name": "test-model", "version": "0.1.0",
                   "dataset": "test-dataset", "dataset_id": "Dataset999_test"}]
        samples = [{"model": "test-model", "paths": ["samples/test-case/sample_000.nii.gz"]}]
        return models, samples

    def test_success_downloads_imports_and_places_sample(self):
        with isolated_data_dir():
            models, samples = self._plans()
            zip_blob = _fake_model_zip()
            sample_blob = b"fake-nifti-content"
            sums = "\n".join([
                f"{_sha(zip_blob)}  ./models/test-0.1.0.zip",
                f"{_sha(sample_blob)}  ./samples/test-case/sample_000.nii.gz",
            ])
            files = {
                "sha256sums.txt": sums.encode(),
                "models/test-0.1.0.zip": zip_blob,
                "samples/test-case/sample_000.nii.gz": sample_blob,
            }
            client = _bootstrap_client(files)
            progress: list[dict] = []
            original_patch = bootstrap._patch

            def spy_patch(**fields):
                progress.append(fields)
                return original_patch(**fields)

            bootstrap._patch = spy_patch
            try:
                bootstrap.run_bootstrap(client, import_fn=_fake_import_fn, models=models, samples=samples)
            finally:
                bootstrap._patch = original_patch
            state = bootstrap.read_state()
            self.assertEqual(state["status"], "done")
            self.assertTrue((model_dir("test-model", "0.1.0") / "model.yaml").is_file())
            self.assertEqual(
                (samples_root() / "test-model" / "sample_000.nii.gz").read_bytes(), sample_blob,
            )
            self.assertTrue(any(p.get("total_bytes", 0) > 0 for p in progress))
            self.assertTrue(any(p.get("models_done") == 1 for p in progress))
            # 临时 zip 已清理
            leftover = list((Path(os.environ["MEDSEGREPORT_DATA_DIR"]) / ".bootstrap").glob("*.zip"))
            self.assertEqual(leftover, [])

    def test_hash_mismatch_fails_without_retry(self):
        with isolated_data_dir():
            models, samples = self._plans()
            zip_blob = _fake_model_zip()
            sums = f"{'0' * 64}  ./models/test-0.1.0.zip\n"
            files = {
                "sha256sums.txt": sums.encode(),
                "models/test-0.1.0.zip": zip_blob,
                "samples/test-case/sample_000.nii.gz": b"content",
            }
            client = _bootstrap_client(files)
            with self.assertRaises(ValueError):
                bootstrap.run_bootstrap(client, import_fn=_fake_import_fn, models=models, samples=samples)

    def test_transport_error_retries_then_fails(self):
        with isolated_data_dir():
            models, samples = self._plans()

            def handler(request: httpx.Request) -> httpx.Response:
                if request.url.path.endswith("sha256sums.txt"):
                    return httpx.Response(200, content=b"")
                raise httpx.ConnectError("boom", request=request)

            client = httpx.Client(transport=httpx.MockTransport(handler))
            with self.assertRaises(RuntimeError):
                bootstrap.run_bootstrap(client, import_fn=_fake_import_fn, models=models, samples=samples)

    def test_existing_model_and_sample_skipped(self):
        with isolated_data_dir():
            models, samples = self._plans()
            _write_model_marker("test-model", "0.1.0")
            dest = samples_root() / "test-model" / "sample_000.nii.gz"
            dest.parent.mkdir(parents=True)
            dest.write_bytes(b"already-here")
            items = bootstrap._work_items(_bootstrap_client({}), models, samples)
            self.assertEqual(items, [])

    def test_zip_plan_downloaded_when_missing(self):
        with isolated_data_dir():
            samples = [{"model": "hippo", "zip": "samples/hippo-raw.zip", "member": "case_000.nii.gz"}]
            items = bootstrap._work_items(_bootstrap_client({}), [], samples)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["kind"], "sample-zip")

    def test_zip_plan_skipped_when_case_already_placed(self):
        with isolated_data_dir():
            samples = [{"model": "hippo", "zip": "samples/hippo-raw.zip", "member": "case_000.nii.gz"}]
            dest = samples_root() / "hippo"
            dest.mkdir(parents=True)
            (dest / "case_000.nii.gz").write_bytes(b"already-here")
            items = bootstrap._work_items(_bootstrap_client({}), [], samples)
            self.assertEqual(items, [])


class SampleIndexTest(unittest.TestCase):
    def test_index_maps_model_to_sorted_files(self):
        with isolated_data_dir():
            d = samples_root() / "multi"
            d.mkdir(parents=True)
            (d / "case_001.nii.gz").write_bytes(b"a")
            (d / "case_000.nii.gz").write_bytes(b"b")
            (d / "notes.txt").write_text("ignored", encoding="utf-8")
            single = samples_root() / "single"
            single.mkdir(parents=True)
            (single / "case.nii.gz").write_bytes(b"c")
            index = bootstrap.sample_index()
            self.assertEqual(index["multi"], ["case_000.nii.gz", "case_001.nii.gz"])
            self.assertEqual(index["single"], ["case.nii.gz"])
            paths = bootstrap.sample_paths("multi")
            self.assertEqual([p.name for p in paths], ["case_000.nii.gz", "case_001.nii.gz"])
            with self.assertRaises(ValueError):
                bootstrap.sample_paths("missing")


if __name__ == "__main__":
    unittest.main()
