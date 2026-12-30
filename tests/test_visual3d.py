"""Tests for the 3D visualization adapter and its web endpoint."""
from __future__ import annotations

import base64
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
from _env import isolated_user_config
from fastapi.testclient import TestClient

from medsegreport.infer.visual3d import (
    build_visual3d,
    surface_mesh,
    visual3d_asset,
)
from medsegreport.storage import write_json_atomic
from medsegreport.web.app import app


def _make_run(rdir: Path, shape=(8, 10, 12), zooms=(1.0, 1.0, 2.0), status="done"):
    rdir.mkdir(parents=True, exist_ok=True)
    img = np.zeros(shape, dtype=np.float32)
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
    write_json_atomic(rdir / "meta.json", {"task": "infer", "status": status, "run_id": rdir.name})
    return quant


def _decode_mesh(mesh):
    positions = np.frombuffer(base64.b64decode(mesh.positions), dtype="<f4").reshape(-1, 3)
    faces = np.frombuffer(base64.b64decode(mesh.indices), dtype="<u4").reshape(-1, 3)
    normals = np.frombuffer(base64.b64decode(mesh.normals), dtype="<f4").reshape(-1, 3)
    return positions, faces, normals


class Visual3dTests(unittest.TestCase):
    def setUp(self):
        self._ctx = isolated_user_config()
        self._ctx.__enter__()
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._old_runs = os.environ.get("MEDSEGREPORT_RUNS_DIR")
        os.environ["MEDSEGREPORT_RUNS_DIR"] = str(self.root / "runs")
        self.rdir = self.root / "runs" / "infer-demo"
        self.quant = _make_run(self.rdir)

    def tearDown(self):
        if self._old_runs is None:
            os.environ.pop("MEDSEGREPORT_RUNS_DIR", None)
        else:
            os.environ["MEDSEGREPORT_RUNS_DIR"] = self._old_runs
        self._tmp.cleanup()
        self._ctx.__exit__(None, None, None)

    def test_surface_mesh_geometry(self):
        binary = np.zeros((8, 8, 8), dtype=np.int16)
        binary[1:7, 2:6, 3:5] = 1
        mesh = surface_mesh(binary, [1.0, 1.0, 1.0])
        self.assertIsNotNone(mesh)
        verts, faces, normals = mesh
        self.assertGreater(faces.shape[0], 0)
        self.assertEqual(verts.shape, (normals.shape[0], 3))
        self.assertEqual(faces.max(), verts.shape[0] - 1)
        # 表面顶点必须落在掩膜物理包围盒内（spacing=1）
        self.assertTrue(np.all(verts >= np.array([0.5, 1.5, 2.5]) - 1e-3))
        self.assertTrue(np.all(verts <= np.array([6.5, 5.5, 4.5]) + 1e-3))
        lengths = np.linalg.norm(normals, axis=1)
        self.assertTrue(np.allclose(lengths, 1.0, atol=1e-3))
        self.assertIsNone(surface_mesh(np.zeros((8, 8, 8), dtype=np.int16), [1.0, 1.0, 1.0]))

    def test_build_asset_labels_colors_and_encoding(self):
        asset = build_visual3d(self.rdir, self.quant)
        self.assertEqual(asset.factor, 1)
        self.assertFalse(asset.truncated)
        self.assertEqual([m.name for m in asset.labels], ["A", "B"])
        self.assertEqual([m.label for m in asset.labels], [1, 2])
        self.assertEqual([m.color for m in asset.labels],
                         [[255, 82, 82], [82, 214, 128]])
        for mesh in asset.labels:
            self.assertGreater(mesh.triangles, 0)
            positions, faces, normals = _decode_mesh(mesh)
            self.assertEqual(len(mesh.positions) % 4, 0)
            self.assertEqual(positions.shape[0], mesh.vertices)
            self.assertEqual(faces.shape[0], mesh.triangles)
            self.assertEqual(faces.max(), mesh.vertices - 1)
            self.assertTrue(np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-3))
            self.assertEqual(mesh.triangles * 3, faces.size)

    def test_cached_asset_is_reused(self):
        first = visual3d_asset(self.rdir, self.quant)
        cache = self.rdir / "visual3d" / "visual3d.json"
        self.assertTrue(cache.is_file())
        with patch("medsegreport.infer.visual3d.build_visual3d", side_effect=AssertionError("should not rebuild")):
            second = visual3d_asset(self.rdir, self.quant)
        self.assertEqual(first.labels[0].triangles, second.labels[0].triangles)

    def test_large_volume_downsamples_to_grid_cap(self):
        with patch("medsegreport.infer.visual3d.MAX_GRID_DIM", 4):
            asset = build_visual3d(self.rdir, self.quant)
        self.assertEqual(asset.factor, 4)
        self.assertFalse(asset.truncated)
        self.assertTrue(all(m.triangles > 0 for m in asset.labels))

    def test_triangle_cap_truncates_at_max_factor(self):
        with patch("medsegreport.infer.visual3d.MAX_GRID_DIM", 8), \
             patch("medsegreport.infer.visual3d.FACTORS", (1, 2, 4)), \
             patch("medsegreport.infer.visual3d.MAX_TOTAL_TRIANGLES", 5):
            asset = build_visual3d(self.rdir, self.quant)
        # 初始因子 2 超三角形上限 → 升到最大步长 4，仍超规模则按比例截断
        self.assertEqual(asset.factor, 4)
        self.assertTrue(asset.truncated)
        self.assertLessEqual(sum(m.triangles for m in asset.labels), 5)

    def test_empty_mask_yields_no_labels(self):
        mask = np.zeros((8, 10, 12), dtype=np.int16)
        nib.save(nib.Nifti1Image(mask, np.diag([1.0, 1.0, 2.0, 1.0])), str(self.rdir / "mask.nii.gz"))
        asset = build_visual3d(self.rdir, self.quant)
        self.assertEqual(asset.labels, [])


class Visual3dEndpointTests(unittest.TestCase):
    def setUp(self):
        self._ctx = isolated_user_config()
        self._ctx.__enter__()
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._old_runs = os.environ.get("MEDSEGREPORT_RUNS_DIR")
        os.environ["MEDSEGREPORT_RUNS_DIR"] = str(self.root / "runs")
        self.rdir = self.root / "runs" / "infer-demo"
        self.quant = _make_run(self.rdir)
        self.client = TestClient(app)

    def tearDown(self):
        if self._old_runs is None:
            os.environ.pop("MEDSEGREPORT_RUNS_DIR", None)
        else:
            os.environ["MEDSEGREPORT_RUNS_DIR"] = self._old_runs
        self._tmp.cleanup()
        self._ctx.__exit__(None, None, None)

    def test_visual3d_endpoint(self):
        resp = self.client.get("/api/runs/infer-demo/visual3d")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["case_id"], "demo")
        self.assertEqual(data["factor"], 1)
        self.assertEqual([m["name"] for m in data["labels"]], ["A", "B"])
        for mesh in data["labels"]:
            positions = base64.b64decode(mesh["positions"])
            self.assertEqual(len(positions), mesh["vertices"] * 12)
            faces = base64.b64decode(mesh["indices"])
            self.assertEqual(len(faces), mesh["triangles"] * 12)
        # 第二次请求命中缓存文件，不再重新生成
        self.assertTrue((self.rdir / "visual3d" / "visual3d.json").is_file())

    def test_visual3d_endpoint_guards(self):
        self.assertEqual(self.client.get("/api/runs/missing/visual3d").status_code, 404)
        _make_run(self.root / "runs" / "infer-running", status="running")
        self.assertEqual(self.client.get("/api/runs/infer-running/visual3d").status_code, 409)
        rdir = self.root / "runs" / "infer-nomask"
        rdir.mkdir()
        write_json_atomic(rdir / "quant.json", self.quant)
        write_json_atomic(rdir / "meta.json", {"task": "infer", "status": "done"})
        self.assertEqual(self.client.get("/api/runs/infer-nomask/visual3d").status_code, 404)


if __name__ == "__main__":
    unittest.main()
