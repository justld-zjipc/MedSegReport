import os
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml

from medsegreport.contracts import SplitSpec
from medsegreport.data.dataset import case_stem, load_image_channels, load_label, validate_case
from medsegreport.data.prepare import prepare_from_nnunet_raw
from medsegreport.infer.quantify import quantify
from medsegreport.infer.slices import make_key_slices
from medsegreport.train.metrics import compute_metrics, summarize_metrics


def _write_nii(path: Path, data: np.ndarray, zooms=(1.0, 1.0, 1.0)):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data.astype(np.float32), np.diag([*zooms, 1.0])), str(path))


class CoreTests(unittest.TestCase):
    def test_case_stem(self):
        self.assertEqual(case_stem("hippocampus_001_0000.nii.gz", 4), "hippocampus_001")
        self.assertEqual(case_stem("hippocampus_001_000.nii.gz", 3), "hippocampus_001")
        self.assertEqual(case_stem("hippocampus_001.nii.gz", 3), "hippocampus")

    def test_quantify_and_slices(self):
        mask = np.zeros((8, 8, 8), dtype=np.int16)
        mask[1:4, 1:4, 1:4] = 1
        mask[5:7, 5:7, 5:7] = 2
        stats = quantify(mask, [1.0, 1.0, 1.0], {"background": 0, "A": 1, "B": 2})
        self.assertEqual(stats[0].voxels, 27)
        self.assertEqual(stats[0].volume_ml, 0.027)
        self.assertEqual(stats[0].components, 1)
        self.assertEqual(stats[1].bbox_vox, [5, 5, 5, 7, 7, 7])
        with tempfile.TemporaryDirectory() as tmp:
            slices = make_key_slices(np.expand_dims(mask.astype(np.float32), 0), mask,
                                     {"background": 0, "A": 1, "B": 2}, Path(tmp), max_slices=3)
            self.assertEqual(len(slices), 3)
            for s in slices:
                self.assertTrue((Path(tmp) / s.file).exists())

    def test_metrics(self):
        truth = np.zeros((6, 6, 6), dtype=np.int16)
        pred = np.zeros((6, 6, 6), dtype=np.int16)
        truth[1:4, 1:4, 1:4] = 1
        pred[1:4, 1:4, 1:5] = 1
        row = compute_metrics(truth, pred, {"background": 0, "A": 1}, [1.0, 1.0, 1.0])
        self.assertAlmostEqual(row["A_dice"], 2 * 27 / (27 + 36), places=5)
        self.assertAlmostEqual(row["A_iou"], 27 / 36, places=5)
        self.assertAlmostEqual(row["A_hausdorff95"], 1.0, places=4)
        empty = compute_metrics(truth, np.zeros_like(truth), {"background": 0, "A": 1})
        self.assertIsNone(empty["A_hausdorff95"])
        summary = summarize_metrics({"c1": row, "c2": row})
        self.assertAlmostEqual(summary["A_dice"], row["A_dice"], places=5)

    def test_prepare_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src" / "Dataset001_Demo"
            src.mkdir(parents=True)
            (src / "dataset.json").write_text(
                '{"channel_names":{"0":"MRI"},"labels":{"background":0,"A":1},"numTraining":2,"file_ending":".nii.gz"}'
            )
            for case in ("case_001", "case_002"):
                vol = np.zeros((6, 6, 6), dtype=np.float32)
                vol[1:3, 1:3, 1:3] = 1.0
                _write_nii(src / "imagesTr" / f"{case}_0000.nii.gz", vol)
                _write_nii(src / "labelsTr" / f"{case}.nii.gz", (vol > 0).astype(np.int16))
            old = os.environ.get("MEDSEGREPORT_DATA_DIR")
            os.environ["MEDSEGREPORT_DATA_DIR"] = str(root / "data")
            try:
                spec, splits = prepare_from_nnunet_raw(src, "demo", seed=7)
                self.assertEqual(len(splits.train) + len(splits.val), 2)
                images, _, spacing = load_image_channels(
                    [root / "data" / "datasets" / "demo" / "images" / f"{splits.val[0]}_000.nii.gz"]
                )
                label, _ = load_label(root / "data" / "datasets" / "demo" / "labels" / f"{splits.val[0]}.nii.gz")
                validate_case(images, np.eye(4), label, np.eye(4), spec.labels)
                self.assertEqual(spacing, [1.0, 1.0, 1.0])
                self.assertEqual(yaml.safe_load((root / "data" / "datasets" / "demo" / "dataset.yaml").read_text())["name"], "demo")
                self.assertIsInstance(SplitSpec.model_validate(splits.model_dump()), SplitSpec)
            finally:
                if old is None:
                    os.environ.pop("MEDSEGREPORT_DATA_DIR", None)
                else:
                    os.environ["MEDSEGREPORT_DATA_DIR"] = old

    def test_prepare_msd_legacy_format(self):
        """MSD 旧版 dataset.json（modality 字段 + 整数→名称的反向 labels）也能导入。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src" / "Task05_Prostate"
            src.mkdir(parents=True)
            (src / "dataset.json").write_text(
                '{"modality":{"0":"T2","1":"ADC"},"labels":{"0":"background","1":"PZ"},"numTraining":2}'
            )
            for case in ("case_001", "case_002"):
                vol = np.zeros((6, 6, 6), dtype=np.float32)
                _write_nii(src / "imagesTr" / f"{case}_0000.nii.gz", vol)
                _write_nii(src / "imagesTr" / f"{case}_0001.nii.gz", vol * 2)
                lbl = np.zeros((6, 6, 6), dtype=np.int16)
                lbl[1:3, 1:3, 1:3] = 1
                _write_nii(src / "labelsTr" / f"{case}.nii.gz", lbl)
            old = os.environ.get("MEDSEGREPORT_DATA_DIR")
            os.environ["MEDSEGREPORT_DATA_DIR"] = str(root / "data")
            try:
                spec, splits = prepare_from_nnunet_raw(src, "msd-demo", seed=7)
                self.assertEqual(spec.labels, {"background": 0, "PZ": 1})
                self.assertEqual(spec.channels, {"0": "T2", "1": "ADC"})
                self.assertEqual(len(splits.train) + len(splits.val), 2)
                images, _, _ = load_image_channels(
                    [root / "data" / "datasets" / "msd-demo" / "images" / f"{splits.val[0]}_000.nii.gz",
                     root / "data" / "datasets" / "msd-demo" / "images" / f"{splits.val[0]}_001.nii.gz"]
                )
                self.assertEqual(images.shape[0], 2)
            finally:
                if old is None:
                    os.environ.pop("MEDSEGREPORT_DATA_DIR", None)
                else:
                    os.environ["MEDSEGREPORT_DATA_DIR"] = old

    def test_prepare_msd_v1_layout(self):
        """MSD v1：无 _0000 后缀；4D 多模态单文件自动拆通道，3D 单文件自动补 _0000。"""
        import json as _json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src" / "Task99_Demo"
            src.mkdir(parents=True)
            (src / "dataset.json").write_text(_json.dumps({
                "modality": {"0": "T2", "1": "ADC"},
                "labels": {"0": "background", "1": "PZ"},
                "numTraining": 2,
            }))
            for case in ("case_001", "case_002"):
                img4d = np.zeros((6, 6, 6, 2), dtype=np.float32)
                img4d[1:3, 1:3, 1:3, 0] = 1.0
                img4d[2:4, 2:4, 2:4, 1] = 2.0
                _write_nii(src / "imagesTr" / f"{case}.nii.gz", img4d)
                lbl = np.zeros((6, 6, 6), dtype=np.int16)
                lbl[1:3, 1:3, 1:3] = 1
                _write_nii(src / "labelsTr" / f"{case}.nii.gz", lbl)
            # 4D 无后缀的独立测试病例（MSD v1 imagesTs 同样是多模态 4D）
            _write_nii(src / "imagesTs" / "case_101.nii.gz", img4d)
            old = os.environ.get("MEDSEGREPORT_DATA_DIR")
            os.environ["MEDSEGREPORT_DATA_DIR"] = str(root / "data")
            try:
                spec, splits = prepare_from_nnunet_raw(src, "msd-v1", seed=7)
                self.assertEqual(spec.channels, {"0": "T2", "1": "ADC"})
                self.assertEqual(len(splits.train) + len(splits.val), 2)
                images, _, _ = load_image_channels(
                    [root / "data" / "datasets" / "msd-v1" / "images" / f"{splits.val[0]}_000.nii.gz",
                     root / "data" / "datasets" / "msd-v1" / "images" / f"{splits.val[0]}_001.nii.gz"]
                )
                self.assertEqual(images.shape[0], 2)
                self.assertEqual(images[0].sum(), 8.0)
                self.assertEqual(images[1].sum(), 16.0)
                self.assertTrue(
                    (root / "data" / "datasets" / "msd-v1" / "images" / "case_101_000.nii.gz").exists()
                )
                # 3D 单通道无后缀（如 Spleen/Colon）也自动补 _0000
                vol3d = np.zeros((6, 6, 6), dtype=np.float32)
                src3d = root / "src" / "Task98_Single"
                (src3d / "imagesTr").mkdir(parents=True)
                (src3d / "labelsTr").mkdir(parents=True)
                (src3d / "dataset.json").write_text(_json.dumps({
                    "modality": {"0": "CT"},
                    "labels": {"0": "background", "1": "organ"},
                }))
                _write_nii(src3d / "imagesTr" / "case_001.nii.gz", vol3d)
                lbl3d = np.zeros((6, 6, 6), dtype=np.int16)
                lbl3d[2:4, 2:4, 2:4] = 1
                _write_nii(src3d / "labelsTr" / "case_001.nii.gz", lbl3d)
                spec3, splits3 = prepare_from_nnunet_raw(src3d, "msd-3d", seed=7)
                self.assertEqual(spec3.channels, {"0": "CT"})
                self.assertEqual(len(splits3.train) + len(splits3.val), 1)
            finally:
                if old is None:
                    os.environ.pop("MEDSEGREPORT_DATA_DIR", None)
                else:
                    os.environ["MEDSEGREPORT_DATA_DIR"] = old


if __name__ == "__main__":
    unittest.main()
