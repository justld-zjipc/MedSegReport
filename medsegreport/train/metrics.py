"""Segmentation metrics: Dice, IoU and Hausdorff95 (per class and combined)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

DEFAULT_METRICS = ("dice", "iou", "hausdorff95")


def _surface(mask: np.ndarray) -> np.ndarray:
    structure = ndimage.generate_binary_structure(3, 1)
    eroded = ndimage.binary_erosion(mask, structure=structure)
    return mask & ~eroded


def _hausdorff95(a: np.ndarray, b: np.ndarray, spacing_mm: list[float]) -> float:
    dist_a = ndimage.distance_transform_edt(~a, sampling=spacing_mm)
    dist_b = ndimage.distance_transform_edt(~b, sampling=spacing_mm)
    surf_a, surf_b = _surface(a), _surface(b)
    if not surf_a.any() or not surf_b.any():
        return float("nan")
    distances = np.concatenate([dist_a[surf_b], dist_b[surf_a]])
    return float(np.percentile(distances, 95))


def compute_metrics(
    truth: np.ndarray,
    pred: np.ndarray,
    labels: dict[str, int],
    spacing_mm: list[float] | None = None,
    metrics: tuple[str, ...] | list[str] = DEFAULT_METRICS,
) -> dict[str, float | None]:
    if truth.shape != pred.shape:
        raise ValueError("标签与预测形状不一致")
    allowed = set(labels.values())
    if not set(np.unique(truth).tolist()).issubset(allowed) or not set(np.unique(pred).tolist()).issubset(allowed):
        raise ValueError("预测或标签包含未知类别")
    unknown = set(metrics) - set(DEFAULT_METRICS)
    if unknown:
        raise ValueError(f"不支持的指标: {unknown}")
    spacing = spacing_mm or [1.0, 1.0, 1.0]
    row: dict[str, float | None] = {}
    targets = [(name, value) for name, value in labels.items() if value != 0]
    targets.append(("combined", -1))
    for name, value in targets:
        a = truth > 0 if value == -1 else truth == value
        b = pred > 0 if value == -1 else pred == value
        inter = int((a & b).sum())
        denom = int(a.sum() + b.sum())
        if "dice" in metrics:
            row[f"{name}_dice"] = None if denom == 0 else round(2 * inter / denom, 6)
        if "iou" in metrics:
            row[f"{name}_iou"] = None if denom == inter else round(inter / (denom - inter), 6)
        if "hausdorff95" in metrics:
            if not a.any() or not b.any():
                row[f"{name}_hausdorff95"] = None
            else:
                row[f"{name}_hausdorff95"] = round(_hausdorff95(a, b, spacing), 4)
    return row


def summarize_metrics(cases: dict[str, dict[str, float | None]]) -> dict[str, float | None]:
    if not cases:
        return {}
    keys = list(next(iter(cases.values())).keys())
    means = {}
    for key in keys:
        values = [row[key] for row in cases.values() if row.get(key) is not None]
        means[key] = round(float(np.mean(values)), 6) if values else None
    return means
