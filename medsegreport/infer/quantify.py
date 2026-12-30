"""Per-label volume and geometry statistics from a 3D segmentation mask."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from ..contracts import LabelStat


def quantify(mask: np.ndarray, spacing_mm: list[float], labels: dict[str, int]) -> list[LabelStat]:
    if mask.ndim != 3:
        raise ValueError("掩膜必须是 3D")
    voxel_volume_ml = float(np.prod(spacing_mm)) / 1000.0
    structure = ndimage.generate_binary_structure(3, 1)
    stats: list[LabelStat] = []
    for name, value in labels.items():
        if value == 0:
            continue
        region = mask == value
        voxels = int(region.sum())
        if voxels == 0:
            stats.append(
                LabelStat(
                    label=value, name=name, voxels=0, volume_ml=0.0, volume_ratio=0.0,
                    bbox_vox=[], centroid_mm=[], components=0,
                )
            )
            continue
        coords = np.argwhere(region)
        bbox = [int(coords[:, i].min()) for i in range(3)] + [int(coords[:, i].max()) + 1 for i in range(3)]
        centroid = [round(float(coords[:, i].mean()) * spacing_mm[i], 3) for i in range(3)]
        components = int(ndimage.label(region, structure=structure)[1])
        stats.append(
            LabelStat(
                label=value,
                name=name,
                voxels=voxels,
                volume_ml=round(voxels * voxel_volume_ml, 4),
                volume_ratio=round(voxels / mask.size, 6),
                bbox_vox=bbox,
                centroid_mm=centroid,
                components=components,
            )
        )
    return stats
