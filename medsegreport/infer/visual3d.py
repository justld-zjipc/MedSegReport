"""Segmentation-mask 3D visualization adapter (marching-cubes isosurface assets).

纯数据适配层：只读取 run 目录的 ``mask.nii.gz`` 与 ``quant.json``，
为每个前景标签提取等值面网格，缓存为 ``runs/<run>/visual3d/visual3d.json``。
不依赖 FastAPI / CLI / 前端，也不接触推理、定量与报告链路；标签配色复用
``slices.COLORS``，与 2D 切片墙保持视觉一致。
"""
from __future__ import annotations

import base64
from pathlib import Path

import nibabel as nib
import numpy as np

from ..contracts import Visual3dAsset, Visual3dLabelMesh
from ..logging_conf import get_logger
from ..storage import write_json_atomic
from .slices import COLORS

log = get_logger("infer.visual3d")

VISUAL3D_DIR = "visual3d"
VISUAL3D_FILE = "visual3d.json"
ASSET_VERSION = 1
MAX_GRID_DIM = 256  # 单轴降采样上限（体素数）
MAX_TOTAL_TRIANGLES = 300_000  # 单次资产的三角形总规模上限
FACTORS = (1, 2, 4, 8, 16)  # 候选降采样步长


def _b64_f32(array: np.ndarray) -> str:
    data = np.ascontiguousarray(array, dtype="<f4").tobytes()
    return base64.b64encode(data).decode("ascii")


def _b64_u32(array: np.ndarray) -> str:
    data = np.ascontiguousarray(array, dtype="<u4").tobytes()
    return base64.b64encode(data).decode("ascii")


def _vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals from triangle geometry (binary masks have no usable image gradient)."""
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    norm = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(norm, 1e-12)
    acc = np.zeros_like(verts)
    for i in range(3):
        np.add.at(acc, faces[:, i], fn)
    norm = np.linalg.norm(acc, axis=1, keepdims=True)
    return (acc / np.maximum(norm, 1e-12)).astype(np.float32)


def surface_mesh(binary: np.ndarray, spacing: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Marching-cubes isosurface of one binary label; verts in mm, plus faces and normals."""
    if binary.sum() == 0:
        return None
    from skimage.measure import marching_cubes  # 延迟导入，避免拖慢无关模块加载

    verts, faces, _, _ = marching_cubes(
        binary.astype(np.float32), level=0.5,
        spacing=tuple(float(s) for s in spacing), gradient_direction="ascent",
    )
    if faces.size == 0:
        return None
    return verts.astype(np.float32), faces.astype(np.uint32), _vertex_normals(verts, faces)


def _subsample(mask: np.ndarray, factor: int) -> np.ndarray:
    """Block-max downsample (keeps thin structures better than strided slicing)."""
    if factor <= 1:
        return mask
    pad = [(0, (-s) % factor) for s in mask.shape]
    padded = np.pad(mask, pad, mode="edge")
    shape = (padded.shape[0] // factor, factor, padded.shape[1] // factor, factor, padded.shape[2] // factor, factor)
    return padded.reshape(shape).max(axis=(1, 3, 5))


def _truncate(meshes: list[Visual3dLabelMesh], cap: int) -> list[Visual3dLabelMesh]:
    """Proportionally keep triangles per label when the total exceeds the cap."""
    total = sum(m.triangles for m in meshes) or 1
    out: list[Visual3dLabelMesh] = []
    for mesh in meshes:
        keep = max(1, int(mesh.triangles * cap / total))
        verts = np.frombuffer(base64.b64decode(mesh.positions), dtype="<f4").reshape(-1, 3)
        faces = np.frombuffer(base64.b64decode(mesh.indices), dtype="<u4").reshape(-1)[:keep * 3].reshape(-1, 3)
        used = np.unique(faces)
        remap = -np.ones(int(faces.max()) + 1 if faces.size else 1, dtype=np.int64)
        remap[used] = np.arange(used.size)
        faces = remap[faces].astype(np.uint32)
        verts = verts[used]
        normals = np.frombuffer(base64.b64decode(mesh.normals), dtype="<f4").reshape(-1, 3)[used]
        out.append(mesh.model_copy(update={
            "vertices": int(verts.shape[0]),
            "triangles": int(faces.shape[0]),
            "positions": _b64_f32(verts),
            "normals": _b64_f32(normals),
            "indices": _b64_u32(faces.reshape(-1)),
        }))
    return out


def build_visual3d(rdir: Path, quant_data: dict) -> Visual3dAsset:
    """Generate the cached isosurface asset for one finished inference run."""
    mask_path = Path(rdir) / "mask.nii.gz"
    mask = np.asarray(nib.load(str(mask_path)).dataobj)
    mask = np.rint(mask.astype(np.float32)).astype(np.int16)
    spacing = [float(s) for s in quant_data.get("spacing_mm", [1.0, 1.0, 1.0])]
    label_defs = [(str(item["name"]), int(item["label"])) for item in quant_data.get("labels", []) if int(item["label"]) != 0]

    factor = next((f for f in FACTORS if max(mask.shape) // f <= MAX_GRID_DIM), FACTORS[-1])
    meshes: list[Visual3dLabelMesh] = []
    while True:
        step = [s * factor for s in spacing]
        sub = _subsample(mask, factor)
        meshes = []
        for i, (name, value) in enumerate(label_defs):
            mesh = surface_mesh(sub == value, step)
            if mesh is None:
                continue
            verts, faces, normals = mesh
            meshes.append(Visual3dLabelMesh(
                name=name, label=value, color=list(COLORS[i % len(COLORS)]),
                vertices=int(verts.shape[0]), triangles=int(faces.shape[0]),
                positions=_b64_f32(verts), normals=_b64_f32(normals), indices=_b64_u32(faces.reshape(-1)),
            ))
        total = sum(m.triangles for m in meshes)
        if total <= MAX_TOTAL_TRIANGLES or factor == FACTORS[-1]:
            break
        factor = FACTORS[FACTORS.index(factor) + 1]
        log.info("3D 资产三角形超限 total=%d，提高降采样步长 factor=%d", total, factor)
    truncated = total > MAX_TOTAL_TRIANGLES
    if truncated:
        meshes = _truncate(meshes, MAX_TOTAL_TRIANGLES)
        log.warning("3D 资产已达降采样上限仍超规模 total=%d，按比例截断至 %d 三角形", total, MAX_TOTAL_TRIANGLES)

    return Visual3dAsset(
        version=ASSET_VERSION,
        case_id=str(quant_data.get("case_id", "")),
        shape=[int(s) for s in mask.shape],
        spacing_mm=spacing,
        factor=factor,
        truncated=truncated,
        labels=meshes,
    )


def visual3d_asset(rdir: Path, quant_data: dict) -> Visual3dAsset:
    """Return the cached 3D asset for a run, generating it on first request."""
    rdir = Path(rdir)
    cache = rdir / VISUAL3D_DIR / VISUAL3D_FILE
    if cache.is_file():
        from ..storage import read_json

        return Visual3dAsset.model_validate(read_json(cache))
    asset = build_visual3d(rdir, quant_data)
    write_json_atomic(cache, asset.model_dump())
    log.info("3D 资产生成 run=%s labels=%d triangles=%d factor=%d", rdir.name,
             len(asset.labels), sum(m.triangles for m in asset.labels), asset.factor)
    return asset
