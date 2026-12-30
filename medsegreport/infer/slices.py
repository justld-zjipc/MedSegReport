"""Slice selection, rendering and caching for 3D volumes and segmentation masks.

The rendering core is pure (numpy/PIL in -> PIL.Image out); ``SliceSource`` binds it
to a run directory's NIfTI pair and provides filtered listings plus PNG caching.
"""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..contracts import KeySlice, SliceItem, SliceQueryResult

COLORS = [(255, 82, 82), (82, 214, 128), (82, 158, 255), (255, 205, 66), (198, 118, 255)]
AXES = [(2, "axial"), (1, "coronal"), (0, "sagittal")]
AXIS_BY_NAME = {name: axis for axis, name in AXES}
AXIS_TAG = {2: "Z", 1: "Y", 0: "X"}
DISPLAY_MODES = ("overlay", "image", "mask")
SORT_MODES = ("index", "area")
MAX_WALL_SLICES = 36
DEFAULT_TARGET = 256
CACHE_DIR = "slice_cache"
KEY_SLICES_DIR = "key_slices"


def _font(size: int = 12) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _ascii(text: str, fallback: str = "") -> str:
    cleaned = "".join(c if 32 <= ord(c) < 127 else "?" for c in str(text))
    return cleaned.strip() or fallback


def volume_window(image: np.ndarray, percentiles: tuple[float, float] = (1.0, 99.0)) -> tuple[float, float]:
    """Compute one intensity window for the whole volume (comparable across slices)."""
    values = image[np.isfinite(image)]
    if values.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(values, percentiles)
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        lo, hi = float(values.min()), float(values.max())
        if hi <= lo:
            hi = lo + 1.0
    return float(lo), float(hi)


def _apply_window(img2d: np.ndarray, lo: float, hi: float) -> np.ndarray:
    clean = np.nan_to_num(img2d.astype(np.float32), nan=lo, posinf=hi, neginf=lo)
    return (np.clip((clean - lo) / (hi - lo), 0.0, 1.0) * 255).astype(np.uint8)


def _window(img2d: np.ndarray, percentiles: tuple[float, float]) -> np.ndarray:
    """Per-image window helper kept for callers that do not have a volume window."""
    lo, hi = volume_window(img2d, percentiles)
    return _apply_window(img2d, lo, hi)


def area_profile(foreground: np.ndarray, axis: int) -> np.ndarray:
    """Foreground voxel count per slice along ``axis``."""
    other = tuple(i for i in range(3) if i != axis)
    return foreground.sum(axis=other)


def select_slice_indices(
    areas: np.ndarray,
    step: int = 1,
    min_area: int = 0,
    sort: str = "index",
) -> tuple[list[int], int]:
    """Filter and order slice indices; returns (candidates, peak_index)."""
    step = max(1, int(step))
    min_area = max(0, int(min_area))
    peak = int(np.argmax(areas)) if areas.size and areas.max() > 0 else -1
    candidates = [i for i in range(0, areas.size, step) if int(areas[i]) >= min_area]
    # Always keep the lesion peak visible even when the interval would skip it.
    if peak >= 0 and peak not in candidates and int(areas[peak]) >= min_area:
        candidates.append(peak)
        candidates.sort()
    if sort == "area":
        candidates.sort(key=lambda i: (-int(areas[i]), i))
    return candidates, peak


def render_slice(
    image2d: np.ndarray,
    mask2d: np.ndarray,
    labels: dict[str, int],
    *,
    lo: float,
    hi: float,
    spacing: list[float],
    axis_name: str,
    index: int,
    area: int,
    mode: str = "overlay",
    target: int = DEFAULT_TARGET,
) -> Image.Image:
    """Render one annotated, aspect-correct PNG for the requested display mode."""
    if mode not in DISPLAY_MODES:
        raise ValueError(f"不支持的显示模式: {mode}")
    axis = AXIS_BY_NAME[axis_name]
    other = tuple(i for i in range(3) if i != axis)
    spacing = (list(spacing) + [1.0, 1.0, 1.0])[:3]
    gray = _apply_window(image2d, lo, hi)
    if mode == "image":
        rgb = np.stack([gray] * 3, axis=-1).astype(np.float32)
    else:
        rgb = (np.zeros((*gray.shape, 3), dtype=np.float32) + 22.0) if mode == "mask" else np.stack([gray] * 3, axis=-1).astype(np.float32)
        bg_weight, color_weight = (0.2, 0.8) if mode == "mask" else (0.5, 0.5)
        for i, (_, value) in enumerate([(k, v) for k, v in labels.items() if v != 0]):
            if value not in mask2d:
                continue
            color = np.array(COLORS[i % len(COLORS)], dtype=np.float32)
            sel = mask2d == value
            rgb[sel] = rgb[sel] * bg_weight + color * color_weight

    # np.rot90 turns (s0, s1) into (s1, s0): width maps to other[0], height to other[1].
    phys_w = float(image2d.shape[0] * spacing[other[0]])
    phys_h = float(image2d.shape[1] * spacing[other[1]])
    scale = min(target / max(phys_w, 1e-6), target / max(phys_h, 1e-6))
    width = max(1, round(phys_w * scale))
    height = max(1, round(phys_h * scale))

    pil = Image.fromarray(np.rot90(rgb.astype(np.uint8)), mode="RGB").resize(
        (width, height), Image.Resampling.BILINEAR
    )
    header_h = 36
    canvas = Image.new("RGB", (max(width, 270), height + header_h), (15, 23, 42))
    canvas.paste(pil, ((canvas.width - width) // 2, header_h))
    draw = ImageDraw.Draw(canvas)
    font = _font(12)
    physical = index * spacing[axis]
    title = f"{axis_name.upper()}/{AXIS_TAG[axis]} #{index:03d}  {physical:.1f}mm  area={area}vox"
    draw.text((6, 2), title, fill=(255, 255, 255), font=font)
    legend = "  ".join(f"{_ascii(k, 'label')}={v}" for k, v in labels.items() if v != 0)
    while legend and draw.textbbox((0, 0), legend, font=font)[2] > canvas.width - 12:
        legend = legend[:-4] + "..."
    draw.text((6, 18), legend, fill=(148, 163, 184), font=font)
    return canvas


def make_key_slices(
    image: np.ndarray,
    mask: np.ndarray,
    labels: dict[str, int],
    out_dir: Path,
    max_slices: int = 3,
    percentiles: tuple[float, float] = (1.0, 99.0),
    spacing: list[float] | None = None,
) -> list[KeySlice]:
    """Select slices with maximum foreground area across axial/coronal/sagittal."""
    slices_dir = out_dir / KEY_SLICES_DIR
    slices_dir.mkdir(parents=True, exist_ok=True)
    foreground = mask > 0
    candidates = []
    for axis, name in AXES:
        areas = area_profile(foreground, axis)
        index = int(np.argmax(areas))
        if areas[index] > 0:
            candidates.append((int(areas[index]), name, axis, index))
    candidates.sort(reverse=True)
    chosen = candidates[:max_slices]
    if not chosen:
        return []

    base = image[0] if image.ndim == 4 else image
    lo, hi = volume_window(base, percentiles)
    voxel_spacing = [float(x) for x in spacing] if spacing is not None else [1.0, 1.0, 1.0]
    results: list[KeySlice] = []
    for area, name, axis, index in chosen:
        img2d = np.take(base, index, axis=axis)
        msk2d = np.take(mask, index, axis=axis)
        pil = render_slice(
            img2d, msk2d, labels,
            lo=lo, hi=hi, spacing=voxel_spacing, axis_name=name,
            index=index, area=area, mode="overlay",
        )
        filename = f"{name}_{index:03d}.png"
        pil.save(slices_dir / filename)
        results.append(KeySlice(axis=name, index=index, foreground_voxels=area, file=f"{KEY_SLICES_DIR}/{filename}"))
    return results


def input_channel_paths(rdir: Path) -> list[Path]:
    """Persisted input channel files of a run, in channel order (legacy single file included)."""
    rdir = Path(rdir)
    channels = sorted(rdir.glob("input_[0-9][0-9][0-9][0-9].nii.gz"))
    if channels:
        return channels
    single = rdir / "input.nii.gz"
    return [single] if single.is_file() else []


def input_image_path(rdir: Path) -> Path | None:
    """Display image of a run: legacy single-channel file or first channel of a multi-channel run."""
    paths = input_channel_paths(rdir)
    return paths[0] if paths else None


class SliceSource:
    """Lazy 3D image/mask reader with unified window, area profiles and PNG cache."""

    def __init__(
        self,
        rdir: Path,
        labels: dict[str, int],
        spacing: list[float],
        percentiles: tuple[float, float] = (1.0, 99.0),
    ):
        self.rdir = Path(rdir)
        self.labels = dict(labels)
        self.spacing = [float(x) for x in spacing]
        self.percentiles = percentiles
        self._image: np.ndarray | None = None
        self._mask: np.ndarray | None = None
        self._window: tuple[float, float] | None = None
        self._areas: dict[str, np.ndarray] = {}

    @property
    def image(self) -> np.ndarray:
        if self._image is None:
            path = input_image_path(self.rdir)
            if path is None:
                raise FileNotFoundError(f"运行目录缺少输入影像: {self.rdir}")
            img = nib.load(str(path))
            data = np.asarray(img.dataobj, dtype=np.float32)
            self._image = data[0] if data.ndim == 4 else data
            if self._image.ndim != 3:
                raise ValueError(f"仅支持 3D 影像，实际维度 {self._image.ndim}")
        return self._image

    @property
    def mask(self) -> np.ndarray:
        if self._mask is None:
            msk = np.asarray(nib.load(str(self.rdir / "mask.nii.gz")).dataobj, dtype=np.float32)
            self._mask = np.rint(msk).astype(np.int16)
            if self._mask.shape != self.image.shape:
                raise ValueError(f"掩膜形状与输入不一致: {self._mask.shape} vs {self.image.shape}")
        return self._mask

    @property
    def window(self) -> tuple[float, float]:
        if self._window is None:
            self._window = volume_window(self.image, self.percentiles)
        return self._window

    def areas(self, axis_name: str) -> np.ndarray:
        if axis_name not in AXIS_BY_NAME:
            raise ValueError(f"不支持的轴位: {axis_name}")
        if axis_name not in self._areas:
            self._areas[axis_name] = area_profile(self.mask > 0, AXIS_BY_NAME[axis_name])
        return self._areas[axis_name]

    def info(
        self,
        axis_name: str,
        step: int = 1,
        min_area: int = 0,
        sort: str = "index",
        limit: int = MAX_WALL_SLICES,
        mode: str = "overlay",
    ) -> SliceQueryResult:
        if sort not in SORT_MODES:
            raise ValueError(f"不支持的排序方式: {sort}")
        if mode not in DISPLAY_MODES:
            raise ValueError(f"不支持的显示模式: {mode}")
        step = max(1, min(int(step), 1000))
        min_area = max(0, int(min_area))
        limit = max(1, min(int(limit), MAX_WALL_SLICES))
        areas = self.areas(axis_name)
        candidates, peak = select_slice_indices(areas, step, min_area, sort)
        total_fg = max(1, int((self.mask > 0).sum()))
        axis = AXIS_BY_NAME[axis_name]
        items = [
            SliceItem(
                axis=axis_name,
                index=i,
                foreground_voxels=int(areas[i]),
                file=self.cache_file(axis_name, i, mode),
                coordinate_mm=round(i * self.spacing[axis], 3),
                area_ratio=round(float(areas[i]) / total_fg, 6),
                is_peak=(i == peak),
                mode=mode,
            )
            for i in candidates[:limit]
        ]
        return SliceQueryResult(
            axis=axis_name, depth=int(areas.size), step=step, min_area=min_area,
            sort=sort, total=len(candidates), peak_index=peak, limit=limit, items=items,
        )

    def render(
        self,
        axis_name: str,
        index: int,
        mode: str = "overlay",
        target: int = DEFAULT_TARGET,
    ) -> Image.Image:
        areas = self.areas(axis_name)
        if not (0 <= index < areas.size):
            raise IndexError(f"切片索引越界: {axis_name} #{index} (0..{areas.size - 1})")
        axis = AXIS_BY_NAME[axis_name]
        img2d = np.take(self.image, index, axis=axis)
        msk2d = np.take(self.mask, index, axis=axis)
        lo, hi = self.window
        return render_slice(
            img2d,
            msk2d,
            self.labels,
            lo=lo,
            hi=hi,
            spacing=self.spacing,
            axis_name=axis_name,
            index=index,
            area=int(areas[index]),
            mode=mode,
            target=max(128, min(int(target), 512)),
        )

    @staticmethod
    def cache_file(axis_name: str, index: int, mode: str = "overlay") -> str:
        return f"{CACHE_DIR}/{axis_name}_{index:03d}_{mode}.png"

    def cache_path(self, axis_name: str, index: int, mode: str = "overlay") -> Path:
        path = self.rdir / self.cache_file(axis_name, index, mode)
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            self.render(axis_name, index, mode=mode).save(path)
        return path

    def key_slice(self, axis_name: str, index: int, mode: str = "overlay") -> KeySlice:
        areas = self.areas(axis_name)
        if not (0 <= index < areas.size):
            raise IndexError(f"切片索引越界: {axis_name} #{index}")
        return KeySlice(
            axis=axis_name,
            index=index,
            foreground_voxels=int(areas[index]),
            file=self.cache_file(axis_name, index, mode),
        )
