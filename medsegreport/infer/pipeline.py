"""End-to-end inference: predict -> quantify -> key slices -> report."""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from ..config import load_config
from ..contracts import QuantResult, utc_now
from ..data.dataset import MAX_CHANNELS, load_nifti_channels
from ..logging_conf import get_logger
from ..models.base import get_backend
from ..report.service import generate_report
from ..report.templates import ComposedTemplate
from ..storage import load_dataset, load_model, new_run_id, run_dir, write_json_atomic
from .quantify import quantify
from .slices import make_key_slices

log = get_logger("infer.pipeline")


def infer_file(
    image_path: Path | list[Path],
    model_name: str,
    version: str,
    run_id: str | None = None,
    with_report: bool = True,
    template: ComposedTemplate | None = None,
) -> dict:
    cfg = load_config()
    paths = [image_path] if isinstance(image_path, (str, Path)) else [Path(p) for p in image_path]
    if not paths or len(paths) > MAX_CHANNELS:
        raise ValueError(f"输入文件数量需为 1~{MAX_CHANNELS}")
    model_spec, weights_dir = load_model(model_name, version)
    modality = list(cfg.get("default_modality", ["MRI"]))
    try:
        dspec, _ = load_dataset(model_spec.dataset)
        if dspec.modality:
            modality = list(dspec.modality)
    except Exception:
        log.warning("读取数据集模态失败，回退默认模态 dataset=%s", model_spec.dataset)
    channels: list[np.ndarray] = []
    affine = header = None
    spacing: list[float] = [1.0, 1.0, 1.0]
    for path in paths:
        loaded, this_affine, this_header, this_spacing = load_nifti_channels(path)
        if affine is None:
            affine, header, spacing = this_affine, this_header, this_spacing
        elif loaded[0].shape != channels[0].shape or not np.allclose(this_affine, affine, atol=1e-4):
            raise ValueError(f"多通道输入的形状或仿射不一致: {path.name}")
        channels.extend(loaded)
    data = channels[0]
    run_id = run_id or new_run_id("infer")
    rdir = run_dir(run_id)
    rdir.mkdir(parents=True, exist_ok=True)
    input_paths: list[Path] = []
    for idx, channel in enumerate(channels):
        if len(channels) == 1:
            dest = rdir / "input.nii.gz"
        else:
            dest = rdir / f"input_{idx:04d}.nii.gz"
        nib.save(nib.Nifti1Image(channel, affine, header=header), str(dest))
        input_paths.append(dest)
    mask_path = rdir / "mask.nii.gz"

    meta = {
        "run_id": run_id,
        "task": "infer",
        "status": "running",
        "image": str(paths[0]) if len(paths) == 1 else [str(p) for p in paths],
        "model": model_name,
        "version": version,
        "started_at": utc_now(),
    }
    write_json_atomic(rdir / "meta.json", meta)
    log.info("推理开始 run_id=%s image=%s channels=%d model=%s/%s backend=%s",
             run_id, paths[0], len(channels), model_name, version, model_spec.backend)
    try:
        backend = get_backend(model_spec.backend)
        backend.predict(input_paths, weights_dir, mask_path, model_spec)
        log.info("分割完成 run_id=%s mask=%s", run_id, mask_path)
        mask_img = nib.load(str(mask_path))
        mask = np.rint(np.asarray(mask_img.dataobj, dtype=np.float32)).astype(np.int16)
        if mask.shape != data.shape:
            raise ValueError(f"掩膜形状与输入不一致: {mask.shape} vs {data.shape}")
        if not np.allclose(mask_img.affine, affine, atol=1e-4):
            raise ValueError("掩膜仿射与输入不一致")

        stats = quantify(mask, spacing, model_spec.labels)
        slices = make_key_slices(
            np.expand_dims(data, 0),
            mask,
            model_spec.labels,
            rdir,
            max_slices=int(cfg["llm"].get("max_slices", 3)),
            percentiles=tuple(cfg.get("slice_window_percentiles", [1.0, 99.0])),
            spacing=spacing,
        )
        quant = QuantResult(
            case_id=paths[0].stem.replace(".nii", ""),
            image_file=str(paths[0]),
            shape=list(data.shape),
            spacing_mm=spacing,
            modality=modality,
            labels=stats,
            total_foreground_voxels=int((mask > 0).sum()),
            total_foreground_volume_ml=round(float((mask > 0).sum()) * float(np.prod(spacing)) / 1000.0, 4),
            key_slices=slices,
            model={"name": model_name, "version": version, "backend": model_spec.backend},
            disclaimer=cfg["disclaimer"],
        )
        write_json_atomic(rdir / "quant.json", quant.model_dump())
        log.info("定量与关键切片完成 run_id=%s labels=%d slices=%d foreground_voxels=%d",
                 run_id, len(stats), len(slices), quant.total_foreground_voxels)
        report = (generate_report(quant, slices_dir=rdir, cfg=cfg, quant_file="quant.json", template=template)
                  if with_report else None)
        if report is not None:
            write_json_atomic(rdir / "report.json", report.model_dump())
        meta.update(
            status="done",
            mask_file="mask.nii.gz",
            quant_file="quant.json",
            report_file="report.json" if report is not None else "",
            finished_at=utc_now(),
        )
        write_json_atomic(rdir / "meta.json", meta)
        log.info("推理完成 run_id=%s report_status=%s",
                 run_id, report.status if report is not None else "skipped")
    except Exception as exc:
        meta.update(status="failed", error=str(exc), finished_at=utc_now())
        write_json_atomic(rdir / "meta.json", meta)
        log.exception("推理失败 run_id=%s error=%s", run_id, exc)
        raise
    return meta
