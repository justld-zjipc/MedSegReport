"""Dataset zip upload + import pipeline for the training page.

Reuses data.prepare.prepare_from_nnunet_raw so the web path and the CLI
(`medsegreport prepare`) produce exactly the same unified layout.
"""
from __future__ import annotations

import re
import shutil
import tempfile
import zipfile
from pathlib import Path

from fastapi import HTTPException, UploadFile

from ..data.prepare import prepare_from_nnunet_raw
from ..logging_conf import get_logger
from ..storage import dataset_dir

log = get_logger("web.dataset_upload")

MAX_DATASET_UPLOAD = 4 * 1024 * 1024 * 1024  # 4GB
CHUNK = 8 * 1024 * 1024
NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def validate_dataset_name(name: str) -> str:
    if not NAME_RE.match(name or ""):
        raise HTTPException(422, "数据集名称仅限字母、数字、-、_")
    if (dataset_dir(name) / "dataset.yaml").exists():
        raise HTTPException(409, f"数据集 {name} 已存在，请换一个名称")
    return name


async def save_zip(upload: UploadFile, dest: Path) -> int:
    """Stream the upload to dest without loading it into memory."""
    name = upload.filename or ""
    if not name.lower().endswith(".zip"):
        raise HTTPException(422, "仅支持 .zip 数据集包")
    size = 0
    with dest.open("wb") as out:
        while True:
            chunk = await upload.read(CHUNK)
            if not chunk:
                break
            size += len(chunk)
            out.write(chunk)
            if size > MAX_DATASET_UPLOAD:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, "数据集包超过 4GB 限制")
    if size == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(413, "上传内容为空")
    return size


def _safe_extract(zip_path: Path, target: Path) -> Path:
    """Extract a zip into target, refusing path traversal; return the dir holding dataset.json."""
    target.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.infolist():
                rel = Path(member.filename)
                if rel.is_absolute() or ".." in rel.parts:
                    raise HTTPException(422, f"zip 内含非法路径: {member.filename}")
                out = (target / rel).resolve()
                if not out.is_relative_to(target.resolve()):
                    raise HTTPException(422, f"zip 内含非法路径: {member.filename}")
                if member.is_dir():
                    out.mkdir(parents=True, exist_ok=True)
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, out.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    except zipfile.BadZipFile as exc:
        raise HTTPException(422, "不是有效的 zip 文件") from exc
    roots = sorted(target.glob("**/dataset.json"), key=lambda p: len(p.parts))
    if not roots:
        raise HTTPException(422, "zip 中未找到 dataset.json（nnU-Net raw 布局见 docs/training.md）")
    return roots[0].parent


def import_dataset_zip(zip_path: Path, name: str, dataset_id: str, seed: int, work_dir: Path) -> dict:
    """Background job body: extract, validate nnU-Net raw layout, import into the unified layout."""
    raw_dir = work_dir / "raw"
    source = _safe_extract(zip_path, raw_dir)
    if not (source / "imagesTr").is_dir():
        raise HTTPException(422, f"zip 根目录缺少 imagesTr/（当前根: {source.name}），布局见 docs/training.md")
    spec, splits = prepare_from_nnunet_raw(
        source, name, splits_from=None, fold=0, seed=seed, dataset_id=dataset_id or "",
    )
    log.info("数据集导入完成 name=%s train=%d val=%d test=%d",
             spec.name, len(splits.train), len(splits.val), len(splits.test))
    return {
        "dataset": spec.name,
        "dataset_id": spec.dataset_id,
        "labels": {k: v for k, v in spec.labels.items() if v > 0},
        "channels": spec.channels,
        "train": len(splits.train),
        "val": len(splits.val),
        "test": len(splits.test),
        "seed": seed,
        "source": str(source),
    }


def make_work_dir(run_id: str) -> Path:
    """Fresh temp dir for one import job; cleaned up by the caller afterwards."""
    work = Path(tempfile.gettempdir()) / f"medsegreport-import-{run_id}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    return work
