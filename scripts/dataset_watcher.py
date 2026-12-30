#!/usr/bin/env python
"""常驻后台脚本：自动导入并训练上传到 data/datasets/ 的数据集 tar 包。

流程：每 POLL_SECONDS 秒扫描 data/datasets/*.tar → 大小与修改时间
STABLE_SECONDS 无变化且 tar 可完整读取即视为上传完成 → 解压（跳过
macOS ._*/.DS_Store 文件）→ 按 tar 包名导入（prepare_from_nnunet_raw，
随机种子 42）→ 训练（fold 0，nnUNetTrainer 官方默认 1000 epochs，版本 0.1.0，
configuration 3d_fullres，device cuda）。

- 已发布模型（data/models/<名称>/<版本>/model.yaml 存在）的数据集自动跳过；
- 已导入但未训练的数据集直接进入训练队列；
- 训练完成后自动把模型发布到 data/models/<名称>/<版本>（import_release）；
- 单个数据集失败最多重试 MAX_ATTEMPTS 次，状态记录在
  runs/dataset_watcher_state.json，日志写入 runs/logs/dataset_watcher.log。

注意：脚本直接调用训练路径，不经过 Web 进程的单 GPU 锁；脚本运行期间请勿
同时在网页上提交训练/验证任务。
"""
from __future__ import annotations

import json
import logging
import shutil
import tarfile
import time
from pathlib import Path

import yaml

from medsegreport.data.prepare import prepare_from_nnunet_raw
from medsegreport.models.nnunet import import_release
from medsegreport.storage import dataset_dir, dataset_root, model_dir, runs_dir
from medsegreport.train.runner import train

POLL_SECONDS = 300
STABLE_SECONDS = 120
VERSION = "0.1.0"
FOLD = 0
CONFIGURATION = "3d_fullres"
DEVICE = "cuda"
TRAINER = "nnUNetTrainer"
MAX_ATTEMPTS = 3
STATE_FILE = runs_dir() / "dataset_watcher_state.json"
LOG_FILE = runs_dir() / "logs" / "dataset_watcher.log"

log = logging.getLogger("dataset_watcher")


def load_state() -> dict:
    if STATE_FILE.is_file():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            log.warning("状态文件损坏，重建 %s", STATE_FILE)
    return {}


def save_state(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATE_FILE)


def tar_complete(path: Path) -> bool:
    """tar 大小与修改时间已稳定，且完整读取前后文件没有任何变化。"""
    try:
        before = path.stat()
        if time.time() - before.st_mtime < STABLE_SECONDS:
            return False
        with tarfile.open(path, "r:*") as tar:
            for _ in tar:
                pass
        after = path.stat()
        return (before.st_size, before.st_mtime) == (after.st_size, after.st_mtime)
    except (tarfile.TarError, OSError):
        return False


def extract_tar(path: Path, workdir: Path) -> Path:
    """解压到 workdir（跳过 macOS 元数据文件），返回含 dataset.json 的数据集目录。"""
    workdir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "r:*") as tar:
        members = [
            m for m in tar.getmembers()
            if not Path(m.name).name.startswith("._") and Path(m.name).name != ".DS_Store"
        ]
        tar.extractall(workdir, members=members, filter="data")
    candidates = sorted(workdir.rglob("dataset.json"), key=lambda p: len(p.parts))
    if not candidates:
        raise ValueError("tar 包内未找到 dataset.json")
    return candidates[0].parent


def dataset_id_of(name: str) -> str:
    """读取数据集元信息中的 nnU-Net dataset_id，缺失时按约定回退。"""
    meta = dataset_dir(name) / "dataset.yaml"
    if meta.is_file():
        try:
            loaded = yaml.safe_load(meta.read_text(encoding="utf-8")) or {}
            if loaded.get("dataset_id"):
                return str(loaded["dataset_id"])
        except (yaml.YAMLError, OSError):
            pass
    return f"Dataset999_{name}"


def publish_model(name: str, result: dict) -> None:
    """把训练产出的模型目录发布到 data/models/<名称>/<版本>，供网页推理使用。"""
    run_id = (result or {}).get("run_id", "")
    source = runs_dir() / run_id / "model" / VERSION
    try:
        import_release(
            source, name, VERSION,
            dataset=name,
            dataset_id=dataset_id_of(name),
            device=DEVICE,
            note="dataset_watcher 自动训练",
        )
        log.info("模型已发布 data/models/%s/%s", name, VERSION)
    except FileExistsError:
        log.info("模型 %s/%s 已存在，跳过发布", name, VERSION)


def process_tar(path: Path, state: dict) -> None:
    name = path.stem
    entry = state.setdefault(name, {"attempts": 0, "done": False, "last_error": ""})
    if entry.get("done"):
        return
    if (model_dir(name, VERSION) / "model.yaml").is_file():
        entry["done"] = True
        save_state(state)
        log.info("模型 %s/%s 已发布，跳过 %s", name, VERSION, path.name)
        return
    if entry["attempts"] >= MAX_ATTEMPTS:
        log.warning("%s 连续失败 %d 次，跳过（可删除 runs/dataset_watcher_state.json 重置）",
                    name, entry["attempts"])
        return

    entry["attempts"] += 1
    workdir = runs_dir() / f"watcher-extract-{name}"
    extracted = False
    try:
        if (dataset_dir(name) / "dataset.yaml").is_file():
            log.info("数据集 %s 已导入，直接进入训练", name)
        else:
            if not tar_complete(path):
                entry["attempts"] -= 1  # 未上传完成不计失败次数
                log.info("等待上传完成: %s", path.name)
                return
            # 复用上次失败留下的解压目录，避免大体积 tar 重复解压
            cached = sorted(workdir.rglob("dataset.json"), key=lambda p: len(p.parts)) if workdir.exists() else []
            if cached:
                source = cached[0].parent
                log.info("复用已解压目录 %s", source)
            else:
                log.info("解压 %s → %s", path.name, workdir)
                source = extract_tar(path, workdir)
                extracted = True
            log.info("导入数据集 %s（source=%s）", name, source)
            prepare_from_nnunet_raw(source, name=name, seed=42)
        log.info("开始训练 %s fold=%d configuration=%s trainer=%s device=%s",
                 name, FOLD, CONFIGURATION, TRAINER, DEVICE)
        result = train(name, version=VERSION, fold=FOLD, configuration=CONFIGURATION,
                       device=DEVICE, trainer_class=TRAINER)
        publish_model(name, result)
        entry["done"] = True
        entry["last_error"] = ""
        log.info("训练完成 %s：%s", name, json.dumps(result, ensure_ascii=False)[:300])
        if extracted and workdir.exists():
            shutil.rmtree(workdir, ignore_errors=True)
            log.info("已清理临时解压目录 %s", workdir)
    except Exception as exc:  # noqa: BLE001 记录后继续处理下一个数据集
        entry["last_error"] = str(exc)[:500]
        log.exception("处理 %s 失败（第 %d/%d 次）：%s", name, entry["attempts"], MAX_ATTEMPTS, exc)
    finally:
        save_state(state)


def main() -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
    )
    log.info("数据集训练看护脚本启动 datasets=%s poll=%ds trainer=%s",
             dataset_root(), POLL_SECONDS, TRAINER)
    state = load_state()
    while True:
        try:
            tars = sorted(dataset_root().glob("*.tar"), key=lambda p: p.stat().st_mtime)
            for path in tars:
                process_tar(path, state)
        except Exception:  # noqa: BLE001 单轮异常不影响常驻
            log.exception("轮询异常")
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
