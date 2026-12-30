#!/usr/bin/env python
"""后台按 nnU-Net 官方默认设置（nnUNetTrainer，1000 epochs）重训指定数据集。

- 依次训练 --datasets 列出的每个数据集（fold 0、3d_fullres、cuda），留出独立 run 工作区；
- 训练完成后把旧模型备份到 runs/backup/<名称>-<版本>-<时间>，再覆盖发布同名版本；
- 进程被外部中断时，未完成的训练可凭状态文件以 resume=True 从已有检查点续训；
- 日志 runs/logs/retrain_official.log，状态 runs/retrain_official_state.json。

用法示例：
    python scripts/retrain_official.py --datasets Task10_Colon Task07_Pancreas
    python scripts/retrain_official.py --datasets Task05_Prostate --trainer nnUNetTrainer --version 0.1.0

注意：脚本直接调用训练路径，不经过 Web 进程的单 GPU 锁；运行期间请勿在网页上提交训练/验证任务。
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
from datetime import datetime

import yaml

from medsegreport.models.nnunet import import_release
from medsegreport.storage import dataset_dir, model_dir, read_json, runs_dir
from medsegreport.train.runner import train

STATE_FILE = runs_dir() / "retrain_official_state.json"
LOG_FILE = runs_dir() / "logs" / "retrain_official.log"

log = logging.getLogger("retrain_official")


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


def dataset_id_of(name: str) -> str:
    meta = dataset_dir(name) / "dataset.yaml"
    if meta.is_file():
        try:
            loaded = yaml.safe_load(meta.read_text(encoding="utf-8")) or {}
            if loaded.get("dataset_id"):
                return str(loaded["dataset_id"])
        except (yaml.YAMLError, OSError):
            pass
    return f"Dataset999_{name}"


def publish_model(name: str, result: dict, args: argparse.Namespace) -> None:
    """备份旧的同名模型并发布新模型；发布失败时回滚备份。"""
    source = runs_dir() / result["run_id"] / "model" / args.version
    target = model_dir(name, args.version)
    backup = None
    if target.exists():
        backup = runs_dir() / "backup" / f"{name}-{args.version}-{datetime.now():%Y%m%d-%H%M%S}"
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(target), str(backup))
        log.info("已备份旧模型 %s → %s", target, backup)
    try:
        import_release(
            source, name, args.version,
            dataset=name,
            dataset_id=dataset_id_of(name),
            device=args.device,
            note="nnUNetTrainer 官方默认 1000 epochs 重训",
        )
        log.info("新模型已发布 %s（run=%s）", target, result["run_id"])
    except Exception:
        if backup is not None and not target.exists():
            shutil.move(str(backup), str(target))
            log.warning("发布失败，已回滚旧模型 %s", target)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="nnU-Net 官方默认设置（1000 epochs）重训脚本")
    parser.add_argument("--datasets", nargs="+", required=True, help="要重训的数据集名称列表")
    parser.add_argument("--trainer", default="nnUNetTrainer", help="训练器类（默认官方 nnUNetTrainer，1000 epochs）")
    parser.add_argument("--version", default="0.1.0", help="发布版本（默认 0.1.0）")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--configuration", default="3d_fullres")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
    )
    log.info("官方 1000 epochs 重训启动 datasets=%s trainer=%s", args.datasets, args.trainer)
    state = load_state()
    for name in args.datasets:
        entry = state.setdefault(name, {"run_id": "", "done": False})
        if entry.get("done"):
            log.info("模型 %s 已重训发布，跳过", name)
            continue
        run_id = entry.get("run_id", "")
        meta_file = runs_dir() / run_id / "meta.json" if run_id else None
        if meta_file and meta_file.is_file():
            meta = read_json(meta_file)
            if meta.get("status") == "done":
                publish_model(name, meta, args)
                entry["done"] = True
                save_state(state)
                continue
            resume = meta.get("status") == "running"
        else:
            resume = False
        log.info("开始训练 %s trainer=%s epochs=1000 fold=%d resume=%s run_id=%s",
                 name, args.trainer, args.fold, resume, run_id or "new")
        result = train(name, run_id=run_id or None, version=args.version, fold=args.fold,
                       configuration=args.configuration, device=args.device,
                       resume=resume, trainer_class=args.trainer)
        entry["run_id"] = result["run_id"]
        save_state(state)
        publish_model(name, result, args)
        entry["done"] = True
        save_state(state)
        log.info("训练并发布完成 %s（run=%s）", name, result["run_id"])
    log.info("全部重训任务完成")


if __name__ == "__main__":
    main()
