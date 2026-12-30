"""Command-line entry point: prepare, import-model, train, validate, infer, report, pdf, list, serve."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import clear_user_config, load_config, public_llm_config, save_user_config
from .contracts import QuantResult
from .data.prepare import prepare_from_nnunet_raw
from .infer.pipeline import infer_file
from .logging_conf import configure_logging, get_logger, log_file_path
from .models.nnunet import import_release
from .report.llm import LLMError, OpenAICompatClient
from .report.pdf import write_report_pdf
from .report.service import generate_report
from .report.templates import resolve_template
from .storage import list_datasets, list_models, read_json, write_json_atomic
from .train.runner import train, validate

log = get_logger("cli")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="medsegreport", description="MedSegReport: 3D 分割 + 多模态大模型报告草稿")
    sub = p.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("prepare", help="导入 MSD/nnU-Net 原始数据集到统一布局")
    q.add_argument("--source", required=True, type=Path)
    q.add_argument("--name", required=True)
    q.add_argument("--splits-from", type=Path, help="nnU-Net splits_final.json，用于复现官方折划分")
    q.add_argument("--fold", type=int, default=0)
    q.add_argument("--seed", type=int, default=42)
    q.add_argument("--dataset-id", default="")

    q = sub.add_parser("import-model", help="导入已训练的 nnU-Net v2 权重目录")
    q.add_argument("--source", required=True, type=Path)
    q.add_argument("--name", required=True)
    q.add_argument("--version", required=True)
    q.add_argument("--dataset", required=True)
    q.add_argument("--dataset-id", default="Dataset004_Hippocampus")
    q.add_argument("--folds", default="", help="逗号分隔，如 0,1；留空自动检测")
    q.add_argument("--checkpoint", default="checkpoint_best.safetensors")
    q.add_argument("--device", default="cuda")
    q.add_argument("--note", default="")
    q.add_argument("--display-name", default="",
                   help="工作台下拉框显示的中文名称（如「海马体 MRI」），留空显示模型原名")

    q = sub.add_parser("train", help="训练 3D 分割模型（nnU-Net v2）")
    q.add_argument("--dataset", required=True)
    q.add_argument("--run-id", default="")
    q.add_argument("--version", default="0.1.0")
    q.add_argument("--fold", type=int, default=0)
    q.add_argument("--configuration", default="3d_fullres")
    q.add_argument("--device", default="")
    q.add_argument("--trainer-class", default="nnUNetTrainer")
    q.add_argument("--resume", action="store_true")

    q = sub.add_parser("validate", help="在指定划分上验证模型并输出指标")
    q.add_argument("--dataset", required=True)
    q.add_argument("--model", required=True)
    q.add_argument("--version", required=True)
    q.add_argument("--split", default="val", choices=["train", "val", "test"])
    q.add_argument("--run-id", default="")

    q = sub.add_parser("infer", help="对单个 3D NIfTI 推理并生成定量与报告草稿")
    q.add_argument("--image", required=True, type=Path)
    q.add_argument("--model", required=True)
    q.add_argument("--version", required=True)
    q.add_argument("--run-id", default="")
    q.add_argument("--no-report", action="store_true")
    q.add_argument("--template", default="", help="报告模板 <科室ID>:<检查类型ID>，默认通用模板")

    q = sub.add_parser("report", help="基于已有 quant.json 重新生成报告草稿")
    q.add_argument("--quant", required=True, type=Path)
    q.add_argument("--out", type=Path)
    q.add_argument("--template", default="", help="报告模板 <科室ID>:<检查类型ID>，默认通用模板")

    q = sub.add_parser("pdf", help="将报告草稿、定量结果与送模切片导出为 PDF")
    q.add_argument("--run", type=Path, help="运行目录（含 quant.json 与 report.json）")
    q.add_argument("--quant", type=Path, help="quant.json 路径；与 --run 二选一")
    q.add_argument("--report", type=Path, help="report.json 路径（默认与 quant.json 同目录）")
    q.add_argument("--out", type=Path, help="输出 PDF 路径（默认 <run>/report.pdf）")

    q = sub.add_parser("llm-config", help="查看或保存本地大模型配置（~/.config/medsegreport/llm.json）")
    q.add_argument("--show", action="store_true", help="仅显示当前生效配置（密钥脱敏）")
    q.add_argument("--preset", choices=["deepseek", "openai", "ollama"], help="快速预设")
    q.add_argument("--enable", dest="enabled", action="store_true", default=None)
    q.add_argument("--disable", dest="enabled", action="store_false", default=None)
    q.add_argument("--base-url")
    q.add_argument("--model")
    q.add_argument("--api-key", help="API Key；不传则保持已保存密钥（命令行历史可能可见，建议用 Web 面板输入）")
    q.add_argument("--clear-key", action="store_true", help="清除已保存的 API Key")
    q.add_argument("--timeout", type=int)
    q.add_argument("--max-slices", type=int)
    q.add_argument("--send-images", dest="send_images", action="store_true", default=None)
    q.add_argument("--no-images", dest="send_images", action="store_false", default=None)
    q.add_argument("--thinking", choices=["auto", "enabled", "disabled"])
    q.add_argument("--reset", action="store_true", help="删除本地保存的配置")

    sub.add_parser("llm-test", help="测试当前大模型连接（仅发送短文本）")

    sub.add_parser("list", help="列出已导入的数据集与模型")

    q = sub.add_parser("serve", help="启动最小单页 Web 工作台")
    q.add_argument("--host", default="127.0.0.1")
    q.add_argument("--port", type=int, default=7866)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging()
    log.info("命令开始 cmd=%s", args.cmd)
    cfg = load_config()
    if args.cmd == "prepare":
        spec, splits = prepare_from_nnunet_raw(
            args.source, args.name, splits_from=args.splits_from, fold=args.fold,
            seed=args.seed, dataset_id=args.dataset_id,
        )
        print(f"数据集已导入: {spec.name} (train={len(splits.train)}, val={len(splits.val)}, test={len(splits.test)})")
    elif args.cmd == "import-model":
        folds = [int(x) for x in args.folds.split(",") if x.strip()] or None
        spec = import_release(
            args.source, args.name, args.version, dataset=args.dataset, dataset_id=args.dataset_id,
            folds=folds, checkpoint=args.checkpoint, note=args.note, display_name=args.display_name,
            device=args.device,
        )
        print(f"模型已导入: {spec.name}/{spec.version} (backend={spec.backend}, folds={spec.folds})")
    elif args.cmd == "train":
        meta = train(
            args.dataset, run_id=args.run_id or None, version=args.version, fold=args.fold,
            configuration=args.configuration, device=args.device or None, resume=args.resume,
            trainer_class=args.trainer_class,
        )
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    elif args.cmd == "validate":
        meta = validate(args.dataset, args.model, args.version, split=args.split, run_id=args.run_id or None)
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    elif args.cmd == "infer":
        try:
            template = resolve_template(args.template)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        meta = infer_file(args.image, args.model, args.version, run_id=args.run_id or None,
                          with_report=not args.no_report, template=template)
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    elif args.cmd == "report":
        try:
            template = resolve_template(args.template)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        quant = QuantResult.model_validate(read_json(args.quant))
        report = generate_report(quant, slices_dir=args.quant.parent, cfg=cfg,
                                 quant_file=args.quant.name, template=template)
        out = args.out or args.quant.parent / "report.json"
        write_json_atomic(out, report.model_dump())
        log.info("报告写出 path=%s template=%s status=%s", out, template.ref.name, report.status)
        print(json.dumps(report.model_dump(), ensure_ascii=False, indent=2))
    elif args.cmd == "pdf":
        quant_path = args.quant or (args.run / "quant.json" if args.run else None)
        if quant_path is None:
            print("请指定 --run 或 --quant", file=sys.stderr)
            return 2
        try:
            out = write_report_pdf(quant_path, args.report, args.out)
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(f"PDF 已生成: {out}")
    elif args.cmd == "llm-config":
        if args.reset:
            clear_user_config()
            print(json.dumps(public_llm_config(load_config()), ensure_ascii=False, indent=2))
            return 0
        patch: dict = {}
        if args.preset == "deepseek":
            patch.update(base_url="https://api.deepseek.com", model="deepseek-flash",
                         thinking="disabled", send_images=True)
        elif args.preset == "openai":
            patch.update(base_url="https://api.openai.com/v1", model="gpt-4o-mini", thinking="auto")
        elif args.preset == "ollama":
            patch.update(base_url="http://127.0.0.1:11434/v1", model="qwen2.5vl:7b", thinking="auto")
        for field in ("enabled", "base_url", "model", "timeout", "max_slices", "send_images", "thinking"):
            val = getattr(args, field)
            if val is not None:
                patch[field] = val
        if args.api_key is not None:
            patch["api_key"] = args.api_key
        if args.clear_key:
            patch["api_key"] = ""
        if patch and not args.show:
            save_user_config(patch)
        print(json.dumps(public_llm_config(load_config()), ensure_ascii=False, indent=2))
    elif args.cmd == "llm-test":
        llm = dict(cfg["llm"])
        llm["enabled"] = True
        llm["send_images"] = False
        llm["timeout"] = min(float(llm.get("timeout", 60)), 20.0)
        try:
            reply = OpenAICompatClient(llm).chat("请只回复 OK 两个字母。")
        except LLMError as exc:
            log.warning("大模型连接测试失败 model=%s error=%s", llm["model"], exc, exc_info=True)
            print(f"连接失败: {exc}", file=sys.stderr)
            return 1
        log.info("大模型连接测试成功 model=%s base_url=%s", llm["model"], llm["base_url"])
        print(f"连接成功: model={llm['model']}, base_url={llm['base_url']}, reply={reply[:200]}")
    elif args.cmd == "list":
        print("数据集:")
        for d in list_datasets():
            print(f"  - {d.name}: {d.num_training} 训练 / {d.num_test} 测试, 标签={d.labels}")
        print("模型:")
        for m in list_models():
            label = f"（{m.display_name}）" if m.display_name else ""
            print(f"  - {m.name}/{m.version}{label}: backend={m.backend}, dataset={m.dataset}, folds={m.folds}")
    elif args.cmd == "serve":
        import uvicorn

        from .web.app import app

        log.info("启动 Web 工作台 host=%s port=%s log_file=%s", args.host, args.port, log_file_path())
        uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
