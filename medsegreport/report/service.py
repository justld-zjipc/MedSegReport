"""Assemble QuantResult + key slices into a reviewed-draft ReportResult."""
from __future__ import annotations

from pathlib import Path

from ..config import load_config
from ..contracts import KeySlice, QuantResult, ReportResult
from ..logging_conf import get_logger
from .llm import OpenAICompatClient
from .prompt import build_prompt, build_system_prompt, legacy_fields, parse_sections
from .templates import ComposedTemplate, default_template

log = get_logger("report.service")


def generate_report(
    quant: QuantResult,
    slices_dir: Path | None = None,
    cfg: dict | None = None,
    quant_file: str = "",
    selected_slices: list[KeySlice] | None = None,
    template: ComposedTemplate | None = None,
) -> ReportResult:
    cfg = cfg or load_config()
    template = template or default_template()
    llm_cfg = cfg.get("llm", {})
    disclaimer = cfg.get("disclaimer", "AI 生成草稿，仅供科研与教学参考，需由临床医师复核，禁止直接用于诊疗决策。")
    base = ReportResult(
        status="disabled",
        case_id=quant.case_id,
        model=quant.model,
        provider={"model": str(llm_cfg.get("model", "")), "base_url": str(llm_cfg.get("base_url", ""))},
        disclaimer=disclaimer,
        quant_file=quant_file,
        template=template.ref,
    )
    if not llm_cfg.get("enabled"):
        log.info("报告生成跳过 case_id=%s reason=llm_disabled", quant.case_id)
        base.impression = "大模型报告未启用（可在 Web 工作台「大模型配置」或运行 medsegreport llm-config 启用）"
        return base

    images: list[bytes] = []
    sent: list[KeySlice] = []
    max_slices = int(llm_cfg.get("max_slices", 3))
    chosen = quant.key_slices if selected_slices is None else selected_slices
    if slices_dir and bool(llm_cfg.get("send_images", True)):
        for item in chosen[:max(0, max_slices)]:
            path = slices_dir / item.file
            if path.is_file():
                images.append(path.read_bytes())
                sent.append(item)
    prompt = build_prompt(quant, has_images=bool(images), selected_slices=sent, template=template)
    system_prompt = build_system_prompt(template)
    log.info("报告生成开始 case_id=%s model=%s base_url=%s template=%s images=%d prompt_chars=%d",
             quant.case_id, llm_cfg.get("model", ""), llm_cfg.get("base_url", ""),
             template.ref.name, len(images), len(prompt))
    try:
        raw = OpenAICompatClient(llm_cfg).chat(prompt, images, system_prompt=system_prompt)
        sections = parse_sections(raw, template.fields)
        fields = legacy_fields(sections)
        log.info("报告生成成功 case_id=%s sections=%d", quant.case_id, len(sections))
        return ReportResult(
            status="generated",
            case_id=quant.case_id,
            model=quant.model,
            provider={"model": llm_cfg.get("model", ""), "base_url": llm_cfg.get("base_url", "")},
            findings=fields["findings"],
            impression=fields["impression"],
            recommendation=fields["recommendation"],
            uncertainty=fields["uncertainty"],
            sections=sections,
            template=template.ref,
            review_required=True,
            disclaimer=disclaimer,
            quant_file=quant_file,
            selected_slices=sent,
        )
    except Exception as exc:
        log.warning("报告生成失败 case_id=%s error=%s", quant.case_id, exc, exc_info=True)
        return ReportResult(
            status="failed",
            case_id=quant.case_id,
            model=quant.model,
            provider={"model": llm_cfg.get("model", ""), "base_url": llm_cfg.get("base_url", "")},
            disclaimer=disclaimer,
            error=str(exc),
            quant_file=quant_file,
            template=template.ref,
            selected_slices=sent,
        )
