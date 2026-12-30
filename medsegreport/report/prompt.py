"""Prompt templates for structured diagnostic draft generation."""
from __future__ import annotations

import json
from typing import Any

from ..contracts import ReportSection
from .templates import ComposedTemplate, TemplateField

BASE_CONSTRAINTS = (
    "你是医学影像诊断研究助手，负责根据分割模型输出的病灶定量指标与关键切片，模拟医生阅片思路"
    "撰写影像诊断意见与鉴别诊断草稿。"
    "严格约束：只依据给定病灶影像与定量数据，不得编造病史、症状、实验室检查、既往治疗或正常参考范围；"
    "可给出影像主导的诊断倾向与鉴别诊断，但必须列出诊断依据与不确定性，"
    "并明确表述为辅助草稿、不得替代临床医师诊断，禁止直接用于诊疗决策。使用简体中文。"
    "定量表述规范：体积以 mL 保留两位小数，占比以百分数保留两位小数；"
    "正文不得引用体素数、体素索引或边界框坐标等原始模型输出。"
    "占比基于本次扫描视野（FOV）计算，不代表全身或整个器官的体积，不得使用全脑/全身占比等表述；"
    "质心等坐标未提供解剖坐标系统定义，除非给定数据明确提供轴向说明，否则不得据此推断解剖方位（如偏前、偏上）。"
)
SYSTEM_PROMPT = (
    BASE_CONSTRAINTS
    + "仅输出一个 JSON 对象，字段为：findings(字符串数组)、impression(字符串)、"
    "recommendation(字符串)、uncertainty(字符串)。"
)


def build_system_prompt(template: ComposedTemplate | None = None) -> str:
    """Global safety constraints plus department style and exam field schema."""
    if template is None:
        return SYSTEM_PROMPT
    dept, exam = template.department, template.exam
    parts = [BASE_CONSTRAINTS, f"本次科室规范：{dept.get('name', '')}（版本 {dept.get('version', '')}）。"]
    for key in ("role", "disease_scope", "terminology", "style", "constraints"):
        if dept.get(key):
            parts.append(f"{key}: {dept[key]}")
    parts.append(f"本次检查类型：{exam.get('name', '')}（版本 {exam.get('version', '')}）。")
    if exam.get("scope"):
        parts.append(f"适用范围: {exam['scope']}")
    parts.append("仅输出一个 JSON 对象，键为下列字段 key；其中 findings 为字符串数组，其余字段为字符串。")
    parts.append(json.dumps([f.model_dump() for f in template.fields], ensure_ascii=False, indent=2))
    return "\n".join(parts)


def build_prompt(quant, has_images: bool, selected_slices=None, template: ComposedTemplate | None = None) -> str:
    payload = quant.model_dump(exclude={"key_slices", "disclaimer"})
    payload["labels"] = [
        {k: v for k, v in label.items() if k != "bbox_vox"}
        for label in payload.get("labels", [])
    ]
    sent = quant.key_slices if selected_slices is None else selected_slices
    payload["key_slices"] = [s.model_dump() for s in sent]
    prefix = (
        f"本次报告模板：{template.ref.name}（版本 {template.ref.version}）。\n"
        if template is not None else ""
    )
    return (
        prefix
        + "以下是 3D 分割模型的定量结果（仅供研究演示）：\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
        + "\n"
        + (
            "随附切片叠加图，顺序与上述 key_slices 列表一致，请结合图形核对分割区域位置。\n"
            if has_images else "本次未提供图像。\n"
        )
        + "请按系统要求输出 JSON 草稿。"
    )


def parse_json_response(raw: str) -> dict:
    """Extract the first JSON object from a model response."""
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("模型未返回 JSON 对象")
    return json.loads(raw[start : end + 1])


def parse_sections(raw: str, fields: list[TemplateField]) -> list[ReportSection]:
    """Validate model output against the template field schema."""
    data = parse_json_response(raw)
    if not isinstance(data, dict):
        raise ValueError("模型返回的 JSON 顶层需为对象")
    sections: list[ReportSection] = []
    for field in fields:
        value = data.get(field.key)
        if isinstance(value, list):
            content = "\n".join(str(x) for x in value).strip()
        elif value is None:
            content = ""
        else:
            content = str(value).strip()
        if field.required and not content:
            raise ValueError(f"模板必填字段缺失: {field.title}({field.key})")
        sections.append(ReportSection(
            key=field.key, title=field.title, content=content,
            required=field.required, hint=field.hint,
        ))
    return sections


def legacy_fields(sections: list[ReportSection]) -> dict[str, Any]:
    """Map canonical template keys back to the legacy ReportResult fields."""
    by_key = {s.key: s.content for s in sections}
    return {
        "findings": [line for line in by_key.get("findings", "").splitlines() if line.strip()],
        "impression": by_key.get("diagnosis") or by_key.get("impression", ""),
        "recommendation": by_key.get("recommendation", ""),
        "uncertainty": by_key.get("uncertainty", ""),
    }
