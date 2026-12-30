"""Department + exam report template storage, validation and composition.

Built-in templates live under ``configs/templates/`` (read-only); user/hospital
templates live in a private user directory (0700/0600), following the same
file-as-state and credential-isolation conventions as ``config.py``.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ..contracts import ReportTemplateRef
from ..logging_conf import get_logger
from ..storage import write_json_atomic

log = get_logger("report.templates")

KINDS = ("departments", "exams")
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
FIELD_KEY_RE = re.compile(r"^[A-Za-z0-9_]{1,40}$")
DEPARTMENT_TEXT = ("role", "disease_scope", "terminology", "style", "constraints")
EXAM_TEXT = ("scope",)
DEFAULT_DEPARTMENT = "general"
DEFAULT_EXAM = "general_segmentation"
MAX_FIELDS = 20

# 专科科室只允许与配套检查类型组合；通用科室/通用检查类型可与任意一方组合。
DEPT_EXAM_COMPAT: dict[str, set[str]] = {
    "cardiac": {"cardiac_mri"},
    "colon": {"colon_ct"},
    "neuro": {"hippocampus_mri"},
    "pancreas": {"pancreas_ct"},
    "prostate": {"prostate_mri"},
    "spleen": {"spleen_ct"},
}


class TemplateField(BaseModel):
    key: str
    title: str
    required: bool = False
    hint: str = ""


class ComposedTemplate(BaseModel):
    department: dict[str, Any]
    exam: dict[str, Any]
    fields: list[TemplateField]
    ref: ReportTemplateRef


def builtin_root() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "templates"


def user_root() -> Path:
    raw = os.environ.get("MEDSEGREPORT_USER_TEMPLATES")
    if raw:
        p = Path(raw).expanduser()
        return p if p.is_absolute() else Path(__file__).resolve().parents[2] / p
    return Path.home() / ".config" / "medsegreport" / "templates"


def _check_kind(kind: str) -> str:
    if kind not in KINDS:
        raise ValueError(f"模板类型仅支持: {', '.join(KINDS)}")
    return kind


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("读取模板失败 path=%s error=%s", path, exc)
        return None
    return data if isinstance(data, dict) else None


def load_templates(kind: str) -> list[dict[str, Any]]:
    """Load built-in templates plus user overrides/additions (user wins on id)."""
    _check_kind(kind)
    out: list[dict[str, Any]] = []
    for path in sorted((builtin_root() / kind).glob("*.json")):
        data = _read_json(path)
        if data and data.get("id"):
            out.append({**data, "builtin": True})
    user_ids: set[str] = set()
    for path in sorted((user_root() / kind).glob("*.json")):
        data = _read_json(path)
        if data and data.get("id"):
            user_ids.add(str(data["id"]))
            out.append({**data, "builtin": False})
    return [item for item in out if not (item["builtin"] and item["id"] in user_ids)]


def get_template(kind: str, template_id: str) -> dict[str, Any] | None:
    for item in load_templates(kind):
        if item.get("id") == template_id:
            return item
    return None


def validate_template(kind: str, payload: Any) -> dict[str, Any]:
    """Whitelist and validate one template; raises ValueError on bad input."""
    _check_kind(kind)
    if not isinstance(payload, dict):
        raise ValueError("模板内容需为 JSON 对象")
    template_id = str(payload.get("id", "")).strip()
    if not ID_RE.match(template_id):
        raise ValueError("模板 id 仅支持字母、数字、_、-，长度 1~64")
    name = str(payload.get("name", "")).strip()
    if not name:
        raise ValueError("模板名称不能为空")
    version = str(payload.get("version") or "1.0").strip()
    if not version or len(version) > 32:
        raise ValueError("模板版本长度需为 1~32")
    cleaned: dict[str, Any] = {"id": template_id, "name": name, "version": version}
    if kind == "departments":
        for key in DEPARTMENT_TEXT:
            cleaned[key] = str(payload.get(key) or "").strip()
    else:
        cleaned["scope"] = str(payload.get("scope") or "").strip()
        fields = payload.get("fields")
        if not isinstance(fields, list) or not fields:
            raise ValueError("检查类型模板至少需要一个输出字段")
        if len(fields) > MAX_FIELDS:
            raise ValueError(f"输出字段最多 {MAX_FIELDS} 个")
        seen: set[str] = set()
        cleaned_fields = []
        for item in fields:
            if not isinstance(item, dict):
                raise ValueError("字段定义需为 JSON 对象")
            key = str(item.get("key", "")).strip()
            if not FIELD_KEY_RE.match(key):
                raise ValueError(f"字段 key 仅支持字母、数字、_，长度 1~40: {key}")
            if key in seen:
                raise ValueError(f"字段 key 重复: {key}")
            seen.add(key)
            title = str(item.get("title", "")).strip()
            if not title:
                raise ValueError(f"字段标题不能为空: {key}")
            cleaned_fields.append({
                "key": key,
                "title": title,
                "required": bool(item.get("required", False)),
                "hint": str(item.get("hint") or "").strip(),
            })
        cleaned["fields"] = cleaned_fields
    return cleaned


def save_template(kind: str, payload: Any) -> dict[str, Any]:
    """Persist a user/hospital template; built-in ids are read-only."""
    cleaned = validate_template(kind, payload)
    existing = get_template(kind, cleaned["id"])
    if existing and existing.get("builtin"):
        raise ValueError(f"内置模板 {cleaned['id']} 只读，请使用新的 id 另存")
    root = user_root() / _check_kind(kind)
    root.mkdir(parents=True, exist_ok=True)
    os.chmod(user_root(), 0o700)
    path = root / f"{cleaned['id']}.json"
    write_json_atomic(path, cleaned)
    os.chmod(path, 0o600)
    log.info("模板已保存 kind=%s id=%s version=%s", kind, cleaned["id"], cleaned["version"])
    return cleaned


def delete_template(kind: str, template_id: str) -> bool:
    """Delete a user template; returns False if absent, raises on built-in."""
    _check_kind(kind)
    existing = get_template(kind, template_id)
    if existing and existing.get("builtin"):
        raise ValueError(f"内置模板 {template_id} 只读，不可删除")
    path = user_root() / kind / f"{template_id}.json"
    if not path.is_file():
        return False
    path.unlink()
    log.info("模板已删除 kind=%s id=%s", kind, template_id)
    return True


def compose_template(department_id: str, exam_id: str) -> ComposedTemplate:
    """Combine one department style and one exam field schema."""
    dept = get_template("departments", department_id)
    exam = get_template("exams", exam_id)
    missing = []
    if dept is None:
        missing.append(f"科室模板 {department_id}")
    if exam is None:
        missing.append(f"检查类型模板 {exam_id}")
    if missing:
        raise ValueError("未找到" + "、".join(missing))
    dept_id, exam_id = str(dept["id"]), str(exam["id"])
    allowed = DEPT_EXAM_COMPAT.get(dept_id)
    if allowed is not None and exam_id != DEFAULT_EXAM and exam_id not in allowed:
        raise ValueError(
            f"科室模板 {dept_id} 与检查类型模板 {exam_id} 不匹配，"
            f"请选择配套检查类型（{', '.join(sorted(allowed))}）或通用检查类型 {DEFAULT_EXAM}"
        )
    return ComposedTemplate(
        department=dept,
        exam=exam,
        fields=[TemplateField(**f) for f in exam["fields"]],
        ref=ReportTemplateRef(
            name=f"{dept['name']} · {exam['name']}",
            department_id=str(dept["id"]),
            department_name=str(dept["name"]),
            exam_id=str(exam["id"]),
            exam_name=str(exam["name"]),
            version=f"{dept['version']}/{exam['version']}",
        ),
    )


def default_template() -> ComposedTemplate:
    return compose_template(DEFAULT_DEPARTMENT, DEFAULT_EXAM)


def resolve_template(spec: str | None) -> ComposedTemplate:
    """Parse CLI ``--template <department_id>:<exam_id>`` (default when omitted)."""
    if not spec:
        return default_template()
    parts = spec.split(":", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError("--template 格式为 <科室ID>:<检查类型ID>，例如 neuro:hippocampus_mri")
    return compose_template(parts[0].strip(), parts[1].strip())


def catalog() -> dict[str, Any]:
    return {
        "departments": load_templates("departments"),
        "exams": load_templates("exams"),
        "default": {"department_id": DEFAULT_DEPARTMENT, "exam_id": DEFAULT_EXAM},
        "user_template_dir": str(user_root()),
    }


def export_template(kind: str, template_id: str) -> dict[str, Any]:
    data = get_template(kind, template_id)
    if data is None:
        raise KeyError(template_id)
    return {"kind": _check_kind(kind), "template": {k: v for k, v in data.items() if k != "builtin"}}


def import_template(payload: Any) -> dict[str, Any]:
    """Import a template bundle produced by ``export_template``."""
    if not isinstance(payload, dict) or "kind" not in payload or "template" not in payload:
        raise ValueError("导入内容需为 {\"kind\": ..., \"template\": {...}}")
    return save_template(payload["kind"], payload["template"])
