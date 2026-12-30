"""Configuration loading: YAML defaults < private user config < environment overrides."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml

from .logging_conf import get_logger

log = get_logger("config")

ROOT = Path(__file__).resolve().parents[1]
DISCLAIMER = "AI 生成草稿，仅供科研与教学参考，需由临床医师复核，禁止直接用于诊疗决策。"

# 用户在大模型配置中可持久化的字段（不含 config_source 等运行时元信息）
LLM_FIELDS = ("enabled", "base_url", "api_key", "model", "timeout", "max_slices", "send_images", "thinking")
LLM_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "base_url": "https://api.deepseek.com",
    "api_key": "",
    "model": "deepseek-flash",
    "timeout": 60,
    "max_slices": 3,
    "send_images": True,
    "thinking": "disabled",
}
LLM_ENV_KEYS = {
    "enabled": "MEDSEGREPORT_LLM_ENABLED",
    "base_url": "MEDSEGREPORT_LLM_BASE_URL",
    "model": "MEDSEGREPORT_LLM_MODEL",
    "timeout": "MEDSEGREPORT_LLM_TIMEOUT",
    "max_slices": "MEDSEGREPORT_LLM_MAX_SLICES",
    "send_images": "MEDSEGREPORT_LLM_SEND_IMAGES",
    "thinking": "MEDSEGREPORT_LLM_THINKING",
}
THINKING_CHOICES = ("auto", "enabled", "disabled")


def user_config_path() -> Path:
    """私有大模型配置文件路径；默认位于用户主目录，远离项目 git 仓库。"""
    raw = os.environ.get("MEDSEGREPORT_USER_CONFIG")
    if raw:
        p = Path(raw).expanduser()
        return p if p.is_absolute() else ROOT / p
    return Path.home() / ".config" / "medsegreport" / "llm.json"


def _load_dotenv() -> None:
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def load_user_config() -> dict[str, Any]:
    path = user_config_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("读取本地大模型配置失败 path=%s error=%s", path, exc)
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if k in LLM_FIELDS}


def validate_llm_patch(patch: dict[str, Any], *, allow_api_key: bool = True) -> dict[str, Any]:
    """校验并规范化用户配置片段；api_key 为 None 表示保持原值，空串表示清除。"""
    out: dict[str, Any] = {}
    for key, value in patch.items():
        if key not in LLM_FIELDS:
            continue
        if key == "api_key" and not allow_api_key:
            continue
        if value is None:
            if key == "api_key":
                out[key] = None
            continue
        if key in ("enabled", "send_images"):
            out[key] = _coerce_bool(value)
        elif key in ("timeout", "max_slices"):
            num = int(value)
            if key == "timeout" and not (1 <= num <= 600):
                raise ValueError("timeout 需在 1~600 秒之间")
            if key == "max_slices" and not (0 <= num <= 10):
                raise ValueError("max_slices 需在 0~10 之间")
            out[key] = num
        elif key == "thinking":
            text = str(value).strip().lower()
            if text not in THINKING_CHOICES:
                raise ValueError("thinking 仅支持 auto / enabled / disabled")
            out[key] = text
        elif key == "base_url":
            text = str(value).strip().rstrip("/")
            if not (text.startswith("http://") or text.startswith("https://")):
                raise ValueError("base_url 需以 http:// 或 https:// 开头")
            out[key] = text
        elif key == "api_key":
            out[key] = str(value).strip()
        elif key == "model":
            text = str(value).strip()
            if not text:
                raise ValueError("model 不能为空")
            out[key] = text
    return out


def save_user_config(patch: dict[str, Any]) -> dict[str, Any]:
    """合并并原子写入私有配置，目录 0700、文件 0600。"""
    cleaned = validate_llm_patch(patch)
    merged = load_user_config()
    for key, value in cleaned.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    path = user_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    log.info("本地大模型配置已保存 path=%s fields=%s api_key=%s", path, sorted(merged),
             mask_api_key(str(merged.get("api_key", ""))) or "未设置")
    return merged


def clear_user_config() -> None:
    path = user_config_path()
    try:
        path.unlink()
        log.info("本地大模型配置已清除 path=%s", path)
    except FileNotFoundError:
        pass


def mask_api_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "*" * len(key)
    return key[:6] + "*" * 8 + key[-4:]


def public_llm_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """对外展示的大模型配置，绝不返回明文密钥。"""
    llm = cfg.get("llm", {})
    key = str(llm.get("api_key", ""))
    return {
        "enabled": bool(llm.get("enabled")),
        "base_url": str(llm.get("base_url", "")),
        "model": str(llm.get("model", "")),
        "timeout": int(llm.get("timeout", 60)),
        "max_slices": int(llm.get("max_slices", 3)),
        "send_images": bool(llm.get("send_images", True)),
        "thinking": str(llm.get("thinking", "disabled")),
        "has_api_key": bool(key),
        "api_key_masked": mask_api_key(key),
        "api_key_source": llm.get("api_key_source", "none"),
        "config_source": llm.get("config_source", "default"),
        "user_config_path": str(user_config_path()),
    }


def load_config() -> dict[str, Any]:
    _load_dotenv()
    path = Path(os.environ.get("MEDSEGREPORT_CONFIG", ROOT / "configs" / "default.yaml"))
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg.setdefault("llm", {})
    cfg.setdefault("disclaimer", DISCLAIMER)
    cfg.setdefault("metrics", ["dice", "iou", "hausdorff95"])

    llm = dict(LLM_DEFAULTS)
    llm.update({k: v for k, v in cfg["llm"].items() if k in LLM_FIELDS})
    user_cfg = load_user_config()
    llm.update(user_cfg)

    env_seen = False
    for field, env_name in LLM_ENV_KEYS.items():
        if env_name in os.environ:
            env_seen = True
            raw = os.environ[env_name]
            if field in ("enabled", "send_images"):
                llm[field] = _coerce_bool(raw)
            elif field in ("timeout", "max_slices"):
                llm[field] = int(raw)
            else:
                llm[field] = raw.strip()

    api_key_env = cfg["llm"].get("api_key_env", "MEDSEGREPORT_LLM_API_KEY")
    env_key = os.environ.get(api_key_env, "").strip()
    if env_key:
        llm["api_key"] = env_key
        env_seen = True
    llm["api_key_source"] = "env" if env_key else ("user" if user_cfg.get("api_key") else "none")
    llm["config_source"] = "env" if env_seen else ("user" if user_cfg else "default")
    cfg["llm"] = llm
    log.debug("配置加载完成 llm_enabled=%s base_url=%s model=%s thinking=%s send_images=%s "
              "api_key_source=%s config_source=%s",
              llm["enabled"], llm["base_url"], llm["model"], llm["thinking"],
              llm["send_images"], llm["api_key_source"], llm["config_source"])
    return cfg


def data_dir(cfg: dict[str, Any] | None = None) -> Path:
    cfg = cfg or load_config()
    raw = os.environ.get("MEDSEGREPORT_DATA_DIR", cfg.get("data_dir", "data"))
    p = Path(raw)
    return p if p.is_absolute() else ROOT / p


def runs_dir(cfg: dict[str, Any] | None = None) -> Path:
    cfg = cfg or load_config()
    raw = os.environ.get("MEDSEGREPORT_RUNS_DIR", cfg.get("runs_dir", "runs"))
    p = Path(raw)
    return p if p.is_absolute() else ROOT / p
