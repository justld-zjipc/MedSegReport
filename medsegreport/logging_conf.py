"""Central logging setup: stderr + rotating file under runs/logs/."""
from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOGGER_NAME = "medsegreport"


def _runs_dir() -> Path:
    # 与 config.runs_dir 保持一致，但避免与 config 模块形成循环导入
    raw = os.environ.get("MEDSEGREPORT_RUNS_DIR", "runs")
    p = Path(raw)
    return p if p.is_absolute() else Path(__file__).resolve().parents[1] / p


def log_file_path() -> Path:
    raw = os.environ.get("MEDSEGREPORT_LOG_FILE")
    if raw:
        p = Path(raw).expanduser()
        return p if p.is_absolute() else _runs_dir() / p
    return _runs_dir() / "logs" / "medsegreport.log"


def configure_logging(level: str | None = None) -> logging.Logger:
    """幂等初始化日志；重复调用只更新日志级别，不重复添加 handler。"""
    logger = logging.getLogger(LOGGER_NAME)
    level_name = (level or os.environ.get("MEDSEGREPORT_LOG_LEVEL", "INFO")).upper()
    logger.setLevel(getattr(logging, level_name, logging.INFO))
    logger.propagate = False
    if logger.handlers:
        return logger
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)s [%(name)s] %(message)s", datefmt="%Y-%m-%dT%H:%M:%S%z"
    )
    try:
        path = log_file_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    except OSError:
        pass  # 只读环境下仍保留标准错误输出
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)
    return logger


def reset_logging() -> None:
    """关闭并清空 handler，供测试切换日志文件使用。"""
    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


def get_logger(name: str = "") -> logging.Logger:
    configure_logging()
    return logging.getLogger(f"{LOGGER_NAME}.{name}" if name else LOGGER_NAME)
