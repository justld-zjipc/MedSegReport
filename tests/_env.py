"""Test helpers: keep tests independent of the local private LLM config."""
from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def isolated_user_config():
    old = os.environ.get("MEDSEGREPORT_USER_CONFIG")
    old_log = os.environ.get("MEDSEGREPORT_LOG_FILE")
    from medsegreport.logging_conf import configure_logging, reset_logging

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "llm.json"
        os.environ["MEDSEGREPORT_USER_CONFIG"] = str(path)
        os.environ["MEDSEGREPORT_LOG_FILE"] = str(Path(tmp) / "logs" / "test.log")
        reset_logging()
        configure_logging()
        try:
            yield path
        finally:
            reset_logging()
            if old is None:
                os.environ.pop("MEDSEGREPORT_USER_CONFIG", None)
            else:
                os.environ["MEDSEGREPORT_USER_CONFIG"] = old
            if old_log is None:
                os.environ.pop("MEDSEGREPORT_LOG_FILE", None)
            else:
                os.environ["MEDSEGREPORT_LOG_FILE"] = old_log
