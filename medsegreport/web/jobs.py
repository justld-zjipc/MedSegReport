"""Shared background job runner: single GPU/CPU locks + in-memory job registry.

Both the user page (infer) and the training page (train/validate/prepare)
submit work through this module, so every page renders jobs the same way.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable

from fastapi import HTTPException

from ..contracts import utc_now
from ..logging_conf import get_logger
from ..storage import new_run_id

log = get_logger("web.jobs")

_gpu_lock = threading.Lock()
_cpu_lock = threading.Lock()
_jobs: dict[str, dict] = {}


def get_job(job_id: str) -> dict:
    if job_id not in _jobs:
        raise HTTPException(404, "未知任务")
    return _jobs[job_id]


def _submit(task: str, fn: Callable, gpu: bool, run_id: str | None, args: tuple, kwargs: dict) -> dict:
    lock = _gpu_lock if gpu else _cpu_lock
    busy = "已有 GPU 任务在执行，请稍候" if gpu else "已有数据集处理任务在执行，请稍候"
    if not lock.acquire(blocking=False):
        raise HTTPException(429, busy)
    job_id = run_id or new_run_id(task)
    _jobs[job_id] = {
        "job": job_id, "run_id": job_id, "task": task, "status": "running",
        "started_at": utc_now(),
    }
    log.info("任务提交 job=%s task=%s", job_id, task)

    def worker():
        t0 = time.monotonic()
        try:
            result = fn(*args, **kwargs)
            _jobs[job_id].update(status="done", result=result)
            log.info("任务完成 job=%s task=%s elapsed=%.2fs", job_id, task, time.monotonic() - t0)
        except Exception as exc:
            _jobs[job_id].update(status="failed", error=str(exc))
            log.exception("任务失败 job=%s task=%s elapsed=%.2fs error=%s",
                          job_id, task, time.monotonic() - t0, exc)
        finally:
            lock.release()

    threading.Thread(target=worker, daemon=True).start()
    return _jobs[job_id]


def submit_gpu(task: str, fn: Callable, *args, run_id: str | None = None, **kwargs) -> dict:
    """Submit a GPU-bound job; only one runs at a time."""
    return _submit(task, fn, True, run_id, args, kwargs)


def submit_cpu(task: str, fn: Callable, *args, run_id: str | None = None, **kwargs) -> dict:
    """Submit a CPU/IO job (e.g. dataset import); runs independently of GPU jobs."""
    return _submit(task, fn, False, run_id, args, kwargs)
