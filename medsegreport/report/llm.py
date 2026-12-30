"""OpenAI-compatible HTTP client supporting text + image_url content parts."""
from __future__ import annotations

import base64
import time
import uuid
from typing import Any

import httpx

from ..logging_conf import get_logger
from .prompt import SYSTEM_PROMPT

log = get_logger("report.llm")


class LLMError(RuntimeError):
    pass


class OpenAICompatClient:
    def __init__(self, cfg: dict[str, Any]):
        self.base_url = str(cfg.get("base_url", "")).rstrip("/")
        self.api_key = str(cfg.get("api_key", ""))
        self.model = str(cfg.get("model", ""))
        self.timeout = float(cfg.get("timeout", 60))
        self.send_images = bool(cfg.get("send_images", True))
        self.thinking = str(cfg.get("thinking", "auto")).strip().lower()
        self.max_attempts = max(1, min(3, int(cfg.get("max_attempts", 2))))
        if not self.base_url or not self.model:
            raise LLMError("大模型未配置 base_url 或 model")

    def chat(self, prompt: str, images: list[bytes] | None = None, system_prompt: str | None = None) -> str:
        parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        sent_images = (images or []) if self.send_images else []
        for blob in sent_images:
            uri = "data:image/png;base64," + base64.b64encode(blob).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": uri}})
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT if system_prompt is None else system_prompt},
                {"role": "user", "content": parts},
            ],
            "temperature": 0.2,
        }
        if self.thinking in ("enabled", "disabled"):
            payload["thinking"] = {"type": self.thinking}
        url = self.base_url if self.base_url.endswith("/chat/completions") else self.base_url + "/chat/completions"
        req_id = uuid.uuid4().hex[:8]
        image_bytes = sum(len(b) for b in sent_images)
        log.info(
            "LLM 请求开始 req=%s url=%s model=%s thinking=%s images=%d image_bytes=%d "
            "timeout=%.0fs max_attempts=%d api_key=%s",
            req_id, url, self.model, self.thinking, len(sent_images), image_bytes,
            self.timeout, self.max_attempts, "已配置" if self.api_key else "未配置",
        )
        for attempt in range(1, self.max_attempts + 1):
            t0 = time.monotonic()
            try:
                data = self._post(url, payload, headers)
                content = data["choices"][0]["message"]["content"]
                if not content:
                    raise LLMError("模型返回内容为空")
                elapsed = time.monotonic() - t0
                log.info("LLM 请求成功 req=%s attempt=%d status=200 chars=%d elapsed=%.2fs",
                         req_id, attempt, len(str(content)), elapsed)
                return str(content)
            except httpx.TransportError as exc:
                elapsed = time.monotonic() - t0
                log.warning(
                    "LLM 传输异常 req=%s attempt=%d/%d type=%s detail=%s elapsed=%.2fs",
                    req_id, attempt, self.max_attempts, type(exc).__name__,
                    self._sanitize(str(exc)), elapsed, exc_info=(attempt == self.max_attempts),
                )
                if attempt < self.max_attempts:
                    time.sleep(0.5 * attempt)
                    continue
                raise LLMError(self._sanitize(
                    f"大模型调用失败（{type(exc).__name__}，已尝试 {attempt} 次）: {exc}"
                )) from exc
            except LLMError as exc:
                detail = self._sanitize(str(exc))
                log.error("LLM 调用失败 req=%s attempt=%d detail=%s",
                          req_id, attempt, detail, exc_info=True)
                raise LLMError(detail) from exc
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
                log.error("LLM 响应解析失败 req=%s attempt=%d type=%s detail=%s",
                          req_id, attempt, type(exc).__name__, self._sanitize(str(exc)), exc_info=True)
                raise LLMError(self._sanitize(f"大模型调用失败: {exc}")) from exc
        raise LLMError("大模型调用失败")  # pragma: no cover

    def _post(self, url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, json=payload, headers=headers)
            if resp.status_code >= 400:
                raise LLMError(self._sanitize(f"HTTP {resp.status_code}: {resp.text[:500]}"))
            return resp.json()

    def _sanitize(self, message: str) -> str:
        if self.api_key:
            return message.replace(self.api_key, "***")
        return message
