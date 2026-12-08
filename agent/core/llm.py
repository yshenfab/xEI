from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


class LLMError(RuntimeError):
    pass


MAX_REQUEST_ATTEMPTS = 3
RETRY_BACKOFF_S = 0.75


@dataclass
class DeepSeekClient:
    api_key: str | None
    base_url: str
    model: str
    timeout_s: int = 60

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def chat_json(self, *, system: str, user: dict[str, Any], temperature: float = 0.1) -> str:
        if not self.api_key:
            raise LLMError("DEEPSEEK_API_KEY is not set")

        body = {
            "model": self.model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
            ],
        }
        payload: dict[str, Any] | None = None
        transient_errors: list[str] = []
        for attempt in range(MAX_REQUEST_ATTEMPTS):
            request = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                if attempt < MAX_REQUEST_ATTEMPTS - 1 and (exc.code in {408, 429} or exc.code >= 500):
                    transient_errors.append(f"DeepSeek HTTP {exc.code}: {detail}")
                    time.sleep(RETRY_BACKOFF_S * (attempt + 1))
                    continue
                raise LLMError(f"DeepSeek HTTP {exc.code}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError, http.client.IncompleteRead, json.JSONDecodeError) as exc:
                if attempt < MAX_REQUEST_ATTEMPTS - 1:
                    transient_errors.append(str(exc))
                    time.sleep(RETRY_BACKOFF_S * (attempt + 1))
                    continue
                detail = "; after retries: " + " | ".join(transient_errors) if transient_errors else ""
                raise LLMError(f"DeepSeek request failed: {exc}{detail}") from exc
        if payload is None:
            raise LLMError("DeepSeek request failed without a response payload")

        try:
            return payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected DeepSeek response: {payload}") from exc
