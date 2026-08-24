"""OpenAI-compatible relay client with retry and reasoning-field support."""

from __future__ import annotations

import time
from typing import Any

from openai import OpenAI


class RelayClient:
    """Small client wrapper shared by inference and judge evaluation."""

    def __init__(self, settings: dict[str, Any]):
        self.model = settings.get("model_name") or settings.get("eval_model")
        self.max_retries = int(settings.get("max_retries", 3))
        self.timeout = float(settings.get("timeout", 600))
        self.client = OpenAI(
            api_key=str(settings["api_key"]),
            base_url=str(settings["base_url"]),
            timeout=self.timeout,
        )

    def request(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        stream: bool = False,
        thinking_enabled: bool = False,
        presence_penalty: float | None = None,
        json_object: bool = False,
    ) -> dict[str, Any] | None:
        """Call the relay and normalize streamed and non-streamed responses."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": stream,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if presence_penalty is not None:
            payload["presence_penalty"] = presence_penalty
        if thinking_enabled:
            payload["extra_body"] = {"thinking": {"type": "enabled"}}
        if json_object:
            payload["response_format"] = {"type": "json_object"}
        if stream:
            payload["stream_options"] = {"include_usage": True}

        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(**payload)
                if not stream:
                    return response.model_dump() if hasattr(response, "model_dump") else response
                return self._collect_stream(response)
            except Exception as exc:
                if attempt + 1 >= self.max_retries:
                    print(f"Relay request failed after {self.max_retries} attempts: {exc}")
                    return None
                time.sleep(min(2.0**attempt, 8.0))
        return None

    @staticmethod
    def _collect_stream(stream: Any) -> dict[str, Any]:
        answer = ""
        thinking = ""
        usage: dict[str, Any] = {}
        for chunk in stream:
            raw = chunk.model_dump() if hasattr(chunk, "model_dump") else chunk
            if raw.get("usage"):
                usage = raw["usage"]
            choices = raw.get("choices", [])
            if not choices:
                continue
            delta = choices[0].get("delta", {})
            answer += str(delta.get("content") or "")
            for key in ("reasoning_content", "thinking", "reasoning"):
                value = delta.get(key)
                if value:
                    thinking += str(value)
                    break
        return {
            "choices": [{"message": {"content": answer, "reasoning_content": thinking}}],
            "usage": usage,
        }
