"""Minimal Gemini API client using Python's standard library."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


@dataclass
class GeminiResponse:
    text: str
    raw: dict


class GeminiClient:
    """Small REST client for Gemini text generation."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        timeout_seconds: int = 60,
        temperature: float = 0.2,
        max_output_tokens: int = 512,
        max_retries: int = 4,
        retry_sleep_seconds: float = 2.0,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or os.environ.get("VERTEX_API_KEY")
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.max_retries = max_retries
        self.retry_sleep_seconds = retry_sleep_seconds
        if not self.api_key:
            raise RuntimeError("Set GEMINI_API_KEY, GOOGLE_API_KEY, or VERTEX_API_KEY before running the pipeline.")

    def generate(self, prompt: str, system_prompt: str) -> GeminiResponse:
        payload = {
            "systemInstruction": {
                "parts": [{"text": system_prompt}],
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}],
                }
            ],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_output_tokens,
            },
        }

        url = f"{GEMINI_ENDPOINT.format(model=self.model)}?key={self.api_key}"
        request = urllib.request.Request(
            url=url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        raw = self._send_with_retries(request)

        return GeminiResponse(text=_extract_text(raw), raw=raw)

    def _send_with_retries(self, request: urllib.request.Request) -> dict:
        """POST with exponential-backoff retries.

        Retries on rate-limit / server HTTP codes AND on transient connection
        errors (dropped sockets, timeouts). The latter matters during long Garak
        scans: the API occasionally resets a connection, and without retrying it
        an uncaught ConnectionResetError would crash the whole scan.
        """
        retryable_codes = {429, 500, 502, 503, 504}
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                last_error = RuntimeError(f"Gemini API request failed: HTTP {exc.code}: {body}")
                if exc.code not in retryable_codes or attempt >= self.max_retries:
                    raise last_error from exc
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
                # URLError, ConnectionResetError, socket timeouts, etc. - all
                # treated as transient and retried until we run out of attempts.
                last_error = RuntimeError(f"Gemini API request failed: {exc}")
                if attempt >= self.max_retries:
                    raise last_error from exc

            time.sleep(self.retry_sleep_seconds * (2**attempt))

        raise last_error or RuntimeError("Gemini API request failed.")


def _extract_text(raw: dict) -> str:
    candidates = raw.get("candidates", [])
    if not candidates:
        return ""

    parts = candidates[0].get("content", {}).get("parts", [])
    text_parts = [part.get("text", "") for part in parts if "text" in part]
    return "\n".join(text_parts).strip()
