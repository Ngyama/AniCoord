"""LLM client for comment annotation.

Supports two providers, selected by ``LLM_PROVIDER`` env var:

* ``google``            -> official ``google-genai`` SDK (default, recommended).
* ``openai_compatible`` -> ``openai`` SDK against any OpenAI-compatible endpoint
                           (DeepSeek, OpenRouter, Gemini OpenAI-compat shim, ...).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Optional

from src.annotation.prompt import PROMPT_VERSION, build_prompt
from src.config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_FALLBACK_MODELS,
    LLM_MODEL,
    LLM_PROVIDER,
    LLM_THINKING_BUDGET,
    fix_ssl_cert_env,
)

# Sentinel so callers can distinguish "use config default" from "explicitly None".
_UNSET = object()

logger = logging.getLogger(__name__)

JSON_EXTRACT_RE = re.compile(r"\{[\s\S]*\}", re.MULTILINE)

VALID_QUADRANTS = {
    "internal_analytical",
    "internal_emotional",
    "external_analytical",
    "external_emotional",
    "mixed",
    "unclear",
}

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


def extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = JSON_EXTRACT_RE.search(text)
    if not m:
        raise ValueError(f"No JSON found in response: {text[:200]}")
    return json.loads(m.group(0))


def validate_annotation(data: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in (
        "x", "y", "specificity", "reasoning",
        "emotional_intensity", "identity_score", "confidence",
    ):
        val = data.get(key)
        if val is None:
            raise ValueError(f"Missing field: {key}")
        result[key] = float(val)
    quadrant = data.get("quadrant", "unclear")
    if quadrant not in VALID_QUADRANTS:
        quadrant = "unclear"
    result["quadrant"] = quadrant
    reason = str(data.get("short_reason", "")).strip()
    # Hard cap at 60 chars; trim at last punctuation if possible.
    if len(reason) > 60:
        cut = reason[:60]
        for sep in ("。", "；", "，", "、", " "):
            idx = cut.rfind(sep)
            if idx >= 30:
                cut = cut[:idx]
                break
        reason = cut
    result["short_reason"] = reason
    return result


def _classify_provider(name: Optional[str]) -> str:
    n = (name or "").strip().lower()
    if n in ("google", "gemini", "google_genai"):
        return "google"
    return "openai_compatible"


class LLMClient:
    """Provider-agnostic wrapper. ``annotate(text)`` returns ``(parsed, raw)``."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        thinking_budget: Any = _UNSET,
    ):
        self.api_key = api_key or LLM_API_KEY
        self.base_url = base_url or LLM_BASE_URL
        self.model = model or LLM_MODEL
        self.provider = _classify_provider(provider or LLM_PROVIDER)
        # thinking_budget: _UNSET -> config default; None -> model default; int -> override.
        self.thinking_budget = (
            LLM_THINKING_BUDGET if thinking_budget is _UNSET else thinking_budget
        )
        fallbacks = [m for m in LLM_FALLBACK_MODELS if m != self.model]
        self._models = [self.model] + fallbacks

        if not self.api_key:
            raise ValueError("LLM_API_KEY is not set")
        if not self.model:
            raise ValueError("LLM_MODEL is not set")

        fix_ssl_cert_env()

        if self.provider == "google":
            self._init_google()
        else:
            self._init_openai_compatible()

    # ----- provider init ---------------------------------------------------

    def _init_google(self) -> None:
        try:
            from google import genai  # type: ignore
            from google.genai import types  # type: ignore
        except ImportError as e:
            raise ImportError(
                "google-genai is not installed. Run: pip install google-genai"
            ) from e
        self._genai = genai
        self._genai_types = types
        self._google_client = genai.Client(api_key=self.api_key)
        logger.info("LLM provider=google models=%s", " -> ".join(self._models))

    def _init_openai_compatible(self) -> None:
        from openai import OpenAI  # type: ignore

        kwargs: dict[str, Any] = {"api_key": self.api_key, "max_retries": 0}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        self._openai_client = OpenAI(**kwargs)
        logger.info("LLM provider=openai_compatible model=%s base_url=%s", self.model, self.base_url)

    # ----- public API ------------------------------------------------------

    def annotate(
        self,
        comment_text: str,
        max_retries: int = 4,
    ) -> tuple[dict[str, Any], str]:
        prompt = build_prompt(comment_text)
        last_error: Optional[Exception] = None

        for model_idx, model in enumerate(self._models):
            for attempt in range(max_retries):
                try:
                    if self.provider == "google":
                        raw = self._call_google(prompt, model=model)
                    else:
                        raw = self._call_openai(prompt)
                    parsed = validate_annotation(extract_json(raw))
                    if model != self.model:
                        logger.info("Succeeded with fallback model %s", model)
                    return parsed, raw
                except Exception as e:
                    status = _get_status_code(e)
                    retryable = status in RETRYABLE_STATUS or _is_overload_error(e)
                    last_error = e
                    if not retryable:
                        raise
                    if attempt >= max_retries - 1:
                        break
                    wait = min(60.0, (2 ** attempt) * 2 + random.uniform(0, 1.5))
                    logger.warning(
                        "LLM %s failed (%s), retry in %.1fs [%d/%d]: %s",
                        model, status or type(e).__name__,
                        wait, attempt + 1, max_retries, str(e)[:160],
                    )
                    time.sleep(wait)

            if model_idx < len(self._models) - 1:
                next_model = self._models[model_idx + 1]
                logger.warning(
                    "Model %s overloaded, switching to %s",
                    model, next_model,
                )

        raise last_error or RuntimeError("annotate failed on all models")

    # ----- async public API ------------------------------------------------

    async def annotate_async(
        self,
        comment_text: str,
        max_retries: int = 4,
    ) -> tuple[dict[str, Any], str]:
        """Async annotate (google provider only). Returns ``(parsed, raw)``.

        Non-blocking: uses ``client.aio.models.generate_content`` and
        ``await asyncio.sleep`` for backoff so it can run under asyncio.gather.

        Both transient API errors (5xx/429/overload) and malformed-JSON / schema
        failures are retried. With thinking disabled the model occasionally emits
        invalid JSON; re-generating almost always fixes it, so we retry instead of
        dropping the comment.
        """
        if self.provider != "google":
            raise RuntimeError("annotate_async is only supported for the google provider")
        prompt = build_prompt(comment_text)
        last_error: Optional[Exception] = None

        for model_idx, model in enumerate(self._models):
            for attempt in range(max_retries):
                try:
                    raw = await self._acall_google(prompt, model=model)
                    parsed = validate_annotation(extract_json(raw))
                    if model != self.model:
                        logger.info("Succeeded with fallback model %s", model)
                    return parsed, raw
                except (json.JSONDecodeError, ValueError) as e:
                    # Malformed JSON / missing field: re-generate (short backoff).
                    last_error = e
                    if attempt >= max_retries - 1:
                        break
                    await asyncio.sleep(0.5 + random.uniform(0, 0.5))
                    logger.debug(
                        "Parse retry comment model=%s [%d/%d]: %s",
                        model, attempt + 1, max_retries, str(e)[:120],
                    )
                except Exception as e:
                    status = _get_status_code(e)
                    retryable = status in RETRYABLE_STATUS or _is_overload_error(e)
                    last_error = e
                    if not retryable:
                        raise
                    if attempt >= max_retries - 1:
                        break
                    wait = min(30.0, (2 ** attempt) + random.uniform(0, 1.0))
                    logger.warning(
                        "LLM(async) %s failed (%s), retry in %.1fs [%d/%d]: %s",
                        model, status or type(e).__name__,
                        wait, attempt + 1, max_retries, str(e)[:160],
                    )
                    await asyncio.sleep(wait)

            if model_idx < len(self._models) - 1:
                logger.warning(
                    "Model %s exhausted, switching to %s",
                    model, self._models[model_idx + 1],
                )

        raise last_error or RuntimeError("annotate_async failed on all models")

    # ----- provider calls --------------------------------------------------

    def _google_config(self):
        kwargs: dict[str, Any] = {
            "response_mime_type": "application/json",
            "temperature": 0.2,
        }
        if self.thinking_budget is not None:
            try:
                kwargs["thinking_config"] = self._genai_types.ThinkingConfig(
                    thinking_budget=self.thinking_budget
                )
            except Exception:
                logger.debug("ThinkingConfig unsupported by SDK; ignoring thinking_budget")
        return self._genai_types.GenerateContentConfig(**kwargs)

    @staticmethod
    def _extract_text(response: Any) -> str:
        text = getattr(response, "text", None)
        if text:
            return text
        try:
            cand = response.candidates[0]
            return cand.content.parts[0].text  # type: ignore[attr-defined]
        except Exception as e:
            raise ValueError(f"Empty Gemini response: {response}") from e

    def _call_google(self, prompt: str, model: Optional[str] = None) -> str:
        model = model or self.model
        response = self._google_client.models.generate_content(
            model=model,
            contents=prompt,
            config=self._google_config(),
        )
        return self._extract_text(response)

    async def _acall_google(self, prompt: str, model: Optional[str] = None) -> str:
        model = model or self.model
        response = await self._google_client.aio.models.generate_content(
            model=model,
            contents=prompt,
            config=self._google_config(),
        )
        return self._extract_text(response)

    def _call_openai(self, prompt: str) -> str:
        resp = self._openai_client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        return resp.choices[0].message.content or ""


def _get_status_code(e: Exception) -> Optional[int]:
    for attr in ("status_code", "code", "http_status"):
        val = getattr(e, attr, None)
        if isinstance(val, int):
            return val
    return None


def _is_overload_error(e: Exception) -> bool:
    msg = str(e).lower()
    return any(s in msg for s in (
        "unavailable", "overloaded", "high demand", "rate limit",
        "resource exhausted", "deadline exceeded",
    ))


def get_prompt_version() -> str:
    return PROMPT_VERSION
