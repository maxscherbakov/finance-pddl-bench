"""OpenRouter/OpenAI helpers used by the LLM evaluation notebook.

The notebook owns the client instance and run settings; these helpers only
build the request, retry it and normalise the usage payload.
"""

from __future__ import annotations

import random
import time
from typing import Any

from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)

__all__ = [
    "NON_REASONING_TAGS",
    "get_field",
    "to_float",
    "usage_to_dict",
    "get_llm_response",
    "call_with_retries",
]

NON_REASONING_TAGS = (
    "gpt-4.1",
    "gpt-4o",
    "llama-4-scout",
    "llama-3",
)



def get_field(obj: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        value = getattr(obj, name, None)
        if value is not None:
            return value
    return default


def to_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def usage_to_dict(usage: Any) -> dict[str, Any]:
    if usage is None:
        return {}
    if isinstance(usage, dict):
        raw = dict(usage)
    elif hasattr(usage, "model_dump"):
        raw = usage.model_dump()
    elif hasattr(usage, "to_dict"):
        raw = usage.to_dict()
    else:
        raw = {}
        for name in (
            "prompt_tokens", "completion_tokens", "total_tokens", "cost",
            "completion_tokens_details", "prompt_tokens_details",
        ):
            value = getattr(usage, name, None)
            if value is not None:
                raw[name] = value

    completion_details = raw.get("completion_tokens_details") or {}
    prompt_details = raw.get("prompt_tokens_details") or {}
    if not isinstance(completion_details, dict) and hasattr(completion_details, "model_dump"):
        completion_details = completion_details.model_dump()
    if not isinstance(prompt_details, dict) and hasattr(prompt_details, "model_dump"):
        prompt_details = prompt_details.model_dump()

    return {
        "input_tokens": int(raw.get("prompt_tokens") or 0),
        "output_tokens": int(raw.get("completion_tokens") or 0),
        "total_tokens": int(raw.get("total_tokens") or 0),
        "reasoning_tokens": int(completion_details.get("reasoning_tokens") or 0),
        "cache_read_tokens": int(prompt_details.get("cached_tokens") or 0),
        "cache_write_tokens": int(prompt_details.get("cache_write_tokens") or 0),
        "api_cost_usd": to_float(raw.get("cost")),
    }



def get_llm_response(prompt: str, model_name: str, client: Any, model_params: dict[str, dict[str, Any]], max_tokens: int | None):
    if client is None:
        raise RuntimeError("OpenRouter client is not configured (placeholder API key)")

    cfg = model_params.get(model_name, {})

    extra_body: dict[str, Any] = {
        "usage": {"include": True},
    }
    if "reasoning" in cfg:
        extra_body["reasoning"] = cfg["reasoning"]

    kwargs: dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "extra_body": extra_body,
    }

    if "temperature" in cfg:
        kwargs["temperature"] = cfg["temperature"]
    if "top_p" in cfg:
        kwargs["top_p"] = cfg["top_p"]
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    return client.chat.completions.create(**kwargs)


def call_with_retries(
    prompt: str,
    model_name: str,
    client: Any,
    *,
    max_retries: int = 3,
    model_params: dict[str, dict[str, Any]],
    max_tokens: int | None = None
):
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        started = time.perf_counter()
        try:
            response = get_llm_response(
                prompt,
                model_name,
                client,
                model_params,
                max_tokens,
            )
            return response, time.perf_counter() - started
        except Exception as exc:  # noqa: BLE001 - the notebook records any API error
            last_error = exc
            if attempt >= max_retries:
                break
            wait = 2 ** attempt
            print(f"  ! {model_name}: attempt {attempt}/{max_retries} failed: {exc}")
            print(f"    retry in {wait}s")
            time.sleep(wait)
    assert last_error is not None
    raise last_error

