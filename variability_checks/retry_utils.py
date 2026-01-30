from __future__ import annotations
# retry_utils.py
import random, time
import openai
from typing import Callable, Any, Dict

RETRIABLE = (
    openai.RateLimitError,         # 429s + quota
    openai.APITimeoutError,        # timeouts
    openai.APIConnectionError,     # network hiccups
    openai.APIStatusError,         # 5xx & some 4xx
)

def sleep_for(attempt: int, retry_after_header: str | None) -> float:
    if retry_after_header:
        try:
            return float(retry_after_header)
        except Exception:
            pass
    # exponential backoff with jitter
    base = min(120.0, 2 ** attempt)     # cap
    return base + random.uniform(0, 0.5)

def with_retries(
    fn: Callable[..., Any],
    max_attempts: int = 7,
    **kwargs,
) -> Any:
    last_err = None
    for attempt in range(max_attempts):
        try:
            return fn(**kwargs)
        except RETRIABLE as e:
            last_err = e
            # honor Retry-After when available
            retry_after = None
            try:
                retry_after = getattr(e, "response", None) and e.response.headers.get("retry-after")
            except Exception:
                pass
            delay = sleep_for(attempt, retry_after)
            if attempt == max_attempts - 1:
                break
            time.sleep(delay)
    raise last_err
