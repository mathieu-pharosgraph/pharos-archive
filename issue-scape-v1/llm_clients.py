# src/llm_clients.py
from __future__ import annotations

import os
import typing as t
from dotenv import load_dotenv, find_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from openai import OpenAI  # used for BOTH OpenAI and DeepSeek (OpenAI-compatible)

REQUEST_TIMEOUT = int(os.getenv("LLM_REQUEST_TIMEOUT", "60"))  # seconds per LLM call

# ---------- env loading ----------
# Try explicit path first; fall back to nearest .env
ENV_PATH = os.getenv("SECRETS_PATH", "src/secret.env")
_ = load_dotenv(ENV_PATH) or load_dotenv(find_dotenv(usecwd=True))

# ---------- typed errors your runner expects ----------
class BadRequest(Exception):
    def __init__(self, message: str, detail: t.Any = None):
        super().__init__(message)
        self.detail = detail

class RateLimited(Exception):
    pass

class TransientLLMError(Exception):
    pass


# ---------- clients ----------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

# Construct clients only if keys are present (clearer errors later)
openai_client: OpenAI | None = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None
deepseek_client: OpenAI | None = (
    OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")
    if DEEPSEEK_API_KEY else None
)

if not OPENAI_API_KEY and not DEEPSEEK_API_KEY:
    raise RuntimeError(
        f"Neither OPENAI_API_KEY nor DEEPSEEK_API_KEY found. "
        f"Tried '{ENV_PATH}' and nearest .env"
    )


# ---------- common error classifier ----------
def _classify_http_exc(e: Exception):
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    body   = getattr(e, "body", None)        or getattr(getattr(e, "response", None), "body", None)
    try:
        s = int(status) if status is not None else None
    except Exception:
        s = None

    if s == 404:
        raise BadRequest("model_not_found", detail=body)
    if s == 400:
        raise BadRequest(str(e), detail=body)
    if s == 429:
        raise RateLimited(str(e))
    if s is not None and 500 <= s < 600:
        raise TransientLLMError(str(e))
    raise e


# ---------- OpenAI (GPT-5) ----------
@retry(
    wait=wait_exponential(min=1, max=10),
    stop=stop_after_attempt(4),
    retry=retry_if_exception_type((RateLimited, TransientLLMError)),
    reraise=True,
)
def call_openai(
    prompt: str,
    model: str = "gpt-5",
    system_prompt: str = "You are a neutral elections analyst.",
    temperature: float | None = None,   # many GPT-5 tiers only allow default; we omit if None
    max_tokens: int = 800,              # GPT-5 uses max_completion_tokens
) -> str:
    if openai_client is None:
        raise BadRequest("openai_not_configured", detail="Missing OPENAI_API_KEY")

    try:
        kwargs = dict(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": prompt},
            ],
            max_completion_tokens=max_tokens,
        )
        if temperature is not None:
            kwargs["temperature"] = temperature

        resp = openai_client.chat.completions.create(
            timeout=REQUEST_TIMEOUT,
            **kwargs,
        )
        choice = resp.choices[0]
        text = (getattr(choice, "message", None).content or "").strip()

        if text:
            return text

        # Empty output → likely safety/filtering; surface a handled error
        raise BadRequest("empty_output", detail={
            "finish_reason": getattr(choice, "finish_reason", None),
            "model": getattr(resp, "model", None),
            "id": getattr(resp, "id", None),
        })

    except Exception as e:
        # Some GPT-5 tiers reject temperature entirely — retry once without it
        body = (getattr(e, "body", None) or getattr(getattr(e, "response", None), "body", None) or "")
        body_s = str(body)
        if ("temperature" in body_s and "Unsupported" in body_s) or ("param" in body_s and "temperature" in body_s):
            resp = openai_client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": prompt},
                ],
                max_completion_tokens=max_tokens,
                timeout=REQUEST_TIMEOUT,
            )
            choice = resp.choices[0]
            text = (getattr(choice, "message", None).content or "").strip()
            if text:
                return text
            raise BadRequest("empty_output", detail={"finish_reason": getattr(choice, "finish_reason", None)})

        _classify_http_exc(e)


# ---------- DeepSeek ----------
@retry(
    wait=wait_exponential(min=1, max=10),
    stop=stop_after_attempt(4),
    retry=retry_if_exception_type((RateLimited, TransientLLMError)),
    reraise=True,
)
def call_deepseek(
    prompt: str,
    model: str = "deepseek-chat",       # or "deepseek-reasoner"
    system_prompt: str = "You are a neutral elections analyst.",
    temperature: float | None = 0.7,    # DeepSeek supports temperature
    max_tokens: int = 800,              # DeepSeek expects max_tokens
) -> str:
    if deepseek_client is None:
        raise BadRequest("deepseek_not_configured", detail="Missing DEEPSEEK_API_KEY")

    try:
        kwargs = dict(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": prompt},
            ],
            max_tokens=max_tokens,
        )
        if temperature is not None:
            kwargs["temperature"] = float(temperature)

        resp = deepseek_client.chat.completions.create(
            timeout=REQUEST_TIMEOUT,
            **kwargs,
        )
        ch = resp.choices[0]

        # Primary content
        text = (getattr(ch.message, "content", None) or "").strip()

        # For reasoner models, sometimes there is 'reasoning_content'
        if not text:
            rc = getattr(ch.message, "reasoning_content", None)
            if rc:
                text = str(rc).strip()

        if text:
            return text

        raise BadRequest("empty_output", detail={
            "finish_reason": getattr(ch, "finish_reason", None),
            "model": getattr(resp, "model", None),
            "id": getattr(resp, "id", None),
        })

    except Exception as e:
        _classify_http_exc(e)


# ---------- router ----------
def generate_response(
    prompt: str,
    provider: str = "openai",
    model: str = "gpt-5",
    system_prompt: str = "You are a neutral elections analyst.",
    temperature: float | None = None,
    max_tokens: int = 800,
) -> str:
    if provider == "openai":
        return call_openai(
            prompt=prompt,
            model=model,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    if provider == "deepseek":
        return call_deepseek(
            prompt=prompt,
            model=model,
            system_prompt=system_prompt,
            temperature=temperature if temperature is not None else 0.7,
            max_tokens=max_tokens,
        )

    raise BadRequest(f"Unsupported provider: {provider}")
