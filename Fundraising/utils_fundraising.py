# src/Fundraising/utils_fundraising.py
from typing import Any, Dict, List, Optional
from datetime import datetime, timedelta
import json
import pathlib
from tenacity import retry, wait_exponential_jitter, stop_after_attempt, retry_if_exception_type
from openai import OpenAI, APIError, RateLimitError, APITimeoutError
from pydantic import BaseModel, Field, ValidationError
import re
from typing import Tuple

# --------- I/O helpers ----------
ROOT = pathlib.Path(__file__).resolve().parents[1]  # repo root
FR_PATH = ROOT / "src" / "Fundraising"
DATA = FR_PATH / "data"
DATA.mkdir(parents=True, exist_ok=True)

def dump_json(obj: Any, filename: str):
    (DATA / filename).write_text(json.dumps(obj, indent=2, ensure_ascii=False))

def load_json(filename: str):
    return json.loads((DATA / filename).read_text())

# --------- OpenAI client + retry ----------
def make_client() -> OpenAI:
    # Official Python SDK; Responses API is current. :contentReference[oaicite:1]{index=1}
    return OpenAI()

# Robust retry with exponential backoff + jitter. :contentReference[oaicite:2]{index=2}
def openai_retry():
    return retry(
        retry=retry_if_exception_type((RateLimitError, APITimeoutError, APIError)),
        wait=wait_exponential_jitter(initial=1, max=30),
        stop=stop_after_attempt(6),
        reraise=True,
    )

# --------- Structured outputs with Pydantic ---------
class TopicCandidate(BaseModel):
    title: str = Field(..., description="Short topic name or headline")
    summary: str = Field(..., description="1–2 sentence summary")
    evidence: List[str] = Field(..., description="Bullet evidence, URLs/citations allowed")
    scope: str = Field(..., description="'local', 'national', or 'both'")
    relevance: float = Field(..., ge=0, le=1, description="Relevance 0-1 for this campaign")

class TopicSet(BaseModel):
    generated_at: str
    topics: List[TopicCandidate]

class ActivationScore(BaseModel):
    topic_title: str
    candidate: str
    party: str
    office: str
    state: str
    frames: Dict[str, str]  # {"local": "...", "national": "..."}
    scores: Dict[str, int]  # {"urgency":0-100, "identity":0-100, "emotion":0-100, "fit_local":0-100, "fit_national":0-100}
    activation_score: int   # 0-100
    reasons_to_believe: List[str]

class AffinityMap(BaseModel):
    topic_title: str
    clusters: List[str]   # e.g., ["Wealthy coastal progressives", "In-state union households"]
    sociodemo: Dict[str, str]  # age, income, education, urbanicity
    interests: List[str]  # mapped interests (gardening, EVs, fintech, outdoor, etc.)
    ad_platform_targets: Dict[str, List[str]]  # {"google": [...], "meta": [...], "tiktok": [...]}
    recommended_channels: List[str]  # email, sms, IG, events, bundlers
    notes: str

class GeoChannelPlan(BaseModel):
    topic_title: str
    in_state: List[str]       # counties/cities/precinct clusters (names/ids as strings for now)
    out_of_state_hubs: List[str]  # NYC, SF Bay, DC, Chicago, etc.
    channel_plan: Dict[str, List[str]]  # {"in_state": [...], "out_of_state": [...]}
    expected_donation: str    # "small", "medium", "high"

# Convenience for date window strings
def date_window(days: int) -> str:
    end = datetime.utcnow().date()
    start = end - timedelta(days=days)
    return f"{start.isoformat()} to {end.isoformat()}"



# --- add this helper ---
def _extract_first_json_block(text: str) -> str:
    """
    Robustly extract the first JSON object from a string.
    Looks for the first '{' and matches balanced braces.
    """
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object start '{' found in model output.")
    depth = 0
    for i, ch in enumerate(text[start:], start=start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i+1]
    raise ValueError("Could not find matching '}' for JSON object.")

def llm_json(client, model: str, system: str, user: str) -> str:
    """
    Version-tolerant JSON caller:
    1) Try Responses API (no special args).
    2) Fall back to Chat Completions with response_format={"type":"json_object"} (no temperature).
    3) Fall back to plain Chat Completions text, then extract first JSON object.
    Returns a JSON string.
    """
    # 1) Responses API
    try:
        resp = client.responses.create(
            model=model,
            input=[{"role": "system", "content": system},
                   {"role": "user", "content": user}],
        )
        json_text = getattr(resp, "output_text", None)
        if not json_text:
            try:
                parts = resp.output[0].content  # type: ignore[attr-defined]
                json_text = "".join(getattr(p, "text", "") for p in parts)
            except Exception:
                json_text = None
        if json_text:
            try:
                json.loads(json_text)
                return json_text
            except Exception:
                return _extract_first_json_block(json_text)
    except Exception:
        pass

    # 2) Chat Completions with response_format (no temperature)
    try:
        cc = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            response_format={"type": "json_object"},
        )
        text = cc.choices[0].message.content
        try:
            json.loads(text)
            return text
        except Exception:
            return _extract_first_json_block(text)
    except Exception:
        pass

    # 3) Plain Chat Completions (no response_format, no temperature)
    cc = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
    )
    text = cc.choices[0].message.content
    return _extract_first_json_block(text)
