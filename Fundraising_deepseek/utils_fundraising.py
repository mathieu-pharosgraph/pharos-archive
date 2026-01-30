from typing import Any, Dict, List, Optional
from datetime import datetime, timedelta
import json
import pathlib
import tenacity
from tenacity import retry, wait_exponential_jitter, stop_after_attempt, retry_if_exception_type
from deepseek import DeepSeekAPI
from requests.exceptions import RequestException, Timeout, HTTPError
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

# --------- DeepSeek client + retry ----------
def make_client() -> DeepSeekAPI:
    from config_fundraising import load_config
    config = load_config()
    return DeepSeekAPI(api_key=config["DEEPSEEK_API_KEY"])

# Robust retry with exponential backoff + jitter
def openai_retry():
    return tenacity.retry(
        retry=tenacity.retry_if_exception_type((RequestException, Timeout, HTTPError)),
        wait=tenacity.wait_exponential_jitter(initial=1, max=30),
        stop=tenacity.stop_after_attempt(6),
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

def _extract_first_json_block(text: str) -> str:
    """
    Robustly extract the first JSON object from a string.
    Handles cases where the response might have additional text.
    """
    text = text.strip()
    
    # If it's already valid JSON, return it
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass
    
    # Look for JSON pattern
    start = text.find('{')
    if start == -1:
        start = text.find('[')
        if start == -1:
            raise ValueError("No JSON object or array found in model output.")
    
    # Find matching closing brace/bracket
    open_char = text[start]
    close_char = '}' if open_char == '{' else ']'
    
    depth = 0
    for i, ch in enumerate(text[start:], start=start):
        if ch == open_char:
            depth += 1
        elif ch == close_char:
            depth -= 1
            if depth == 0:
                return text[start:i+1]
    
    raise ValueError("Could not find complete JSON structure in model output.")

def llm_json(client, model: str, system: str, user: str) -> str:
    """
    DeepSeek compatible JSON caller - returns string response directly
    """
    try:
        # DeepSeek API returns plain text string
        response = client.chat_completion(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ],
            response_format={"type": "json_object"}
        )
        
        # Response is already a string, just validate it's JSON
        try:
            json.loads(response)
            return response
        except json.JSONDecodeError:
            # Extract JSON from the response if it's wrapped
            return _extract_first_json_block(response)
            
    except Exception as e:
        print(f"API call with response_format failed: {e}")
        # Fallback without response_format
        try:
            response = client.chat_completion(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user}
                ]
            )
            
            # Extract JSON from plain text response
            return _extract_first_json_block(response)
        except Exception as fallback_error:
            raise Exception(f"DeepSeek API calls failed: {e}, {fallback_error}")