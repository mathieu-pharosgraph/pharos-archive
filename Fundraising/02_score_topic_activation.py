# src/Fundraising/02_score_topic_activation.py
import os
import json
from typing import Any, Dict, List

from config_fundraising import load_config
from utils_fundraising import (
    make_client,
    openai_retry,
    load_json,
    dump_json,
    ActivationScore,
    llm_json,
)

USE_REDDIT = os.getenv("USE_REDDIT_SIGNALS", "false").lower() == "true"

def _to_int(x: Any) -> int:
    try:
        return int(round(float(x)))
    except Exception:
        return 0

def _normalize_activation_payload(
    raw_json_text: str,
    *,
    topic_title: str,
    candidate: str,
    party: str,
    office: str,
    state: str,
) -> Dict[str, Any]:
    """
    Make the model output conform to ActivationScore:
      - Ensure top-level metadata fields exist
      - Move flat numeric keys into scores{...}
      - Map local_frame/national_frame -> frames{local,national}
      - Coerce types and compute activation_score if missing
    """
    data = json.loads(raw_json_text)

    # Insert required meta if missing
    data.setdefault("topic_title", topic_title)
    data.setdefault("candidate", candidate)
    data.setdefault("party", party)
    data.setdefault("office", office)
    data.setdefault("state", state)

    # Bring frames into shape
    if "frames" not in data:
        frames = {}
        if "local_frame" in data:
            frames["local"] = data.pop("local_frame")
        if "national_frame" in data:
            frames["national"] = data.pop("national_frame")
        if frames:
            data["frames"] = frames
    # Default frames if still missing
    data.setdefault("frames", {"local": "", "national": ""})

    # Build scores dict if flat keys were returned
    if "scores" not in data or not isinstance(data["scores"], dict):
        keys = ["urgency", "identity", "emotion", "fit_local", "fit_national"]
        scores = {}
        for k in keys:
            if k in data:
                scores[k] = _to_int(data.pop(k))
        # Ensure all keys exist
        for k in keys:
            scores.setdefault(k, 0)
        data["scores"] = scores
    else:
        # Coerce numeric types
        for k in ["urgency", "identity", "emotion", "fit_local", "fit_national"]:
            data["scores"][k] = _to_int(data["scores"].get(k, 0))

    # reasons_to_believe must be a list[str]
    rtb = data.get("reasons_to_believe", [])
    if isinstance(rtb, str):
        # split into lines if single string
        rtb = [s.strip() for s in rtb.split("\n") if s.strip()]
    elif not isinstance(rtb, list):
        rtb = []
    # coerce elements to str
    data["reasons_to_believe"] = [str(x) for x in rtb][:10]

    # activation_score: compute if missing
    if "activation_score" not in data:
        s = data["scores"]
        u, i, e = s.get("urgency", 0), s.get("identity", 0), s.get("emotion", 0)
        fl, fn = s.get("fit_local", 0), s.get("fit_national", 0)
        data["activation_score"] = _to_int(0.30 * u + 0.25 * i + 0.25 * e + 0.10 * fl + 0.10 * fn)
    else:
        data["activation_score"] = _to_int(data["activation_score"])

    return data

def reddit_boost_for_topic(title: str) -> dict:
    """
    Returns small, capped boosts for urgency/emotion from reddit_heat.json (if present).
    """
    try:
        heat = load_json("reddit_heat.json")["topics"]
    except Exception:
        return {"urgency": 0, "emotion": 0, "note": None}

    tl = title.strip().lower()
    for item in heat:
        if item.get("topic_title", "").strip().lower() == tl:
            agg = item.get("aggregate", {})
            eng = float(agg.get("engagement_score", 0.0))
            top_vel = float(agg.get("top_velocity", 0.0))
            urg = 0
            emo = 0
            if eng >= 12:
                urg += 6
                emo += 3
            if eng >= 20:
                urg += 6
            if top_vel >= 10:
                urg += 3
                emo += 2
            return {
                "urgency": min(12, urg),
                "emotion": min(8, emo),
                "note": f"reddit boost (eng={eng}, top_vel={top_vel})",
            }
    return {"urgency": 0, "emotion": 0, "note": None}

@openai_retry()
def score_topic(
    client,
    model: str,
    *,
    candidate: str,
    party: str,
    office: str,
    state: str,
    topic_title: str,
    topic_summary: str,
    evidence: List[str],
    scope: str,
) -> ActivationScore:
    system = (
        "You are a fundraising strategist. Score fundraising activation potential "
        "for THIS specific campaign, considering party/candidate fit and local vs national resonance. "
        "Return STRICT JSON following the schema exactly."
    )
    user = f"""
Candidate: {candidate}
Party: {party}
Office: {office}
State: {state}

Topic: {topic_title}
Summary: {topic_summary}
Evidence bullets: {evidence}
Scope: {scope}  # 'local', 'national', or 'both'

SCHEMA (output MUST match keys and types exactly):
{{
  "topic_title": "{topic_title}",
  "candidate": "{candidate}",
  "party": "{party}",
  "office": "{office}",
  "state": "{state}",
  "frames": {{
    "local": "string",
    "national": "string"
  }},
  "scores": {{
    "urgency": 0,
    "identity": 0,
    "emotion": 0,
    "fit_local": 0,
    "fit_national": 0
  }},
  "activation_score": 0,
  "reasons_to_believe": ["string", "string"]
}}

Scoring (0-100):
- urgency (threat/time pressure)
- identity (movement/pride/solidarity)
- emotion (anger, hope, fear, etc. overall potency)
- fit_local (alignment with {state} state-level narratives)
- fit_national (alignment with national donor narratives)

Compute activation_score = round(0.30*urgency + 0.25*identity + 0.25*emotion + 0.10*fit_local + 0.10*fit_national).
"""

    # Call LLM (version-tolerant) and normalize payload
    raw_json_text = llm_json(client, model, system, user)
    normalized = _normalize_activation_payload(
        raw_json_text,
        topic_title=topic_title,
        candidate=candidate,
        party=party,
        office=office,
        state=state,
    )

    # Optional Reddit boost (post-adjustment)
    if USE_REDDIT:
        bump = reddit_boost_for_topic(topic_title)
        normalized["scores"]["urgency"] = min(100, _to_int(normalized["scores"].get("urgency", 0)) + bump["urgency"])
        normalized["scores"]["emotion"] = min(100, _to_int(normalized["scores"].get("emotion", 0)) + bump["emotion"])
        s = normalized["scores"]
        normalized["activation_score"] = _to_int(0.30 * s["urgency"] + 0.25 * s["identity"] + 0.25 * s["emotion"] + 0.10 * s["fit_local"] + 0.10 * s["fit_national"])

    # Validate against Pydantic schema
    return ActivationScore.model_validate(normalized)

if __name__ == "__main__":
    cfg = load_config()
    client = make_client()

    try:
        topics = load_json("current_topics.json")["topics"]
    except FileNotFoundError:
        raise SystemExit("current_topics.json not found. Run 01_fetch_current_topics.py first.")
    except KeyError:
        raise SystemExit("current_topics.json is missing 'topics' key.")

    out = []
    for t in topics:
        s = score_topic(
            client,
            cfg["OPENAI_MODEL"],
            candidate=cfg["CANDIDATE_NAME"],
            party=cfg["CANDIDATE_PARTY"],
            office=cfg["RACE_OFFICE"],
            state=cfg["RACE_STATE"],
            topic_title=t["title"],
            topic_summary=t["summary"],
            evidence=t["evidence"],
            scope=t["scope"],
        )
        out.append(s.model_dump())

    dump_json(out, "topic_scores.json")
    print("✅ wrote topic_scores.json")
