# src/Fundraising/04_geo_and_channel_targeting.py
from __future__ import annotations
from typing import Dict, List

from config_fundraising import load_config
from utils_fundraising import (
    make_client,
    openai_retry,
    load_json,
    dump_json,
    GeoChannelPlan,
    llm_json,
)

@openai_retry()
def geo_channel_mapping(
    client,
    model: str,
    *,
    candidate: str,
    state: str,
    affinity: Dict,
) -> GeoChannelPlan:
    """
    Map donor affinities to in-state vs out-of-state geos and channels.
    Returns a GeoChannelPlan (Pydantic-validated).
    """
    topic_title = affinity.get("topic_title", "")
    system = (
        "You are a political data strategist. Map donor affinities to geographies and channels. "
        "Return STRICT JSON following the schema exactly."
    )

    user = f"""
Candidate: {candidate}
State: {state}

Affinity profile (JSON):
{affinity}

Output schema (must match exactly):
{{
  "topic_title": "{topic_title}",
  "in_state": ["string"],            // Colorado counties/cities/precinct clusters
  "out_of_state_hubs": ["string"],   // e.g., NYC, SF Bay, DC, Chicago, Boston, Seattle, LA, Austin
  "channel_plan": {{
    "in_state": ["email","sms","facebook/instagram","youtube","tiktok","x","events","bundlers"],
    "out_of_state": ["email","sms","facebook/instagram","youtube","tiktok","x","events","bundlers"]
  }},
  "expected_donation": "small|medium|high"
}}
Guidance:
- In-state: prioritize places with higher disposable income + strong alignment to this topic.
- Out-of-state hubs: pick 4–8 major donor metros likely aligned to this topic/affinity.
- Channels: choose realistically effective mixes per geography set (donor lists/email vs social vs events/bundlers).
- Keep lists concise (3–8 items each).
"""

    json_text = llm_json(client, model, system, user)
    return GeoChannelPlan.model_validate_json(json_text)

if __name__ == "__main__":
    cfg = load_config()
    client = make_client()

    # Read donor affinities produced by step 03
    try:
        affinities: List[Dict] = load_json("donor_affinities.json")
    except FileNotFoundError:
        raise SystemExit("donor_affinities.json not found. Run 03_map_to_donor_affinities.py first.")
    except Exception as e:
        raise SystemExit(f"Failed to read donor_affinities.json: {e}")

    plans: List[Dict] = []
    for a in affinities:
        plan = geo_channel_mapping(
            client,
            cfg["OPENAI_MODEL"],
            candidate=cfg["CANDIDATE_NAME"],
            state=cfg["RACE_STATE"],
            affinity=a,
        )
        plans.append(plan.model_dump())

    dump_json(plans, "geo_channel_targets.json")
    print(f"✅ wrote geo_channel_targets.json with {len(plans)} plans")
