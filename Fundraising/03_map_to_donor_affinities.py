# src/Fundraising/03_map_to_donor_affinities.py
from __future__ import annotations
import json
from typing import Dict, List

from config_fundraising import load_config
from utils_fundraising import (
    make_client,
    openai_retry,
    load_json,
    dump_json,
    AffinityMap,
    llm_json,
)

# ---- load taxonomy (with safe fallback) ----
def load_taxonomy() -> Dict:
    try:
        return load_json("interest_taxonomy_google_meta.json")
    except Exception:
        return {
            "clustersExamples": [
                "Environment & Sustainability",
                "Tech & Startups",
                "Health & Wellness",
                "Finance & Investing",
                "Outdoor & Adventure",
                "Education & Philanthropy",
            ],
            "google": {
                "affinity": [
                    "Green Living Enthusiasts",
                    "Avid News Readers",
                    "Outdoor Enthusiasts",
                    "Technophiles",
                    "Health & Fitness Buffs",
                ],
                "in_market": [
                    "Hybrid & Electric Vehicles",
                    "Financial Services",
                    "Travel",
                    "Consumer Electronics",
                ],
                "life_events": ["New Homeowners", "College Graduates"],
            },
            "meta": {
                "interests": [
                    "Climate change",
                    "Gardening",
                    "Hiking",
                    "Electric vehicle",
                    "Solar power",
                    "Philanthropy",
                    "Startups",
                    "Investing",
                    "Public policy",
                    "Education",
                ]
            },
            "tiktok": {
                "interests": [
                    "Environment",
                    "Tech",
                    "Personal finance",
                    "Fitness & Wellness",
                    "DIY/Home",
                    "News & Politics",
                ]
            },
        }

@openai_retry()
def map_affinities(client, model: str, *, activation: Dict, taxon: Dict) -> AffinityMap:
    system = (
        "You are an expert in donor segmentation and digital ad targeting. "
        "Map topics to donor clusters, sociodemographics, AND platform interest taxonomies "
        "(Google/Meta/TikTok). Return STRICT JSON for the given schema."
    )

    # make the prompt compact & deterministic
    user = f"""
Activation profile (JSON):
{json.dumps(activation, ensure_ascii=False)}

Interest taxonomy (JSON):
{json.dumps(taxon, ensure_ascii=False)}

Output schema (must match exactly):
{{
  "topic_title": "{activation.get('topic_title','')}",
  "clusters": ["string"],
  "sociodemo": {{
    "age": "e.g., 30–55",
    "income": "e.g., $100k+",
    "education": "e.g., bachelor+",
    "urbanicity": "e.g., urban|suburban|rural"
  }},
  "interests": ["string"],  // free-form interests
  "ad_platform_targets": {{
    "google": ["string"],
    "meta": ["string"],
    "tiktok": ["string"]
  }},
  "recommended_channels": ["email","sms","facebook/instagram","youtube","tiktok","x","events","bundlers"],
  "notes": "string"
}}
"""
    json_text = llm_json(client, model, system, user)
    return AffinityMap.model_validate_json(json_text)

if __name__ == "__main__":
    cfg = load_config()
    client = make_client()

    # inputs
    try:
        scores: List[Dict] = load_json("topic_scores.json")
    except FileNotFoundError:
        raise SystemExit("topic_scores.json not found. Run 02_score_topic_activation.py first.")
    except Exception as e:
        raise SystemExit(f"Failed to read topic_scores.json: {e}")

    taxon = load_taxonomy()

    # process
    out = []
    for s in scores:
        am = map_affinities(client, cfg["OPENAI_MODEL"], activation=s, taxon=taxon)
        out.append(am.model_dump())

    dump_json(out, "donor_affinities.json")
    print("✅ wrote donor_affinities.json")
