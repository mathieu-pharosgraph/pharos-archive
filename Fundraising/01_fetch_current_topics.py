# src/Fundraising/01_fetch_current_topics.py
from typing import List, Dict
from openai import OpenAI
from config_fundraising import load_config
from utils_fundraising import make_client, openai_retry, TopicSet, dump_json, date_window, llm_json
from utils_search import google_cse_search

def build_queries(candidate: str, party: str, office: str, state: str) -> List[str]:
    """
    Compose a few focused queries for current fundraising‑relevant stories.
    We bias toward Google News via general web CSE by using newsy terms.
    """
    base = [
        f"{state} {office} election news",
        f"{candidate} {office} {state} news",
        f"{state} politics legislature governor news",
        f"national politics democracy threats fundraising news",
        f"{state} climate wildfire water policy news",
        f"{state} education healthcare economy news"
    ]
    # Add party lens
    base.append(f"{party} party {state} politics news")
    return base

def pack_evidence(blobs: List[Dict]) -> List[str]:
    """Turn search results into short evidence bullets."""
    bullets = []
    seen = set()
    for it in blobs:
        key = it.get("link")
        if not key or key in seen:
            continue
        seen.add(key)
        title = it.get("title", "").strip()
        src   = it.get("source", "").strip()
        link  = it.get("link", "").strip()
        snip  = it.get("snippet", "").strip()
        bullets.append(f"{title} — {src} — {snip} — {link}")
        if len(bullets) >= 18:  # cap to keep prompt compact
            break
    return bullets

@openai_retry()
def fetch_topics_with_google(client: OpenAI, model: str, *, candidate: str, party: str, office: str, state: str, window_days: int, max_topics: int) -> TopicSet:
    # 1) Google search (multiple queries), last N days
    date_restrict = f"d{window_days}"
    queries = build_queries(candidate, party, office, state)

    all_hits: List[Dict] = []
    for q in queries:
        hits = google_cse_search(q, date_restrict=date_restrict, news_mode=True)
        all_hits.extend(hits)

    evidence_bullets = pack_evidence(all_hits)

    # 2) Ask the model to synthesize CURRENT topics from these results
    system = (
        "You are a political fundraising analyst. From the provided search evidence, "
        "surface CURRENT topics (last N days) with strong fundraising potential. "
        "Consider both LOCAL (state) and NATIONAL frames. Return concise, evidence-backed topic candidates."
    )

    user = f"""
Campaign: {candidate} ({party}) for {office} of {state}
Time window: {date_window(window_days)}

You are given fresh search evidence lines (title — source — snippet — url):
---
{chr(10).join(evidence_bullets)}
---

Task:
1) Identify up to {max_topics} CURRENT topics most promising for fundraising THIS WEEK.
2) For each, provide: title, 1–2 sentence summary, 2–5 'evidence' bullets (prefer URLs above), scope ('local'/'national'/'both'), and a 0–1 relevance score for THIS campaign.
3) Prioritize items with clear urgency or momentum (rulings, scandals, disasters, legislative moves).

Return strict JSON matching:
{{
  "generated_at": "ISO8601",
  "topics": [
    {{
      "title": "...",
      "summary": "...",
      "evidence": ["...","..."],
      "scope": "local|national|both",
      "relevance": 0.0
    }}
  ]
}}
"""


    json_text = llm_json(
        client=client,
        model=model,
        system=system,
        user=user,
    )
    topic_set = TopicSet.model_validate_json(json_text)
    return topic_set

if __name__ == "__main__":
    cfg = load_config()
    client = make_client()
    ts = fetch_topics_with_google(
        client,
        cfg["OPENAI_MODEL"],
        candidate=cfg["CANDIDATE_NAME"],
        party=cfg["CANDIDATE_PARTY"],
        office=cfg["RACE_OFFICE"],
        state=cfg["RACE_STATE"],
        window_days=cfg["NEWS_WINDOW_DAYS"],
        max_topics=cfg["MAX_TOPICS"],
    )
    dump_json(ts.model_dump(), "current_topics.json")
