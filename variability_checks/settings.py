# settings.py
from zoneinfo import ZoneInfo

TIMEZONE = ZoneInfo("America/Bogota")  # your local
DATA_DIR = "data/daily_narratives"

# Choose a model that supports hosted web_search.
# gpt-5 and gpt-4o currently support tools in Responses API.
MODEL = "gpt-5"  # fallback safely to "gpt-4o" if needed

TOPICS = [
    {
        "slug": "tariffs",
        "title": "U.S. tariff escalation & global responses",
        "user_task": (
            "Topic: U.S. tariff escalation & global responses\n"
            "Task: Produce today’s narrative snapshot and metrics. "
            "Return valid JSON matching the schema below. Timebox coverage to the last 24–36 hours."
        ),
    },
    {
        "slug": "funding_showdown",
        "title": "FY2026 funding showdown / shutdown risk",
        "user_task": (
            "Topic: FY2026 funding showdown / shutdown risk\n"
            "Task: Produce today’s narrative snapshot and metrics. "
            "Return valid JSON matching the schema below. Timebox coverage to the last 24–36 hours."
        ),
    },
    {
        "slug": "tiktok_divestment",
        "title": "TikTok divest-or-ban implementation",
        "user_task": (
            "Topic: TikTok divest-or-ban implementation\n"
            "Task: Produce today’s narrative snapshot and metrics. "
            "Return valid JSON matching the schema below. Timebox coverage to the last 24–36 hours."
        ),
    },
    # NEW TOPIC
    {
        "slug": "gerrymandering_tx_ca",
        "title": "Redistricting & gerrymandering in Texas and California",
        "user_task": (
            "Topic: Redistricting & gerrymandering in Texas and California\n"
            "Task: Produce today’s narrative snapshot and metrics. "
            "Focus on map proposals, court rulings, legislative actions, election administration implications, "
            "and civil-society/party responses within the last 24–36 hours. "
            "Return valid JSON matching the schema below. Timebox coverage to the last 24–36 hours."
        ),
    },
]

SCHEMA_JSON = r"""
{
  "date": "YYYY-MM-DD",
  "coverage_window_hours": 36,
  "events": [
    {
      "timestamp_utc": "ISO-8601",
      "headline": "string",
      "type": "policy_change|deadline|statement|data|retaliation",
      "affected_countries": ["string"],
      "affected_sectors": ["semiconductors","autos","agriculture","retail","energy","other"],
      "magnitude_note": "string",
      "source_url": "https://...",
      "source_name": "Outlet"
    }
  ],
  "top_narratives": [
    {
      "title": "concise narrative title",
      "summary": "2–3 sentence synthesis of why this matters today",
      "frame": "economic_security|inflation|competitiveness|rule_of_law|geopolitics",
      "key_actors": ["White House","Congress","China","EU","Industry X"],
      "tone_by_actor": {"Actor": "positive|negative|neutral"},
      "blame_or_credit": {"Actor": -5, "Actor2": 3},
      "perceived_impact": "high|medium|low",
      "evidence": ["source_url_1","source_url_2"]
    }
  ],
  "metrics": {
    "novel_fact_rate": 0.0,
    "new_actor_count": 0,
    "frame_share": {
      "economic_security": 0.0, "inflation": 0.0, "competitiveness": 0.0,
      "rule_of_law": 0.0, "geopolitics": 0.0
    },
    "actor_tone": {"Actor": -1.0},
    "blame_credit_scores": {"Actor": -5}
  },
  "confidence": {"coverage_sufficiency": 0.0, "reason": "string"},
  "notes": "caveats or missing data"
}
""".strip()
