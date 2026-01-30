# src/Fundraising/05_compile_weekly_recommendations.py
from __future__ import annotations
from datetime import date, datetime

from config_fundraising import load_config
from utils_fundraising import load_json, dump_json

if __name__ == "__main__":
    cfg = load_config()

    # Inputs produced by steps 01–04 (utils_fundraising reads/writes under src/Fundraising/data/)
    topics_blob = load_json("current_topics.json")
    topics = topics_blob.get("topics", [])

    scores = load_json("topic_scores.json")              # list[ActivationScore-like dicts]
    affinities = load_json("donor_affinities.json")      # list[AffinityMap-like dicts]
    targets = load_json("geo_channel_targets.json")      # list[GeoChannelPlan-like dicts]

    # Index by topic_title (scores/affinities/targets) to join to raw topic["title"]
    by_title_score = {s.get("topic_title", ""): s for s in scores}
    by_title_aff   = {a.get("topic_title", ""): a for a in affinities}
    by_title_geo   = {g.get("topic_title", ""): g for g in targets}

    recommendations = []
    missing_score = missing_aff = missing_geo = 0

    for t in topics:
        title = t.get("title", "")
        rec = {
            "topic": t,
            "activation": by_title_score.get(title),
            "affinities": by_title_aff.get(title),
            "geo_channels": by_title_geo.get(title),
        }
        if rec["activation"] is None:
            missing_score += 1
        if rec["affinities"] is None:
            missing_aff += 1
        if rec["geo_channels"] is None:
            missing_geo += 1
        recommendations.append(rec)

    out = {
        "campaign": {
            "candidate": cfg["CANDIDATE_NAME"],
            "party": cfg["CANDIDATE_PARTY"],
            "office": cfg["RACE_OFFICE"],
            "state": cfg["RACE_STATE"],
        },
        "generated_at": datetime.utcnow().isoformat(),
        "week_iso": f"{date.today().isocalendar()[0]}-W{date.today().isocalendar()[1]:02d}",
        "counts": {
            "topics": len(topics),
            "with_activation": len(scores),
            "with_affinities": len(affinities),
            "with_geo_plans": len(targets),
            "missing_activation_joins": missing_score,
            "missing_affinity_joins": missing_aff,
            "missing_geo_joins": missing_geo,
        },
        "recommendations": recommendations,
    }

    dump_json(out, "weekly_recommendations.json")
    print(
        f"✅ wrote weekly_recommendations.json with {len(recommendations)} topics "
        f"(missing joins — activation:{missing_score}, affinities:{missing_aff}, geo:{missing_geo})"
    )
