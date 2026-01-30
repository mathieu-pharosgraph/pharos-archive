# === aggregate_sociodemo_scores.py ===
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

INPUT_PATH = "sociodemo_scores_by_section_nj.json"
AGG_OUTPUT_PATH = "candidate_segment_scores_aggregated_nj.json"

# === Load raw section-level scores ===
with open(INPUT_PATH) as f:
    section_scores = json.load(f)

# === Aggregate scores across sections ===
# Structure: candidate → sociodemo → subgroup → list of scores
agg = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

for entry in section_scores:
    candidate = entry["candidate"]
    scores = entry["scores"]

    # 🔒 Skip if scores is not a dict (e.g., "Insufficient information...")
    if not isinstance(scores, dict):
        continue

    for sociodemo, subgroups in scores.items():
        if not isinstance(subgroups, dict):
            continue  # skip malformed sociodemo blocks
        for subgroup, vals in subgroups.items():
            if isinstance(vals, dict) and "score" in vals and isinstance(vals["score"], (int, float)):
                agg[candidate][sociodemo][subgroup].append(vals["score"])


# === Compute averages ===
result = defaultdict(lambda: defaultdict(dict))

for candidate, sociodemo_dict in agg.items():
    for sociodemo, subgroup_dict in sociodemo_dict.items():
        for subgroup, score_list in subgroup_dict.items():
            if score_list:
                avg = round(mean(score_list), 2)
                result[candidate][sociodemo][subgroup] = avg

# === Save ===
Path(AGG_OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
with open(AGG_OUTPUT_PATH, "w") as f:
    json.dump(result, f, indent=2)

print(f"✅ Aggregated scores saved to {AGG_OUTPUT_PATH}")
