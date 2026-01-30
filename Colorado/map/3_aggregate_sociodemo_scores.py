# === aggregate_sociodemo_scores.py ===
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

INPUT_PATH = "sociodemo_scores_by_section.json"
AGG_OUTPUT_PATH = "candidate_segment_scores_aggregated.json"

# === Load raw section-level scores ===
with open(INPUT_PATH) as f:
    section_scores = json.load(f)

# === Aggregate scores across sections ===
# Structure: candidate → sociodemo → subgroup (e.g., Low % white) → list of scores
agg = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

for entry in section_scores:
    candidate = entry["candidate"]
    scores = entry["scores"]  # dict of sociodemo → { subgroup: {score, justification} }

    for sociodemo, subgroups in scores.items():
        for subgroup, vals in subgroups.items():
            agg[candidate][sociodemo][subgroup].append(vals["score"])

# === Compute averages ===
# Output: candidate → sociodemo → subgroup → avg_score
result = defaultdict(lambda: defaultdict(dict))

for candidate, sociodemo_dict in agg.items():
    for sociodemo, subgroup_dict in sociodemo_dict.items():
        for subgroup, score_list in subgroup_dict.items():
            avg = round(mean(score_list), 2)
            result[candidate][sociodemo][subgroup] = avg

# === Save ===
Path(AGG_OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
with open(AGG_OUTPUT_PATH, "w") as f:
    json.dump(result, f, indent=2)

print(f"✅ Aggregated scores saved to {AGG_OUTPUT_PATH}")
