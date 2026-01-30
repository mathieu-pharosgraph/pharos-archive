# === aggregate_sociodemo_scores.py ===
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

INPUT_PATH = "sociodemo_scores_by_section_nyc.json"
AGG_OUTPUT_PATH = "candidate_segment_scores_aggregated_nyc.json"

# === Load raw section-level scores ===
with open(INPUT_PATH) as f:
    section_scores = json.load(f)

from statistics import mean, stdev

flat_rows = []

for entry in section_scores:
    candidate = entry["candidate"]
    section = entry["section"]
    weight = entry.get("weight", 1.0)
    scores = entry["scores"]

    if not isinstance(scores, dict):
        continue  # skip insufficient entries

    for sociodemo, subgroups in scores.items():
        if not isinstance(subgroups, dict):
            continue
        for subgroup, vals in subgroups.items():
            if isinstance(vals, dict) and "score" in vals:
                flat_rows.append({
                    "candidate": candidate,
                    "section": section,
                    "weight": weight,
                    "variable": sociodemo,
                    "level": subgroup,
                    "score": vals["score"]
                })

# === Convert to weighted long-form and normalize ===
from pandas import DataFrame
df = DataFrame(flat_rows)

# Apply section weight
df["weighted_score"] = df["score"] * df["weight"]

# Normalize within each (variable, level)
df["norm_score"] = df.groupby(["variable", "level"])["weighted_score"].transform(
    lambda x: (x - x.mean()) / (x.std(ddof=0) + 1e-6)
)

# Compute final mean score per candidate/variable/level
agg_df = df.groupby(["candidate", "variable", "level"])["norm_score"].mean().reset_index()

# Pivot to nested dict structure
from collections import defaultdict

out = defaultdict(lambda: defaultdict(dict))
for row in agg_df.to_dict("records"):
    out[row["candidate"]][row["variable"]][row["level"]] = round(row["norm_score"], 3)

# === Save as JSON ===
with open(AGG_OUTPUT_PATH, "w") as f:
    json.dump(out, f, indent=2)

print(f"✅ Aggregated and normalized scores saved to {AGG_OUTPUT_PATH}")
