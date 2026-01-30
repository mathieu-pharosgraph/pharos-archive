# === extract_llm_sociodemo_table.py ===

import json
import pandas as pd
from collections import defaultdict

INPUT_PATH = "sociodemo_scores_by_section_nyc.json"
OUTPUT_CSV = "outputs/llm_raw_scores_by_demo_group.csv"

# === Load data
with open(INPUT_PATH) as f:
    data = json.load(f)

# === Flatten scores
rows = []
for entry in data:
    candidate = entry["candidate"]
    section = entry["section"]
    weight = entry.get("weight", 1.0)
    scores = entry.get("scores", {})

    if isinstance(scores, str):
        continue  # skip "Insufficient information" strings

    for demo_var, groups in scores.items():
        for level, payload in groups.items():
            score = payload.get("score")
            if isinstance(score, (int, float)):
                rows.append({
                    "candidate": candidate,
                    "section": section,
                    "weight": weight,
                    "demographic": demo_var,
                    "level": level,
                    "score": score
                })

df = pd.DataFrame(rows)

# === Weighted average score per candidate × demographic × level
agg = (
    df.groupby(["candidate", "demographic", "level"])
      .apply(lambda x: (x["score"] * x["weight"]).sum() / x["weight"].sum())
      .reset_index(name="avg_score")
)

# === Pivot to table: demographic × level × candidate
table = agg.pivot_table(index=["demographic", "level"], columns="candidate", values="avg_score")

# === Export and print
table.to_csv(OUTPUT_CSV)
print(f"\n✅ Saved table to {OUTPUT_CSV}")
print(table.round(1).fillna("—"))
