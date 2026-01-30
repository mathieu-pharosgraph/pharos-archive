import json
import pandas as pd

INPUT_JSON = "sociodemo_scores_by_section_nyc.json"
OUTPUT_CSV = "sociodemo_scores_flat_nyc.csv"

rows = []

with open(INPUT_JSON) as f:
    data = json.load(f)

for entry in data:
    candidate = entry["candidate"]
    section = entry["section"]
    date = entry.get("date")
    scores = entry["scores"]

    if isinstance(scores, str):  # skip "Insufficient information..."
        continue

    for demographic, levels in scores.items():
        for level, details in levels.items():
            rows.append({
                "candidate": candidate,
                "section": section,
                "date": date,
                "demographic": demographic,
                "level": level,
                "score": details["score"],
            })

df = pd.DataFrame(rows)

# You must also join this with precinct-level info (if not already added)
# If you've already joined candidate × precinct × demographic scores: skip below

# Compute sociodemo_score (optional normalization if needed)
df["sociodemo_score"] = df["score"] / 100  # assuming original scale is 0–100

df.to_csv(OUTPUT_CSV, index=False)
print(f"✅ Saved: {OUTPUT_CSV}")
