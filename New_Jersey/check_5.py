import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# === Load sociodemo scores ===
INPUT_PATH = "sociodemo_scores_by_section_nj.json"

with open(INPUT_PATH) as f:
    raw = json.load(f)

# === Extract subgroup-level scores for each candidate ===
def flatten_scores(entry):
    candidate = entry["candidate"]
    section = entry["section"]
    scores = entry.get("scores", {})
    rows = []
    if not isinstance(scores, dict):
        return rows
    for var, subgroups in scores.items():
        if not isinstance(subgroups, dict):
            continue
        for subgroup, info in subgroups.items():
            if isinstance(info, dict) and "score" in info:
                rows.append({
                    "candidate": candidate,
                    "section": section,
                    "variable": var,
                    "subgroup": subgroup,
                    "score": info["score"]
                })
    return rows

# Flatten all entries
records = []
for entry in raw:
    records.extend(flatten_scores(entry))

df = pd.DataFrame(records)

# Restrict to main candidates
df = df[df["candidate"].isin(["mikie sherrill", "jack ciattarelli"])]

# === Save summary for reference ===
summary = (
    df.groupby(["candidate", "variable", "subgroup"])["score"]
    .agg(["count", "mean", "std", "min", "max"])
    .reset_index()
)
Path("output").mkdir(exist_ok=True)
summary.to_csv("output/subgroup_score_summary.csv", index=False)
print("✅ Saved to output/subgroup_score_summary.csv")

# === Visualization (scrollable, zoomable) ===
sns.set(style="whitegrid", font_scale=1.0)

g = sns.catplot(
    data=df,
    x="score", y="subgroup",
    row="variable", col="candidate",
    kind="box", sharex=False, sharey=False,
    height=3, aspect=2.0,
    showfliers=False
)
g.fig.subplots_adjust(top=0.95)
g.fig.suptitle("📊 Subgroup-Level LLM Scores by Candidate and Demographic Variable", fontsize=16)
plt.tight_layout()
plt.show()
