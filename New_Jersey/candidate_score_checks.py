import json
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.stats import entropy

# === Load candidate position scores ===
with open("outputs/candidate_position_scores_nj.json") as f:
    candidate_scores = json.load(f)

issue_scores = defaultdict(lambda: defaultdict(list))
alignment_summary = defaultdict(lambda: {"zeros": 0, "flat": 0, "total": 0})

# === Loop over candidates and issues ===
for candidate, issues in candidate_scores.items():
    for issue, clusters in issues.items():
        vec = list(clusters.values())
        alignment_summary[candidate]["total"] += 1

        if all(v == 0 or v is None for v in vec):
            alignment_summary[candidate]["zeros"] += 1
            avg_score = 0
        else:
            ent = entropy([v for v in vec if v is not None])
            if ent < 0.05:
                alignment_summary[candidate]["flat"] += 1
            avg_score = sum([v for v in vec if v is not None]) / len(vec)

        issue_scores[issue][candidate].append(avg_score)

# === Convert to DataFrame for Plotting ===
rows = []
for issue, cand_scores in issue_scores.items():
    for cand, scores in cand_scores.items():
        rows.append({
            "issue": issue,
            "candidate": cand,
            "avg_score": round(sum(scores) / len(scores), 3)
        })

df = pd.DataFrame(rows)

# === Plot ===
candidates = ["jack ciattarelli", "mikie sherrill", "vic kaplan", "joanne kuniansky"]
df_plot = df[df["candidate"].isin(candidates)].pivot(index="issue", columns="candidate", values="avg_score")
df_plot = df_plot.fillna(0).sort_index()

df_plot.plot(kind="bar", figsize=(14, 6), title="Average Candidate Alignment Score by Issue")
plt.ylabel("Avg Alignment Score")
plt.xticks(rotation=45, ha="right")
plt.grid(axis="y")
plt.tight_layout()
plt.show()

# === Print Alignment Summary ===
print("\n📊 Candidate Alignment Diagnostic Summary:")
for cand, stats in alignment_summary.items():
    print(f"  {cand}:")
    print(f"    Total issues: {stats['total']}")
    print(f"    All-zero vectors: {stats['zeros']}")
    print(f"    Flat vectors (low entropy): {stats['flat']}")
