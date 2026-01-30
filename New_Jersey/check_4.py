import json
import pandas as pd
import random
from pathlib import Path

# === Load data ===
with open("outputs/block_issue_alignment_nj.json") as f:
    blocks = json.load(f)

with open("outputs/candidate_position_scores_nj.json") as f:
    candidate_clusters = json.load(f)

# === Build normalized weights per candidate × issue × cluster ===
normalized_weights = {}  # {(candidate, issue, cluster_label): normalized_score}

for candidate, issue_dict in candidate_clusters.items():
    for issue, cluster_scores in issue_dict.items():
        total = sum(cluster_scores.values())
        if total == 0:
            continue
        for cluster_label, raw_score in cluster_scores.items():
            normalized = raw_score / total
            if normalized > 0:
                key = (candidate, issue, cluster_label)
                normalized_weights[key] = normalized

# === Pick a random precinct with high issue salience ===
eligible = [b for b in blocks if "precinct" in b and b.get("issue_salience") and max(b["issue_salience"].values()) > 0.1]
precinct = random.choice(eligible)

precinct_id = precinct["precinct"]
county = precinct.get("county", "")
salience = precinct["issue_salience"]
support = precinct["issue_position_support"]

print(f"\n🔍 Precinct: {precinct_id} ({county})")
print("Top 5 salient issues:")
for issue, score in sorted(salience.items(), key=lambda x: -x[1])[:5]:
    print(f"  • {issue:45} salience = {score:.3f}")

print("\n=== Alignment Breakdown ===")

for issue, sal in sorted(salience.items(), key=lambda x: -x[1])[:5]:
    print(f"\n🟦 Issue: {issue} (salience: {sal:.3f})")

    cluster_supports = support.get(issue, {})
    if not cluster_supports:
        print("  ⚠️  No cluster support data.")
        continue

    for cluster_label, cluster_support in sorted(cluster_supports.items(), key=lambda x: -x[1]):
        print(f"  🔹 Cluster: {cluster_label:35} support = {cluster_support:.3f}")

        candidates_found = False
        for candidate in sorted(candidate_clusters.keys()):
            key = (candidate, issue, cluster_label)
            if key in normalized_weights:
                weight = normalized_weights[key]
                score = sal * cluster_support * weight
                if score > 0.0001:
                    print(f"     → {candidate:20} weight = {weight:.3f} | score = {score:.4f}")
                    candidates_found = True

        if not candidates_found:
            print("     (no candidates aligned)")

# Total alignment score for this precinct (from softmax-adjusted file)
df_soft = pd.read_csv("output/precinct_candidate_scores_from_alignment_softmax.csv")
prec_id = precinct["precinct"]
prec_summary = df_soft[df_soft["precinct"] == prec_id].sort_values("softmax_score", ascending=False)

print(f"\n🔢 Final alignment scores for this precinct (softmax with prior):")
print(prec_summary[["candidate", "score", "adjusted_score", "softmax_score"]].round(4))

print("\n✅ Done.")

df = pd.read_csv("output/precinct_candidate_scores_from_alignment_softmax.csv")

statewide_share = (
    df.groupby("candidate")["softmax_score"]
    .sum()
    .div(df["softmax_score"].sum())
    .sort_values(ascending=False)
)

print("\n📊 Statewide candidate share (weighted by softmax_score):")
print(statewide_share.round(4))
