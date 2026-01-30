import json
import pandas as pd
from pathlib import Path
from collections import defaultdict

# === Paths ===
ALIGNMENT_PATH = Path("outputs/block_issue_alignment_nyc.json")
CANDIDATE_CLUSTERS_PATH = Path("outputs/candidate_position_scores_nyc.json")
OUTPUT_CSV = Path("outputs/nj_candidate_issue_block_scores_nyc.csv")

# === Load alignment data ===
with ALIGNMENT_PATH.open() as f:
    block_data = json.load(f)

# === Load candidate-cluster scores ===
with CANDIDATE_CLUSTERS_PATH.open() as f:
    candidate_cluster_scores = json.load(f)

# === Step 1: Build (issue, cluster_label) → list of (candidate, weight), using ONLY TOP cluster per issue per candidate
cluster_to_candidates = defaultdict(list)

for candidate, issue_dict in candidate_cluster_scores.items():
    for issue, cluster_scores in issue_dict.items():
        if not cluster_scores:
            continue
        top_cluster = max(cluster_scores, key=cluster_scores.get)
        top_score = cluster_scores[top_cluster]
        if top_score > 0:
            cluster_to_candidates[(issue, top_cluster)].append((candidate, 1.0))  # full credit only for top cluster

# === Step 2: Score each candidate per (precinct, issue) based on cluster alignment
records = []

for row in block_data:
    precinct = row["precinct"]
    county = row.get("county", "")

    salience_by_issue = row["issue_salience"]
    support_by_issue = row["issue_position_support"]

    for issue, salience in salience_by_issue.items():
        cluster_scores = support_by_issue.get(issue, {})

        for cluster_label, support in cluster_scores.items():
            key = (issue, cluster_label)
            if key not in cluster_to_candidates:
                continue

            for candidate, weight in cluster_to_candidates[key]:
                score = salience * support * weight  # weight is 1.0
                records.append({
                    "precinct": precinct,
                    "county": county,
                    "issue": issue,
                    "candidate": candidate,
                    "score": round(score, 5)
                })

# === Save output
df_out = pd.DataFrame(records)
OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
df_out.to_csv(OUTPUT_CSV, index=False)
print(f"✅ Saved alignment-based scores (top cluster only) to: {OUTPUT_CSV}")
