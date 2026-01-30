import pandas as pd
import json
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt

# === Config ===
ALIGNMENT_PATH = "output/precinct_candidate_scores_from_alignment_softmax.csv"
SOCIODEMO_PATH = "output/precinct_candidate_scores_with_confidence_nj.csv"
POSITION_CLUSTERS_PATH = "outputs/block_issue_alignment_nj.json"
OUTPUT_CSV = "output/issue_cluster_diagnostics.csv"

# === Load Data ===
df_align = pd.read_csv(ALIGNMENT_PATH)
df_socio = pd.read_csv(SOCIODEMO_PATH)

df_align["precinct"] = df_align["precinct"].astype(str)
df_socio["precinct"] = df_socio["precinct_num"].astype(str)

# === Print columns to confirm
print("✅ ALIGNMENT columns:", df_align.columns.tolist())
print("✅ SOCIODEMO columns:", df_socio.columns.tolist())

# === Merge alignment and socio-demo
if "score" not in df_socio.columns:
    raise ValueError("❌ 'score' column not found in socio-demo file.")

merged = (
    df_align.merge(
        df_socio[["precinct", "candidate", "normalized_score"]],
        on=["precinct", "candidate"],
        how="inner"
    )
    .rename(columns={"normalized_score": "sociodemo_score"})
)


print("✅ Merged shape:", merged.shape)

print("✅ Columns after merge:", merged.columns.tolist())

# === Load Issue Cluster Assignments ===
with open(POSITION_CLUSTERS_PATH) as f:
    cluster_data = json.load(f)

cluster_records = []
for row in cluster_data:
    precinct = str(row["precinct"]).zfill(12)
    issue_clusters = row.get("issue_position_support", {})
    for issue, clusters in issue_clusters.items():
        if isinstance(clusters, dict) and clusters:
            dominant_cluster = max(clusters.items(), key=lambda x: x[1])[0]
            cluster_records.append({
                "precinct": precinct,
                "issue": issue,
                "dominant_cluster": dominant_cluster
            })

df_cluster_map = pd.DataFrame(cluster_records)

# === Merge with cluster map
df_full = merged.merge(df_cluster_map, on="precinct", how="inner")
print("✅ Final merged shape:", df_full.shape)
print("✅ Sample rows:\n", df_full.head())

# === Check columns before aggregation
print("✅ Columns for agg check:", df_full.columns.tolist())

# === Aggregate
agg = df_full.groupby(["candidate", "issue", "dominant_cluster"]).agg(
    mean_sociodemo=("sociodemo_score", "mean"),
    mean_alignment=("softmax_score", "mean"),
    count=("softmax_score", "count")
).reset_index()

agg["alignment_minus_sociodemo"] = agg["mean_alignment"] - agg["mean_sociodemo"]

# === Save CSV
Path("output").mkdir(exist_ok=True)
agg.to_csv(OUTPUT_CSV, index=False)
print(f"\n✅ Saved: {OUTPUT_CSV}")

# === Plot
heatmap_data = agg.pivot_table(
    index=["issue", "dominant_cluster"],
    columns="candidate",
    values="alignment_minus_sociodemo"
)

plt.figure(figsize=(12, 8))
sns.heatmap(
    heatmap_data,
    annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5,
    cbar_kws={"label": "Alignment – Socio-demo"}
)
plt.title("🧭 Misalignment Between Issue Position and Socio-demo Strength")
plt.xlabel("Candidate")
plt.ylabel("Issue + Dominant Position Cluster")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
