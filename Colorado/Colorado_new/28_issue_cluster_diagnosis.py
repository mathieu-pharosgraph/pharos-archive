import pandas as pd
import json
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt

# === Config ===
SCORES_PATH = "output/precinct_candidate_scores_composite_co.csv"

POSITION_CLUSTERS_PATH = "outputs/block_issue_alignment_co.json"
OUTPUT_CSV = "output/issue_cluster_diagnostics_co.csv"

# === Load Data ===
df = pd.read_csv(SCORES_PATH)
df["precinct"] = df["precinct"].astype(str).str.zfill(12)

df = df.rename(columns={"sociodemo_scaled": "sociodemo_score"})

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
df_cluster_map["precinct"] = df_cluster_map["precinct"].astype(str)

# === Merge with cluster map
df_full = df.merge(df_cluster_map, on="precinct", how="inner")
print("✅ Final merged shape:", df_full.shape)
print("✅ Sample rows:\n", df_full.head())

# === Check columns before aggregation
print("✅ Columns for agg check:", df_full.columns.tolist())

# === Aggregate
agg = df_full.groupby(["candidate", "issue", "dominant_cluster"]).agg(
    mean_alignment=("softmax_score", "mean"),
    mean_sociodemo=("sociodemo_score", "mean"),
    mean_poll_prior=("poll_prior", "mean"),
    mean_visibility=("visibility_score", "mean"),
    mean_moral=("moral_salience_weighted_norm", "mean"),
    mean_composite=("composite_score", "mean"),
    count=("composite_score", "count")
).reset_index()

# Differences for diagnostic
agg["alignment_minus_sociodemo"] = agg["mean_alignment"] - agg["mean_sociodemo"]
agg["alignment_minus_composite"] = agg["mean_alignment"] - agg["mean_composite"]


# === Save CSV
Path("output").mkdir(exist_ok=True)
agg.to_csv(OUTPUT_CSV, index=False)
print(f"\n✅ Saved: {OUTPUT_CSV}")


# === Plot
heatmap_data = agg.pivot_table(
    index=["issue", "dominant_cluster"],
    columns="candidate",
    values="alignment_minus_composite"
)

if heatmap_data.empty:
    print("⚠️ No data available to plot the heatmap.")
else:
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

