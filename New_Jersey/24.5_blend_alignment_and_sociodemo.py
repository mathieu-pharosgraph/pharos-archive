import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import QuantileTransformer
import seaborn as sns
import matplotlib.pyplot as plt

# === Config ===
ALIGNMENT_PATH = "output/precinct_candidate_scores_from_alignment_softmax.csv"
SOCIODEMO_PATH = "output/precinct_candidate_scores_with_confidence_nj.csv"
OUTPUT_PATH = "output/precinct_candidate_scores_blended.csv"
ALPHA = 0.85  # Weight on softmax alignment score

# === Load data
df_align = pd.read_csv(ALIGNMENT_PATH)
df_socio = pd.read_csv(SOCIODEMO_PATH)

df_align["precinct"] = df_align["precinct"].astype(str)
df_socio["precinct"] = df_socio["precinct_num"].astype(str)
df_socio["county_name"] = df_socio["county_name"].str.strip().str.lower()

# === Merge alignment + socio-demo
merged = df_align.merge(
    df_socio[["precinct", "candidate", "normalized_score", "county_name"]],
    on=["precinct", "candidate"],
    how="inner"
).rename(columns={"normalized_score": "sociodemo_score"})

# === Quantile-based scaling for sociodemo
scaler = QuantileTransformer(output_distribution="uniform")
merged["sociodemo_scaled"] = scaler.fit_transform(merged[["sociodemo_score"]])

# === Blend scores
merged["blended_score"] = (
    ALPHA * merged["softmax_score"] + (1 - ALPHA) * merged["sociodemo_scaled"]
)

# === Diagnostics
print("\n📊 Score Summary:")
print(merged[["softmax_score", "sociodemo_scaled", "blended_score"]].describe())

print("\n📈 Correlation between softmax and socio-demo (scaled):")
print(merged["softmax_score"].corr(merged["sociodemo_scaled"]))

# === Plot: scatter + histogram
sns.set(style="whitegrid")
g = sns.jointplot(
    data=merged,
    x="softmax_score",
    y="sociodemo_scaled",
    hue="candidate",
    kind="scatter",
    height=6,
    alpha=0.4
)
g.fig.suptitle("📉 Softmax Alignment vs Scaled Socio-demo Score", y=1.02)
plt.tight_layout()
plt.show()

# === Histogram by candidate
plt.figure(figsize=(10, 5))
sns.histplot(data=merged, x="blended_score", hue="candidate", element="step", bins=50, common_norm=False)
plt.title("🧪 Distribution of Blended Scores by Candidate")
plt.xlabel("Blended Score")
plt.tight_layout()
plt.show()

# === Winner share check
def winner_share(df, score_col):
    df = df[df["precinct"].notnull() & df[score_col].notnull()].copy()
    top = df.loc[df.groupby("precinct")[score_col].idxmax()]
    return top["candidate"].value_counts(normalize=True)



print("\n🔍 Winner Share by Score Type:\n")
for col in ["softmax_score", "sociodemo_scaled", "blended_score"]:
    print(f"🏆 {col}:")
    print(winner_share(merged, col).round(3))
    print()

# === Save output
Path("output").mkdir(exist_ok=True)
merged.to_csv(OUTPUT_PATH, index=False)
print(f"\n✅ Saved blended scores to {OUTPUT_PATH}")
