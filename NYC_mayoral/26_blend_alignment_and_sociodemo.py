import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import QuantileTransformer
import seaborn as sns
import matplotlib.pyplot as plt
import json

# === Config ===
ALIGNMENT_PATH = "output/precinct_candidate_scores_from_alignment_softmax_nyc.csv"
SOCIODEMO_PATH = "output/precinct_candidate_scores_with_confidence_nyc.csv"
VISIBILITY_PATH = "outputs/candidate_google_trends_nyc.csv"
MORAL_PATH = "outputs/candidate_moral_foundation_matrix_by_group_nyc.json"
POLL_PRIOR_PATH = "outputs/candidate_poll_priors_nyc.json"
OUTPUT_PATH = "output/precinct_candidate_scores_composite_nyc.csv"

WEIGHTS = {
    "softmax_score": 0.30,
    "sociodemo_scaled": 0.30,
    "poll_prior": 0.20,
    "visibility_score": 0.15,
    "moral_salience": 0.05
}

# === Load data
df_align = pd.read_csv(ALIGNMENT_PATH)
df_socio = pd.read_csv(SOCIODEMO_PATH)

# === Load sociodemo levels
SOCIODEMO_LEVELS_PATH = "outputs/block_level_census_voting_ny.csv"
df_levels = pd.read_csv(SOCIODEMO_LEVELS_PATH)
df_levels["block_group"] = df_levels["block_group"].astype(str).str.zfill(12)
df_socio["precinct_num"] = df_socio["precinct_num"].astype(str).str.zfill(12)
df_socio = df_socio.merge(df_levels.rename(columns={"block_group": "precinct_num"}), on="precinct_num", how="left")

# 🔍 Inspect df_socio
print("\n🔎 df_socio columns:")
print(df_socio.columns.tolist())
print(df_socio.head())

df_visibility = pd.read_csv(VISIBILITY_PATH)

with open(MORAL_PATH) as f:
    moral_raw = json.load(f)

# ✅ Correct flattening of candidate + group + score structure
moral_rows = []
for entry in moral_raw:
    cand = entry["candidate"].strip().lower()
    group_label = entry["group"].strip()
    scores = entry["scores"]
    for foundation, obj in scores.items():
        moral_rows.append({
            "candidate_clean": cand,
            "group_label": group_label,
            "foundation": foundation,
            "moral_score": obj.get("score", 0)
        })
df_moral = pd.DataFrame(moral_rows)



with open(POLL_PRIOR_PATH) as f:
    poll_priors = json.load(f)

# === Clean and merge
df_align["precinct"] = df_align["precinct"].astype(str)
df_socio["precinct"] = df_socio["precinct_num"].astype(str)
df_socio["county_name"] = df_socio["county_name"].str.strip().str.lower()

print("\n📊 Number of precincts per candidate in df_align:")
print(df_align.groupby("candidate")["precinct"].nunique().sort_values(ascending=False))

merged = df_align.merge(
    df_socio[["precinct", "candidate", "normalized_score", "county_name"]],
    on=["precinct", "candidate"],
    how="inner"
).rename(columns={"normalized_score": "sociodemo_score"})

print("\n📊 Number of scored precincts per candidate in final merged:")
print(merged.groupby("candidate")["precinct"].nunique().sort_values(ascending=False))


# Quantile-based scaling
scaler = QuantileTransformer(output_distribution="uniform")
merged["sociodemo_scaled"] = scaler.fit_transform(merged[["sociodemo_score"]])

# Add candidate-level features
merged["candidate_clean"] = merged["candidate"].str.lower().str.strip()
merged["poll_prior"] = merged["candidate_clean"].map(poll_priors)
merged = merged.merge(df_visibility.rename(columns={"candidate": "candidate_clean"}), on="candidate_clean", how="left")

# === Socio-demo-aware moral salience integration (fixed)
SOCIODEMO_GROUPS = {
    "perc_white": ["Low % white", "Average % white", "High % white"],
    "perc_latino": ["Low % Latino", "Average % Latino", "High % Latino"],
    "perc_black": ["Low % Black", "Average % Black", "High % Black"],
    "median_age": ["Young population", "Middle-aged", "Older population"],
    "perc_65_plus": ["Low % age 65+", "Average % age 65+", "High % age 65+"],
    "perc_bachelor_plus": ["Low education", "Moderate education", "High education"],
    "median_income": ["Low income", "Middle income", "High income"],
    "perc_ssi": ["Low reliance on SSI", "Moderate reliance on SSI", "High reliance on SSI"],
    "perc_snap": ["Low SNAP usage", "Moderate SNAP usage", "High SNAP usage"],
    "perc_married": ["Low % married", "Average % married", "High % married"],
    "perc_veteran": ["Few veterans", "Moderate veteran presence", "Many veterans"],
    "perc_employed": ["Low employment", "Moderate employment", "High employment"],
    "perc_owner_occupied": ["Low ownership", "Moderate ownership", "High ownership"],
    "household_size": ["Small households", "Average households", "Large households"],
    "perc_broadband": ["Low broadband access", "Moderate access", "High broadband access"],
    "rent_as_perc_income": ["Low rent burden", "Moderate rent burden", "High rent burden"],
    "perc_vote_dem": ["Low Dem support", "Moderate Dem support", "High Dem support"],
    "perc_voter_turnout": ["Low turnout", "Moderate turnout", "High turnout"]
}

moral_scores = []

# Loop through each socio-demo variable and level
for var, labels in SOCIODEMO_GROUPS.items():
    if var not in df_socio.columns:
        continue

    for level, label in zip([1, 2, 3], labels):
        temp = df_socio[df_socio[var] == level][["precinct", "candidate"]].copy()
        temp["candidate_clean"] = temp["candidate"].str.lower().str.strip()
        temp["group_label"] = label

        matched = temp.merge(
            df_moral[df_moral["group_label"] == label],
            on=["candidate_clean", "group_label"],
            how="left"
        )

        if not matched.empty:
            moral_scores.append(matched[["precinct", "candidate", "moral_score"]])

# Combine and compute average per precinct-candidate
if moral_scores:
    moral_df = pd.concat(moral_scores).groupby(["precinct", "candidate"])["moral_score"].mean().reset_index()
    print("\n✅ Sample matched moral salience rows:")
    print(moral_df.head(10))
    print(moral_df["moral_score"].describe())

    moral_df = moral_df.rename(columns={"moral_score": "moral_salience_weighted"})
    merged = merged.merge(moral_df, on=["precinct", "candidate"], how="left")
else:
    print("⚠️ No moral scores matched — skipping moral_salience_weighted integration")
    merged["moral_salience_weighted"] = 0


# Fill missing with 0
merged = merged.fillna(0)

# === Normalize moral_salience_weighted to 0–1
min_val = merged["moral_salience_weighted"].min()
max_val = merged["moral_salience_weighted"].max()
range_val = max_val - min_val if max_val != min_val else 1e-6

merged["moral_salience_weighted_norm"] = (
    (merged["moral_salience_weighted"] - min_val) / range_val
)

from sklearn.preprocessing import StandardScaler

standardize_cols = ["softmax_score", "sociodemo_scaled", "poll_prior", "visibility_score", "moral_salience_weighted_norm"]
scaler = StandardScaler()
merged[[f"{col}_z" for col in standardize_cols]] = scaler.fit_transform(merged[standardize_cols])

# === Compute composite score
merged["composite_score"] = (
    WEIGHTS["softmax_score"] * merged["softmax_score_z"] +
    WEIGHTS["sociodemo_scaled"] * merged["sociodemo_scaled_z"] +
    WEIGHTS["poll_prior"] * merged["poll_prior_z"] +
    WEIGHTS["visibility_score"] * merged["visibility_score_z"] +
    WEIGHTS["moral_salience"] * merged["moral_salience_weighted_norm_z"]
)

print("\n✅ Sample merged moral salience scores:")
print(merged[["precinct", "candidate", "moral_salience_weighted"]].drop_duplicates().head(10))

# === Diagnostics
print("\n📊 Composite Score Summary:")
print(merged[["softmax_score", "sociodemo_scaled", "poll_prior", "visibility_score", "moral_salience_weighted", "composite_score"]].describe())

# === Plot raw sociodemo_score distribution by candidate
plt.figure(figsize=(10, 5))
sns.histplot(data=merged, x="sociodemo_score", hue="candidate", bins=50, element="step", common_norm=False)
plt.title("🔍 Raw Sociodemo Score Distribution by Candidate")
plt.xlabel("sociodemo_score")
plt.tight_layout()
plt.show()


print("\n📈 Correlations:")
print("Softmax vs Socio-demo:", merged["softmax_score"].corr(merged["sociodemo_scaled"]))
print("Softmax vs Composite:", merged["softmax_score"].corr(merged["composite_score"]))

print("\n🔎 Composite score spread per candidate:")
print(merged.groupby("candidate")["composite_score"].describe())

# === Winner share
def winner_share(df, score_col):
    df = df[df["precinct"].notnull() & df[score_col].notnull()].copy()
    top = df.loc[df.groupby("precinct")[score_col].idxmax()]
    return top["candidate"].value_counts(normalize=True)

print("\n🔍 Winner Share by Score Type:\n")
for col in ["softmax_score", "sociodemo_scaled", "composite_score"]:
    print(f"🏆 {col}:")
    print(winner_share(merged, col).round(3))
    print()

# === Plot diagnostics
sns.set(style="whitegrid")

sns.jointplot(
    data=merged,
    x="softmax_score",
    y="composite_score",
    hue="candidate",
    kind="scatter",
    height=6,
    alpha=0.5
)
plt.suptitle("📉 Softmax vs Composite Score", y=1.02)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))
sns.histplot(data=merged, x="composite_score", hue="candidate", element="step", bins=50, common_norm=False)
plt.title("🧪 Distribution of Composite Scores by Candidate")
plt.xlabel("Composite Score")
plt.tight_layout()
plt.show()

# === Save output
Path("output").mkdir(exist_ok=True)
columns_to_save = [
    "precinct", "candidate", "county_name",
    "softmax_score", "sociodemo_scaled", "poll_prior",
    "visibility_score", "moral_salience_weighted_norm", "composite_score"
]
merged[columns_to_save].to_csv(OUTPUT_PATH, index=False)
print(f"\n✅ Saved composite scores to {OUTPUT_PATH}")

import matplotlib.pyplot as plt

components = ["softmax_score", "sociodemo_scaled", "poll_prior", "visibility_score", "moral_salience_weighted"]
for c in components:
    print(f"\n{c} vs composite correlation:")
    print(merged[c].corr(merged["composite_score"]))

    sns.scatterplot(data=merged, x=c, y="composite_score", hue="candidate", alpha=0.4)
    plt.title(f"{c} vs Composite")
    plt.show()