import pandas as pd
import numpy as np
import json
from pathlib import Path
from sklearn.preprocessing import QuantileTransformer, StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt

# === Config ===
ALIGNMENT_PATH = "output/precinct_candidate_scores_from_alignment_softmax_co.csv"
SOCIODEMO_PATH = "output/precinct_candidate_scores_with_confidence_co.csv"
VISIBILITY_PATH = "outputs/candidate_google_trends_co.csv"
MORAL_PATH = "outputs/candidate_moral_foundation_matrix_by_group_co.json"
POLL_PRIOR_PATH = "outputs/candidate_poll_priors_co.json"
OUTPUT_PATH = "output/precinct_candidate_scores_composite_co.csv"

WEIGHTS = {
    "softmax_score": 0.45,
    "sociodemo_scaled": 0.35,
    "poll_prior": 0.05,
    "visibility_score": 0.05,
    "moral_salience": 0.10
}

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
    "urban_index": ["Rural", "Mixed", "Urban"],
    "perc_voter_turnout": ["Low turnout", "Moderate turnout", "High turnout"]
}

# === Load data
df_align = pd.read_csv(ALIGNMENT_PATH)
df_socio = pd.read_csv(SOCIODEMO_PATH)
df_levels = pd.read_csv("outputs/block_level_census_voting_co.csv")
df_visibility = pd.read_csv(VISIBILITY_PATH)
with open(MORAL_PATH) as f:
    moral_raw = json.load(f)
with open(POLL_PRIOR_PATH) as f:
    poll_priors = json.load(f)

# Normalize and merge sociodemo levels
df_align["precinct"] = df_align["precinct"].astype(str).str.lstrip("0")
df_socio["precinct"] = df_socio["precinct_num"].astype(str)
df_levels["precinct"] = df_levels["block_group"].astype(str).str.lstrip("0")

df_socio = df_socio.merge(
    df_levels[["precinct"] + list(SOCIODEMO_GROUPS.keys())],
    on="precinct",
    how="left"
)


df_visibility = pd.read_csv(VISIBILITY_PATH)
with open(MORAL_PATH) as f:
    moral_raw = json.load(f)
with open(POLL_PRIOR_PATH) as f:
    poll_priors = json.load(f)

# === Normalize keys
df_align["precinct"] = df_align["precinct"].astype(str).str.lstrip("0")
df_socio["precinct"] = df_socio["precinct_num"].astype(str)
df_align["candidate"] = df_align["candidate"].str.strip().str.lower()
df_socio["candidate"] = df_socio["candidate"].str.strip().str.lower()

# === Attach sociodemo tercile columns to merged
merged = df_align.merge(
    df_socio[["precinct", "candidate", "normalized_score", "county_name"] + list(SOCIODEMO_GROUPS.keys())],
    on=["precinct", "candidate"],
    how="inner"
).rename(columns={"normalized_score": "sociodemo_score"})

# === Socio-demo scaling
scaler = QuantileTransformer(output_distribution="uniform")
merged["sociodemo_scaled"] = scaler.fit_transform(merged[["sociodemo_score"]])

# === Visibility and poll prior
merged["candidate_clean"] = merged["candidate"]
merged["poll_prior"] = merged["candidate_clean"].map(poll_priors)
merged = merged.merge(df_visibility.rename(columns={"candidate": "candidate_clean"}), on="candidate_clean", how="left")

# === Moral foundation grouping
moral_rows = []
for entry in moral_raw:
    cand = entry["candidate"].strip().lower()
    group = entry["group"].strip()
    for f, obj in entry["scores"].items():
        moral_rows.append({
            "candidate_clean": cand,
            "group_label": group,
            "moral_score": obj.get("score", 0)
        })
df_moral = pd.DataFrame(moral_rows)
df_moral_grouped = df_moral.groupby(["candidate_clean", "group_label"])["moral_score"].mean().reset_index()

# === Match moral scores
moral_matches = []
for var, labels in SOCIODEMO_GROUPS.items():
    if var not in merged.columns:
        continue
    for level, label in zip([1, 2, 3], labels):
        sub = merged[merged[var] == level][["precinct", "candidate", "candidate_clean"]].copy()
        sub["group_label"] = label
        matched = sub.merge(df_moral_grouped, on=["candidate_clean", "group_label"], how="left")
        if not matched.empty:
            moral_matches.append(matched[["precinct", "candidate", "moral_score"]])

if moral_matches:
    moral_df = pd.concat(moral_matches).groupby(["precinct", "candidate"])["moral_score"].mean().reset_index()
    moral_df = moral_df.rename(columns={"moral_score": "moral_salience_weighted"})
    merged = merged.merge(moral_df, on=["precinct", "candidate"], how="left")
else:
    print("⚠️ No moral scores matched.")
    merged["moral_salience_weighted"] = 0

merged = merged.fillna(0)

# === Normalize moral salience
min_val = merged["moral_salience_weighted"].min()
max_val = merged["moral_salience_weighted"].max()
merged["moral_salience_weighted_norm"] = (merged["moral_salience_weighted"] - min_val) / (max_val - min_val + 1e-6)

# === Standardize all inputs
features = ["softmax_score", "sociodemo_scaled", "poll_prior", "visibility_score", "moral_salience_weighted_norm"]
scaler = StandardScaler()
merged[[f"{f}_z" for f in features]] = scaler.fit_transform(merged[features])

# === Composite score
merged["composite_score"] = (
    WEIGHTS["softmax_score"] * merged["softmax_score_z"] +
    WEIGHTS["sociodemo_scaled"] * merged["sociodemo_scaled_z"] +
    WEIGHTS["poll_prior"] * merged["poll_prior_z"] +
    WEIGHTS["visibility_score"] * merged["visibility_score_z"] +
    WEIGHTS["moral_salience"] * merged["moral_salience_weighted_norm_z"]
)

# === Save
Path("output").mkdir(exist_ok=True)
merged[[
    "precinct", "candidate", "county_name",
    "softmax_score", "sociodemo_scaled", "poll_prior",
    "visibility_score", "moral_salience_weighted_norm", "composite_score"
]].to_csv(OUTPUT_PATH, index=False)
print(f"✅ Saved to {OUTPUT_PATH}")

# === Diagnostics
# === Confirm moral salience was integrated correctly
print("\n✅ Sample merged moral salience scores:")
print(merged[["precinct", "candidate", "moral_salience_weighted"]].drop_duplicates().head(20))

print("\n📊 Moral Salience Score Summary:")
print(merged["moral_salience_weighted"].describe())

# === Winner share by moral salience
def winner_share(df, score_col):
    df = df[df["precinct"].notnull() & df[score_col].notnull()].copy()
    top = df.loc[df.groupby("precinct")[score_col].idxmax()]
    return top["candidate"].value_counts(normalize=True)

print("\n🏆 Winner Share by moral_salience_weighted:")
print(winner_share(merged, "moral_salience_weighted").round(3))

# === Plot moral salience distribution
plt.figure(figsize=(10, 5))
sns.histplot(data=merged, x="moral_salience_weighted", hue="candidate", element="step", bins=50, common_norm=False)
plt.title("🧪 Distribution of Moral Salience Scores by Candidate")
plt.xlabel("moral_salience_weighted")
plt.tight_layout()
plt.show()


# Optional: Scatterplot
sns.jointplot(
    data=merged,
    x="softmax_score",
    y="composite_score",
    hue="candidate",
    kind="scatter",
    height=6,
    alpha=0.4
)
plt.suptitle("📉 Softmax vs Composite Score", y=1.02)
plt.tight_layout()
plt.show()

# === Winner count by precinct (unique block groups)
top_winners = merged.loc[merged.groupby("precinct")["composite_score"].idxmax()]
winner_counts = top_winners["candidate"].value_counts(normalize=True).sort_values(ascending=False)

print("\n🏆 Composite Score: Share of unique census block groups won by candidate:")
print(winner_counts.round(3))