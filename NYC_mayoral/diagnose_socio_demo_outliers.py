import pandas as pd
from pathlib import Path

# === File paths ===
SCORES_PATH = "output/precinct_candidate_scores_with_confidence_nyc.csv"
DEMO_PATH = "outputs/block_level_census_voting_ny.csv"
             
# === Load files ===
df_scores = pd.read_csv(SCORES_PATH)
df_demo = pd.read_csv(DEMO_PATH)

# === Select relevant demographic columns ===
demo_cols = [
    "bg_GEOID", "perc_white", "perc_black", "perc_latino",
    "perc_bachelor_plus", "median_income", "perc_vote_dem", "perc_voter_turnout"
]

# === Infer precinct_num from GEOID if missing ===
if "precinct_num" not in df_demo.columns:
    # replace with your actual logic if needed
    df_demo["precinct_num"] = df_demo["bg_GEOID"].astype(str).str[:12]

# === Aggregate demo features to precinct level ===
precinct_demo = (
    df_demo.groupby("precinct_num")[demo_cols[1:]]
    .mean()
    .reset_index()
)

df_scores["precinct_num"] = df_scores["precinct_num"].astype(str)
precinct_demo["precinct_num"] = precinct_demo["precinct_num"].astype(str)

# === Merge demo with scores ===
df = df_scores.merge(precinct_demo, on="precinct_num", how="left")

# === Check for nulls ===
if df.isnull().any().any():
    print("⚠️ Warning: Nulls found after merge — check key alignment.\n")

# === Round and print means by demographic bin ===
for col in ["perc_white", "perc_black", "perc_latino", "perc_vote_dem"]:
    print(f"\n📊 {col.upper()} bins vs sociodemo score:")
    level_map = {1: "Low", 2: "Medium", 3: "High"}
    df["bin"] = df[col].map(level_map)

    pivot = df.groupby(["bin", "candidate"])["score"].mean().unstack().round(1)
    print(pivot)
    print(df["bin"].value_counts())

# === Save for map/visual if needed ===
df.to_csv("outputs/diagnostic_merged_socio_demo_nyc.csv", index=False)
print("\n✅ Done. Merged file saved for further inspection.")
