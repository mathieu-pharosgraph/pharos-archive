import pandas as pd
import numpy as np
from pathlib import Path

# === Config ===
ALIGNMENT_SCORE_PATH = "outputs/candidate_issue_block_scores_co.csv"
CENSUS_DATA_PATH = "outputs/block_level_census_voting_co.csv"
OUTPUT_PATH = "output/precinct_candidate_scores_from_alignment_softmax_co.csv"

BIAS_WEIGHT = 0.25       # α: strength of dem_share bias
TEMPERATURE = 4          # temperature for softmax
VIABILITY_THRESHOLD = 0.01  # minimum adjusted score to participate in softmax

# === Load and aggregate alignment scores
df = pd.read_csv(ALIGNMENT_SCORE_PATH)
agg = df.groupby(["precinct", "candidate"]).agg(score=("score", "sum")).reset_index()
agg["precinct"] = agg["precinct"].astype(str).str.zfill(12)

# === Load census data
census = pd.read_csv(CENSUS_DATA_PATH)
census["precinct"] = census["block_group"].astype(str).str.zfill(12)

census["dem_share"] = census["dem_share"].clip(0, 1)

# === Merge scores with dem_share
df_merged = agg.merge(census[["precinct", "dem_share"]], on="precinct", how="left")

df_merged["adjusted_score"] = df_merged["score"]

# === Drop low adjusted scores to zero
df_merged["adjusted_score"] = df_merged["adjusted_score"].where(df_merged["adjusted_score"] >= VIABILITY_THRESHOLD, np.nan)

# === Compute softmax
def softmax(scores, temperature):
    scaled = np.exp(temperature * scores)
    return scaled / scaled.sum()

df_merged["softmax_score"] = (
    df_merged.groupby("precinct")["adjusted_score"]
    .transform(lambda x: softmax(x, TEMPERATURE) if x.sum() > 0 else x)
)

# === Save
Path("output").mkdir(exist_ok=True)
df_merged.to_csv(OUTPUT_PATH, index=False)
print(f"✅ Saved to {OUTPUT_PATH}")
