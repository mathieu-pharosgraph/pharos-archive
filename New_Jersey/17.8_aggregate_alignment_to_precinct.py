import pandas as pd
import numpy as np
from pathlib import Path

# === Config ===
ALIGNMENT_SCORE_PATH = "outputs/nj_candidate_issue_block_scores.csv"
CENSUS_DATA_PATH = "outputs/block_level_census_voting.csv"
OUTPUT_PATH = "output/precinct_candidate_scores_from_alignment_softmax.csv"

BIAS_WEIGHT = 0.25       # α: strength of dem_share bias
TEMPERATURE = 4          # temperature for softmax
VIABILITY_THRESHOLD = 0.01  # minimum adjusted score to participate in softmax

# === Load and aggregate alignment scores
df = pd.read_csv(ALIGNMENT_SCORE_PATH)
agg = df.groupby(["precinct", "candidate"]).agg(score=("score", "sum")).reset_index()
agg["precinct"] = agg["precinct"].astype(str)

# === Load census data
census = pd.read_csv(CENSUS_DATA_PATH)
census["precinct"] = census["block_group"].astype(str)
census["dem_share"] = census["dem_share"].clip(0, 1)

# === Merge scores with dem_share
df_merged = agg.merge(census[["precinct", "dem_share"]], on="precinct", how="left")

# === Apply viability prior FIRST
viability = {
    "mikie sherrill": 1.0,
    "jack ciattarelli": 1.0,
    "joanne kuniansky": 0.05  # strict suppression
}

df_merged["adjusted_score"] = df_merged["score"] * df_merged["candidate"].map(viability)

# === Apply dem_share bias SECOND
def apply_bias(row):
    if row["candidate"] == "mikie sherrill":
        return row["adjusted_score"] * (1 + BIAS_WEIGHT * row["dem_share"])
    elif row["candidate"] == "jack ciattarelli":
        return row["adjusted_score"] * (1 + BIAS_WEIGHT * (1 - row["dem_share"]))
    else:
        return row["adjusted_score"]

df_merged["adjusted_score"] = df_merged.apply(apply_bias, axis=1)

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
