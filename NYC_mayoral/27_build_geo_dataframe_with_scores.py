import geopandas as gpd
import pandas as pd
from pathlib import Path

# === Step 1: Load Block Group Shapefile ===
shapefile_path = "Precinct_to_census_blocks/tl_2020_36_bg/tl_2020_36_bg.shp"
gdf = gpd.read_file(shapefile_path)

nyc_counties = {"005", "047", "061", "081", "085"}  # Bronx, Kings, New York, Queens, Richmond
gdf = gdf[gdf["COUNTYFP"].isin(nyc_counties)]

# Rename GEOID to match your block-level data
gdf["block_group"] = gdf["GEOID"]

# === Step 2: Load Candidate Scores (from blended)
scores = pd.read_csv("output/precinct_candidate_scores_composite_nyc.csv")

# Ensure there's only one 'score' column
if "score" in scores.columns and "blended_score" in scores.columns:
    scores = scores.drop(columns=["score"])

# Rename blended_score to score for compatibility
# Rename composite_score to score for compatibility
scores = scores.rename(columns={"composite_score": "score"})


# Compatibility field
scores["block_group"] = scores["precinct"].astype(str)

# === Optional: compute winner per block group
winner_df = (
    scores.loc[scores.groupby("block_group")["score"].idxmax()][["block_group", "candidate"]]
    .rename(columns={"candidate": "winner"})
)
scores = scores.merge(winner_df, on="block_group", how="left")

# Optional: lowercase county
if "county_name" in scores.columns:
    scores["county_name"] = scores["county_name"].str.lower().str.strip()

# Compute normalized score (safely)
if "score" in scores.columns:
    score_min = scores["score"].min()
    score_max = scores["score"].max()
    scores["normalized_score"] = (scores["score"] - score_min) / (score_max - score_min + 1e-6)
else:
    raise ValueError("❌ 'score' column missing after renaming from blended_score.")





# === Step 3: Merge Geo + Scores ===
geo = gdf.merge(scores, on="block_group", how="inner")

# === Step 4: Optional — Add turnout data if available ===
turnout_path = "outputs/block_level_census_voting_ny.csv"
if Path(turnout_path).exists():
    turnout = pd.read_csv(turnout_path)
    turnout["block_group"] = turnout["block_group"].astype(str)
    geo = geo.merge(
        turnout[["block_group", "total_votes", "turnout"]],
        on="block_group",
        how="left"
    )


# === Step 5: Compute Priority Score (optional) ===
if {"normalized_score", "turnout_est", "totalvoters"}.issubset(geo.columns):
    geo["priority_score"] = (
        geo["normalized_score"] * geo["turnout_est"] * geo["totalvoters"]
    ).fillna(0)

# === Step 6: Save Output as GeoPackage ===
output_path = "output/blockgroup_scores_with_geometry_nyc.gpkg"
geo.to_file(output_path, layer="blockgroup_scores", driver="GPKG")

print(f"✅ Saved: {output_path}")
print(f"📌 Block groups with geometry and scores: {len(geo)}")
print("✅ Number of unique block groups in scores:", scores["block_group"].nunique())
print("✅ Number of total rows in scores (likely candidates × blocks):", len(scores))
