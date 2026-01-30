import pandas as pd
import json
from pathlib import Path

# === Load precinct-level socio-demo data ===
precinct_file = "outputs/block_level_census_voting_co.csv"
df = pd.read_csv(precinct_file)
df["precinct_num"] = df["block_group"]

# === Load LLM-derived segment scores and variable weights ===
with open("candidate_segment_scores_aggregated_co.json") as f:
    segment_scores = json.load(f)

with open("sociodemo_variable_weights_co.json") as f:
    variable_weights = json.load(f)

all_vars = set(variable_weights[0]["weights"].keys())
missing_in_df = sorted([var for var in all_vars if var not in df.columns])

print("\n📉 Variables in weights but missing from the precinct data:")
for var in missing_in_df:
    print(f"  - {var}")
    
# === Map from 1/2/3 to LLM subgroup labels, per variable ===
subgroup_label_map = {
    "household_size": {1: "Small households", 2: "Average households", 3: "Large households"},
    "median_age": {1: "Young population", 2: "Middle-aged", 3: "Older population"},
    "perc_white": {1: "Low % white", 2: "Average % white", 3: "High % white"},
    "perc_black": {1: "Low % Black", 2: "Average % Black", 3: "High % Black"},
    "perc_latino": {1: "Low % Latino", 2: "Average % Latino", 3: "High % Latino"},
    "perc_bachelor_plus": {1: "Low education", 2: "Moderate education", 3: "High education"},
    "perc_owner_occupied": {1: "Low ownership", 2: "Moderate ownership", 3: "High ownership"},
    "perc_veteran": {1: "Few veterans", 2: "Moderate veteran presence", 3: "Many veterans"},
    "perc_married": {1: "Low % married", 2: "Average % married", 3: "High % married"},
    "perc_snap": {1: "Low SNAP usage", 2: "Moderate SNAP usage", 3: "High SNAP usage"},
    "perc_ssi": {1: "Low reliance on SSI", 2: "Moderate reliance on SSI", 3: "High reliance on SSI"},
    "perc_employed": {1: "Low employment", 2: "Moderate employment", 3: "High employment"},
    "perc_broadband": {1: "Low broadband access", 2: "Moderate access", 3: "High broadband access"},
    "median_income": {1: "Low income", 2: "Middle income", 3: "High income"},
    "rent_as_perc_income": {1: "Low rent burden", 2: "Moderate rent burden", 3: "High rent burden"},
    "perc_vote_dem": {1: "Low Dem support", 2: "Moderate Dem support", 3: "High Dem support"},
    "perc_65_plus": {1: "Low % age 65+", 2: "Average % age 65+", 3: "High % age 65+"},
    "urban_index": {1: "Rural", 2: "Mixed", 3: "Urban"},
    "perc_voter_turnout": {1: "Low turnout", 2: "Moderate turnout", 3: "High turnout"},
}

raw_proportion_map = {
    "perc_white": "white",
    "perc_black": "black",
    "perc_latino": "latino",
    "perc_bachelor_plus": "bachelor_plus",
    "median_income": "median_income",
    "perc_ssi": "ssi",
    "perc_snap": "snap",
    "perc_married": "married",
    "perc_veteran": "veteran",
    "perc_owner_occupied": "owner_occupied",
    "household_size": "household_size",
    "perc_broadband": "broadband",
    "perc_employed": "employed",
    "rent_as_perc_income": "rent_as_perc_income",
    "perc_vote_dem": "dem_share",
    "perc_65_plus": "n_65_plus",
    "perc_voter_turnout": "turnout",
    "urban_index": "urban_index",
    "median_age": "median_age"
}


# === Score each candidate × precinct ===
records = []

# === Check which variables are missing scores per candidate
from collections import defaultdict

missing_by_candidate = defaultdict(list)

for entry in variable_weights:
    candidate = entry["candidate"]
    weights = entry["weights"]
    scored_vars = segment_scores.get(candidate, {}).keys()

    for var in weights:
        if var not in scored_vars:
            missing_by_candidate[candidate].append(var)

# Print a summary
for cand, missing in missing_by_candidate.items():
    print(f"\n🕵️ {cand} is missing {len(missing)} variables:")
    for var in missing:
        print(f"  - {var}")


for entry in variable_weights:
    candidate = entry["candidate"]
    weights = entry["weights"]
    candidate_scores = segment_scores.get(candidate, {})
    print(f"\n📊 Candidate: {candidate}")
    print(f"Vars in segment_scores: {list(candidate_scores.keys())}")
    sample_var = "median_income"
    print(f"  ➤ Subgroups for {sample_var}: {candidate_scores.get(sample_var, {}).keys()}")

    for _, row in df.iterrows():
        total_score = 0
        matched_vars = 0
        total_vars = len(weights)

        for var, w_info in weights.items():
            raw_var = raw_proportion_map.get(var)
            if raw_var not in df.columns or var not in candidate_scores:
                continue

            try:
                pct = float(row[raw_var])
            except:
                continue

            sub_scores = candidate_scores.get(var, {})
            subgroup_keys = list(sub_scores.keys())

            # Fallback-safe label mapping
            low = sub_scores.get("Low % " + var.split("_")[-1].capitalize()) or \
                sub_scores.get("Low") or \
                sub_scores.get(subgroup_keys[0] if len(subgroup_keys) > 0 else None)

            mid = sub_scores.get("Average % " + var.split("_")[-1].capitalize()) or \
                sub_scores.get("Moderate") or \
                sub_scores.get(subgroup_keys[1] if len(subgroup_keys) > 1 else None)

            high = sub_scores.get("High % " + var.split("_")[-1].capitalize()) or \
                sub_scores.get("High") or \
                sub_scores.get(subgroup_keys[2] if len(subgroup_keys) > 2 else None)

            if None in (low, mid, high):
                continue

            # Normalize to 0–1 with [low, mid, high] → [0, 0.5, 1]
            vals = [low, mid, high]
            min_v, max_v = min(vals), max(vals)
            if max_v > min_v:
                norm_low, norm_mid, norm_high = [(v - min_v) / (max_v - min_v) for v in vals]
            else:
                norm_low = norm_mid = norm_high = 0.5  # fallback

            # Interpolate using proportion
            if pct <= 33:
                interp_score = norm_low
            elif pct >= 66:
                interp_score = norm_high
            elif pct <= 50:
                interp_score = norm_low + (norm_mid - norm_low) * ((pct - 33) / (50 - 33))
            else:
                interp_score = norm_mid + (norm_high - norm_mid) * ((pct - 50) / (66 - 50))


            # Normalize low/mid/high to [0, 1]
            vals = [low, mid, high]
            min_v, max_v = min(vals), max(vals)
            if max_v > min_v:
                low, mid, high = [(v - min_v) / (max_v - min_v) for v in vals]
            else:
                low, mid, high = [0.5, 0.5, 0.5]

            # Interpolate using raw % value
            if pct <= 33:
                interp_score = low
            elif pct >= 66:
                interp_score = high
            elif pct <= 50:
                interp_score = low + (mid - low) * ((pct - 33) / (50 - 33))
            else:
                interp_score = mid + (high - mid) * ((pct - 50) / (66 - 50))

            total_score += w_info["weight"] * interp_score
            matched_vars += 1

        confidence = round(matched_vars / total_vars, 3) if total_vars > 0 else 0.0

        records.append({
            "county_name": row.get("county_clean") or row.get("county") or "unknown",
            "precinct_num": row["precinct_num"],
            "candidate": candidate,
            "score": round(total_score, 2),
            "confidence": confidence
        })



# Find variable names from segment_scores (they're consistent across candidates)
all_segment_vars = set(segment_scores[list(segment_scores.keys())[0]].keys())

# Find variable names used in weights
all_weight_vars = set(variable_weights[0]["weights"].keys())

# Compare
missing_in_segment = sorted(all_weight_vars - all_segment_vars)
extra_in_segment = sorted(all_segment_vars - all_weight_vars)

print("\n🧩 Comparison of variables:")
print(f"  ➤ Variables in weights but missing from segment scores: {missing_in_segment}")
print(f"  ➤ Variables in segment scores but not in weights: {extra_in_segment}")



# Convert to DataFrame
out_df = pd.DataFrame(records)

from collections import Counter
conf_counter = Counter(out_df["confidence"])
print(conf_counter)

# Normalize within each precinct
out_df["normalized_score"] = (
    out_df.groupby(["county_name", "precinct_num"])["score"]
    .transform(lambda x: (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else 0.5)
)

# Save output
Path("output").mkdir(exist_ok=True)
out_df.to_csv("output/precinct_candidate_scores_with_confidence_co.csv", index=False)
print("✅ Saved to output/precinct_candidate_scores_with_confidence_co.csv")


