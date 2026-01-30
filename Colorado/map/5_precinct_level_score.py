import pandas as pd
import json
import pyreadstat
from pathlib import Path

# === Load precinct-level socio-demo data ===
precinct_file = "socio_demo_politics_precinct_final.dta"
df, meta = pyreadstat.read_dta(precinct_file)
df["precinct_num"] = df["precinct_num"].astype(str).str.zfill(3)

# === Load LLM-derived segment scores and variable weights ===
with open("candidate_segment_scores_aggregated.json") as f:
    segment_scores = json.load(f)

with open("sociodemo_variable_weights.json") as f:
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
            if var not in df.columns or var not in subgroup_label_map:
                continue

            try:
                code = int(row[var])
            except:
                continue

            subgroup_label = subgroup_label_map[var].get(code)
            if not subgroup_label:
                continue

            subgroup_scores = candidate_scores.get(var, {})
            score = subgroup_scores.get(subgroup_label)

            if score is not None:
                total_score += w_info["weight"] * score
                matched_vars += 1
            # Optional debug
            else:
                print(f"[MISSING] candidate={candidate}, var={var}, code={code}, subgroup_label={subgroup_label}")

        confidence = round(matched_vars / total_vars, 3) if total_vars > 0 else 0.0

        records.append({
            "county_name": row["county_name"],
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
out_df.to_csv("output/precinct_candidate_scores_with_confidence.csv", index=False)
print("✅ Saved to output/precinct_candidate_scores_with_confidence.csv")


