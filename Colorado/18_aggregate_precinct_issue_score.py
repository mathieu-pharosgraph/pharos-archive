import json
import pandas as pd
from pathlib import Path

# === Paths ===
PRECINCT_PATH = Path("socio_demo_politics_precinct_final.dta")
POSITION_PATH = Path("outputs/precinct_issue_position_scores.json")
IMPORTANCE_PATH = Path("outputs/issue_importance_by_group.json")
OUTPUT_PATH = Path("outputs/precinct_issue_alignment.json")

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

# === Load data ===
precinct_df = pd.read_stata(PRECINCT_PATH)
with POSITION_PATH.open() as f:
    position_scores = json.load(f)
with IMPORTANCE_PATH.open() as f:
    importance_scores = json.load(f)

# === Cap weights for urban_index and perc_vote_dem
MAX_WEIGHTS = {
    "urban_index": 0.2,
    "perc_vote_dem": 0.3
}

for issue, weights in importance_scores.items():
    for dim in MAX_WEIGHTS:
        if dim in weights and weights[dim] > MAX_WEIGHTS[dim]:
            weights[dim] = MAX_WEIGHTS[dim]

# Optional: renormalize weights after capping
for issue, weights in importance_scores.items():
    total = sum(weights.values())
    if total > 0:
        for dim in weights:
            weights[dim] /= total


# === Get all issues and all cluster labels ===
issues = list(position_scores.keys())
clusters_by_issue = {
    issue: list(position_scores[issue].keys()) for issue in issues
}

# === Build output ===
precinct_outputs = []

for _, row in precinct_df.iterrows():
    precinct_id = row.get("precinct_code") or row.get("precinct_num")
    county = row.get("county_name") or row.get("county")

    issue_salience = {}
    issue_position_support = {}

    for issue in issues:
        salience = 0.0
        total_importance_weight = 0.0
        for group_key, issue_importance in importance_scores.items():
            importance = issue_importance.get(issue, 0.0)
            try:
                dim, group_name = group_key.split(": ")
                print(f"{dim}: {row.get(dim)}", flush=True)

                if dim not in row:
                    continue
                group_value = int(row[dim]) if pd.notnull(row[dim]) else None
                group_index = SOCIODEMO_GROUPS[dim].index(group_name)
                group_weight = 1 if group_value == group_index + 1 else 0

                salience += group_weight * importance
                total_importance_weight += group_weight
            except Exception:
                continue

        issue_salience[issue] = salience / total_importance_weight if total_importance_weight > 0 else 0.0

        cluster_scores = {}
        for cluster_label in clusters_by_issue[issue]:
            group_support = position_scores[issue][cluster_label]
            support = 0.0
            total_weight = 0.0

            for group_key, score in group_support.items():
                try:
                    dim, group_name = group_key.split(": ")
                    if dim not in row:
                        continue
                    group_index = [0, 1, 2][SOCIODEMO_GROUPS[dim].index(group_name)]
                    group_weight = 1 if row[dim] == group_index + 1 else 0
                    support += group_weight * score
                    total_weight += group_weight
                except Exception:
                    continue

            cluster_scores[cluster_label] = support / total_weight if total_weight > 0 else 0.0

        issue_position_support[issue] = cluster_scores

    precinct_outputs.append({
        "county": county,
        "precinct": precinct_id,
        "issue_salience": issue_salience,
        "issue_position_support": issue_position_support
    })

# === Save ===
with OUTPUT_PATH.open("w") as f:
    json.dump(precinct_outputs, f, indent=2)

print(f"✅ Saved precinct-level issue salience and position support to: {OUTPUT_PATH}")
