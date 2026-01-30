import pandas as pd

# Load the raw census file
census_path = "src/Colorado/Colorado-Gubernatorial/data/co/block_level_census_voting_co.csv"
df_census = pd.read_csv(census_path)

# Identify 1/2/3 encoded group columns
group_cols = [col for col in df_census.columns if col.startswith("perc_") or col in ["urban_index", "median_income"]]

# Map 1/2/3 into labels
group_labels = []
for col in group_cols:
    if col in df_census.columns and df_census[col].dtype in [int, float]:
        for level in [1, 2, 3]:
            label = f"{['Low', 'Medium', 'High'][level - 1]} % {col.replace('perc_', '').replace('_', ' ').title()}"
            df_census[f"group_{label}"] = (df_census[col] == level).astype(int)
            group_labels.append(f"group_{label}")

# Estimate group sizes based on total voters
for g in group_labels:
    df_census[g] = df_census[g] * df_census["total_votes"]

group_weights = df_census[group_labels].sum().reset_index()
group_weights.columns = ["group", "weight"]
group_weights["group"] = group_weights["group"].str.replace("group_", "")

group_weights.to_parquet("src/Colorado/Colorado-Gubernatorial/data/co/sociodemo_group_weights_co.parquet", index=False)
print("✅ Saved group weights.")
