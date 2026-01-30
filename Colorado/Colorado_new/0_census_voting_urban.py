import pandas as pd
import numpy as np

# === Step 1: Load Data ===
print("Loading block-level census and voting data...")

census = pd.read_stata("Census/census_1_2_3_urban_co.dta")
census['block_group'] = (
    census['geo_id'].apply(lambda x: str(int(float(x))).zfill(12))
)

voting = pd.read_csv("voting/bg-2020-RLCR_CO.csv")
voting['block_group'] = (
    voting['bg_GEOID'].apply(lambda x: str(int(float(x))).zfill(12))
)

# === Step 2: Merge ===
df = census.merge(voting, on='block_group', how='inner')

# === Step 3: Clean and Compute Voting Metrics ===
candidate_cols = [
    'G20PRERTRU', 'G20PREDBID',	'G20PRELJOR', 'G20PREGHAW',	'G20PRECBLA', 'G20PREUWES', 'G20PREOOTH'
]
df[candidate_cols] = df[candidate_cols].fillna(0)
df['total_votes'] = df[candidate_cols].sum(axis=1)
df['turnout'] = df['total_votes'] / df['bg_population']
df['dem_share'] = df['G20PREDBID'] / (df['G20PREDBID'] + df['G20PRERTRU'])

# === Step 4: Clean median income and rename _1 variables ===
df['median_income_1'] = df['median_income_1'].where(df['median_income_1'] >= 0, np.nan)
rename_map = {col: col.replace('_1', '') for col in df.columns if col.endswith('_1')}
df = df.rename(columns=rename_map)

# === Step 5: Normalize Census Variables ===
proportion_fields = [
    'n_65_plus', 'latino', 'white', 'black', 'bachelor_plus',
    'ssi', 'snap', 'married', 'veteran', 'owner_occupied',
    'broadband', 'employed'
]
for field in proportion_fields:
    df[field] = (df[field] / df['total_pop'] * 100).round(2)

# === Step 6: xtile Percentile Groups ===
xtile_vars = [
    'median_age', 'n_65_plus', 'latino', 'white', 'black',
    'bachelor_plus', 'ssi', 'snap', 'married', 'veteran',
    'owner_occupied', 'household_size', 'broadband', 'employed',
    'rent_as_perc_income', 'median_income', 'dem_share', 'urban_index', 'turnout'
]
for var in xtile_vars:
    cat_col = f"{var}_cat"

    if var not in df.columns or df[var].notna().sum() == 0:
        continue

    try:
        # First try normal qcut
        cut_result = pd.qcut(df[var], q=3, labels=[1, 2, 3], duplicates='drop')
        df[cat_col] = cut_result.astype(object)
    except ValueError:
        if var in ['ssi', 'snap']:
            # Custom fallback for zero-heavy variables
            df[cat_col] = np.nan  # init fresh each time

            zero_mask = df[var] == 0
            df.loc[zero_mask, cat_col] = 1

            nonzero_mask = df[var] > 0
            try:
                cut_nonzero = pd.qcut(df.loc[nonzero_mask, var], q=2, labels=[2, 3], duplicates='drop')
                df.loc[nonzero_mask, cat_col] = cut_nonzero.astype(object)
            except ValueError:
                df.loc[nonzero_mask, cat_col] = np.nan
        else:
            df[cat_col] = np.nan

column_rename_map = {
    "white_cat": "perc_white",
    "latino_cat": "perc_latino",
    "black_cat": "perc_black",
    "median_age_cat": "median_age",
    "n_65_plus_cat": "perc_65_plus",
    "bachelor_plus_cat": "perc_bachelor_plus",
    "median_income_cat": "median_income",
    "ssi_cat": "perc_ssi",
    "snap_cat": "perc_snap",
    "married_cat": "perc_married",
    "veteran_cat": "perc_veteran",
    "employed_cat": "perc_employed",
    "owner_occupied_cat": "perc_owner_occupied",
    "household_size_cat": "household_size",
    "broadband_cat": "perc_broadband",
    "rent_as_perc_income_cat": "rent_as_perc_income",
    "dem_share_cat": "perc_vote_dem",
    "urban_index": "urban_index",
    "turnout_cat": "perc_voter_turnout"
}

df = df.rename(columns=column_rename_map)

# === Step 8: Export ===
df.to_csv("outputs/block_level_census_voting_co.csv", index=False)
print("✅ Saved: outputs/block_level_census_voting_co.csv")
print(f"✔️  Total matched block groups: {df.shape[0]}")
