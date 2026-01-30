#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--cbg-features", required=True,
                    help="Output of 0_build_state_cbg_features.py (parquet)")
    ap.add_argument("--voting-csv", required=True,
                    help="State block-group voting CSV (e.g., bg-2020-RLCR_CO.csv)")
    ap.add_argument("--out-csv", default="data/cbg/block_level_census_voting_state.csv")
    args = ap.parse_args()

    st = args.state.upper()
    cbg = pd.read_parquet(args.cbg_features)
    voting = pd.read_csv(args.voting_csv)

    # normalize block_group id in voting (like your Stata code)
    voting["block_group"] = (
        voting["bg_GEOID"].astype(float).astype(int).astype(str).str.zfill(12)
    )

    # Merge 1:1 on block_group
    df = cbg.merge(voting, on="block_group", how="inner")

    # Compute voting metrics: adapt your existing Python CO script
    candidate_cols = [
        "G20PRERTRU","G20PREDBID","G20PRELJOR","G20PREGHAW",
        "G20PRECBLA","G20PREUWES","G20PREOOTH"
    ]
    for c in candidate_cols:
        if c in df.columns:
            df[c] = df[c].fillna(0)
    df["total_votes"] = df[candidate_cols].sum(axis=1)
    df["turnout"] = df["total_votes"] / df["bg_population"]
    df["dem_share"] = df["G20PREDBID"] / (df["G20PREDBID"] + df["G20PRERTRU"])

    # Terciles (xtile) like your Python CO script
    xtile_vars = [
        "median_age_1","n_65_plus_1","latino_1","white_1","black_1",
        "bachelor_plus_1","ssi_1","snap_1","married_1","veteran_1",
        "owner_occupied_1","household_size_1","broadband_1","employed_1",
        "rent_as_perc_income_1","median_income_1","dem_share","urban_index","turnout"
    ]

    for var in xtile_vars:
        cat_col = f"{var}_cat"
        if var not in df.columns or df[var].notna().sum() == 0:
            continue
        try:
            df[cat_col] = pd.qcut(
                df[var], q=3, labels=[1,2,3], duplicates="drop"
            ).astype("float")
        except ValueError:
            if var in ["ssi_1","snap_1"]:
                df[cat_col] = np.nan
                zero_mask = df[var] == 0
                df.loc[zero_mask, cat_col] = 1
                nonzero_mask = df[var] > 0
                try:
                    cut_nonzero = pd.qcut(
                        df.loc[nonzero_mask, var],
                        q=2,
                        labels=[2,3],
                        duplicates="drop",
                    )
                    df.loc[nonzero_mask, cat_col] = cut_nonzero.astype("float")
                except ValueError:
                    pass
            else:
                df[cat_col] = np.nan

    # Rename *_1 and *_cat to final names you use in your pipeline
    rename_map = {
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
        "urban_index_cat": "urban_index",
        "turnout_cat": "perc_voter_turnout",
    }
    df = df.rename(columns=rename_map)

    # Ensure county_name is present and clean
    if "county" in df.columns and "county_name" not in df.columns:
        df["county_name"] = df["county"].apply(lambda s: s.lower().replace(" county","").strip())

    df["state_postal"] = st

    out_path = Path(args.out_csv)
    out_path = out_path.with_name(f"block_level_census_voting_{st}.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"✅ Saved state census+voting → {out_path} (rows={len(df)})")

if __name__ == "__main__":
    main()
