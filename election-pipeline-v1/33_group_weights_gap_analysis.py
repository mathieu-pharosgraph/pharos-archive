#!/usr/bin/env python3
"""
Step 33: Compute socio-demographic group weights for gap analysis.

For each race_id + stamp, this script:

  - Loads the CBG/voting file from cbg_data.path
  - Filters it to the race geography using cbg_data.scope (state/cd/national)
  - For each socio-demographic variable (perc_white, perc_latino, ...):
      * Uses the tercile-coded column (1/2/3)
      * Maps level 1/2/3 to the canonical group labels from SOCIODEMO_GROUPS
      * Weights each group’s size by total_votes (preferred), or total_pop, or 1 if neither exists
  - Produces a Parquet table with group weights that can be used for:
      * moral foundations gap analysis
      * socio-demo gap weighting
      * aggregate diagnostics

Output:
  - sociodemo_group_weights.parquet in the run directory
"""

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd

from _common import load_race_config


# Same group schema as in other steps
SOCIODEMO_GROUPS = {
    "perc_white": ["Low % white","Average % white","High % white"],
    "perc_latino": ["Low % Latino","Average % Latino","High % Latino"],
    "perc_black": ["Low % Black","Average % Black","High % Black"],
    "median_age": ["Young population","Middle-aged","Older population"],
    "perc_65_plus": ["Low % age 65+","Average % age 65+","High % age 65+"],
    "perc_bachelor_plus": ["Low education","Moderate education","High education"],
    "median_income": ["Low income","Middle income","High income"],
    "perc_ssi": ["Low reliance on SSI","Moderate reliance on SSI","High reliance on SSI"],
    "perc_snap": ["Low SNAP usage","Moderate SNAP usage","High SNAP usage"],
    "perc_married": ["Low % married","Average % married","High % married"],
    "perc_veteran": ["Few veterans","Moderate veteran presence","Many veterans"],
    "perc_employed": ["Low employment","Moderate employment","High employment"],
    "perc_owner_occupied": ["Low ownership","Moderate ownership","High ownership"],
    "household_size": ["Small households","Average households","Large households"],
    "perc_broadband": ["Low broadband access","Moderate broadband access","High broadband access"],
    "rent_as_perc_income": ["Low rent burden","Moderate rent burden","High rent burden"],
    "perc_vote_dem": ["Low Dem support","Moderate Dem support","High Dem support"],
    "urban_index": ["Rural","Mixed","Urban"],
    "perc_voter_turnout": ["Low turnout","Moderate turnout","High turnout"],
}


def filter_cbg_df(df: pd.DataFrame, race: dict, cbg_cfg: dict) -> pd.DataFrame:
    """
    Slice the national CBG DataFrame down to the geography relevant for this race,
    based on cbg_data.scope and race.state.
    """
    scope = cbg_cfg.get("scope", "state" if race.get("state") else "national")
    scope = scope.lower()

    if scope == "national":
        return df

    if scope == "state":
        state = race.get("state")
        state_col = cbg_cfg.get("state_col")
        if not state or not state_col:
            raise RuntimeError("scope=state requires race.state and cbg_data.state_col")
        return df[df[state_col] == state]

    if scope in {"cd", "congressional_district"}:
        state = race.get("state")
        state_col = cbg_cfg.get("state_col")
        cd_col = cbg_cfg.get("cd_col")
        cd_value = cbg_cfg.get("cd_value")
        if not (state and state_col and cd_col is not None and cd_value is not None):
            raise RuntimeError("scope=cd requires race.state, cbg_data.state_col, cbg_data.cd_col, cbg_data.cd_value")
        return df[(df[state_col] == state) & (df[cd_col] == cd_value)]

    raise ValueError(f"Unsupported cbg_data.scope: {scope}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="src/new_race_pipes/configs/races")
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    args = ap.parse_args()

    race = load_race_config(args.config, args.race_id)
    cbg_cfg = race.get("cbg_data")
    if not cbg_cfg:
        raise RuntimeError(f"Race {args.race_id} missing cbg_data in config.")

    cbg_path = Path(cbg_cfg["path"])
    if not cbg_path.exists():
        raise FileNotFoundError(f"CBG/Voting file not found at {cbg_path}")

    run_dir = Path(args.out_root) / args.race_id / args.stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cbg_path)
    df = filter_cbg_df(df, race, cbg_cfg)

    # Choose weight column: total_votes > total_pop > 1
    weight_col = None
    for cand in ["total_votes", "totalvoters", "total_pop"]:
        if cand in df.columns:
            weight_col = cand
            break

    if weight_col:
        df["_weight"] = df[weight_col].fillna(0.0).astype(float)
    else:
        df["_weight"] = 1.0
        print("⚠️ No total_votes/totalvoters/total_pop found; using equal weights per block group.")

    records = []

    for var, labels in SOCIODEMO_GROUPS.items():
        if var not in df.columns:
            continue

        # Ensure we have numeric codes 1/2/3
        try:
            codes = df[var].astype(float)
        except Exception:
            continue

        for level, label in zip([1, 2, 3], labels):
            mask = codes == float(level)
            if mask.any():
                w = float((mask.astype(float) * df["_weight"]).sum())
            else:
                w = 0.0

            records.append({
                "race_id": args.race_id,
                "variable": var,
                "group_label": label,
                "weight": w,
            })

    if not records:
        print("⚠️ No group-level weights could be computed.")
        out_df = pd.DataFrame(columns=["race_id", "variable", "group_label", "weight", "share"])
    else:
        out_df = pd.DataFrame(records)
        total_weight = out_df["weight"].sum()
        if total_weight > 0:
            out_df["share"] = out_df["weight"] / total_weight
        else:
            out_df["share"] = 0.0

    out_path = run_dir / "sociodemo_group_weights.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)

    print(f"✅ Saved socio-demo group weights → {out_path}")
    print(out_df.head())


if __name__ == "__main__":
    main()
