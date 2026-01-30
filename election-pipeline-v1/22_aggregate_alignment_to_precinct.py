#!/usr/bin/env python3
"""
Step 22: Aggregate candidate × issue × block-level alignment scores
into candidate × precinct/block scores using softmax.

Inputs (per race_id + stamp):
  - candidate_issue_block_scores.csv  (Step 21)
  - CBG file from cbg_data.path in race config (national-tercile file)

Outputs:
  - precinct_candidate_scores_from_alignment_softmax.csv

Softmax scoring is:
    softmax_i = exp(T * adjusted_score_i) / sum_j exp(T * adjusted_score_j)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _common import load_race_config, drop_invalid_blocks


# === Hyperparameters ===
BIAS_WEIGHT = 0.25          # Optional dem_share bias (not applied unless desired)
TEMPERATURE = 4.0
VIABILITY_THRESHOLD = 0.01  # minimum adjusted score to participate

def filter_cbg_df(df: pd.DataFrame, race: dict, cbg_cfg: dict) -> pd.DataFrame:
    """
    Slice the national CBG dataframe down to the geography relevant
    for this race, based on cbg_cfg.scope and race.state.

    scope:
      - 'national' (or missing): keep all
      - 'state': filter by state_col == race.state
      - 'cd': filter by state_col == race.state AND cd_col == cd_value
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

def softmax(x, temperature=TEMPERATURE):
    """Numerically stable softmax."""
    x = np.array(x, dtype=float)
    if np.all(np.isnan(x)) or len(x) == 0:
        return x
    mask = ~np.isnan(x)
    if mask.sum() == 0:
        return x
    xm = x[mask]
    m = np.max(xm)
    e = np.exp(temperature * (xm - m))
    out = np.zeros_like(x)
    out[mask] = e / e.sum()
    out[~mask] = np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="src/new_race_pipes/configs/races")
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    args = ap.parse_args()

    # Load race config
    race = load_race_config(args.config, args.race_id)
    cbg_cfg = race.get("cbg_data")
    if not cbg_cfg:
        raise RuntimeError(f"Race {args.race_id} missing cbg_data config.")

    block_path = Path(cbg_cfg["path"])
    id_col = cbg_cfg.get("id_col", "block_group")
    state_col = cbg_cfg.get("state_col")
    county_col = cbg_cfg.get("county_col", "county")
    cd_col = cbg_cfg.get("cd_col")
    cd_value = cbg_cfg.get("cd_value")

    run_dir = Path(args.out_root) / args.race_id / args.stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    alignment_csv = run_dir / "candidate_issue_block_scores.csv"
    if not alignment_csv.exists():
        raise FileNotFoundError(f"Missing Step 21 output: {alignment_csv}")

    # Load alignment scores
    df = pd.read_csv(alignment_csv)

    # Load national CBG data
    cbg_df = pd.read_csv(block_path)
    cbg_df = filter_cbg_df(cbg_df, race, cbg_cfg)
    cbg_df = drop_invalid_blocks(cbg_df, context="step22")


    # Ensure consistent naming
    if county_col not in cbg_df.columns and "county" in cbg_df.columns:
        cbg_df[county_col] = cbg_df["county"]

    # Merge dem_share into alignment scores
    cbg_df[id_col] = cbg_df[id_col].astype(str)
    df["precinct"] = df["precinct"].astype(str)

    merged = df.merge(
        cbg_df[[id_col, "dem_share"]],
        left_on="precinct",
        right_on=id_col,
        how="left"
    )

    # === Apply optional dem_share bias (currently disabled by default) ===
    # merged["adjusted_score"] = merged["score"] + BIAS_WEIGHT * merged["dem_share"]
    merged["adjusted_score"] = merged["score"]

    # === Drop very small scores (viability threshold) ===
    merged.loc[merged["adjusted_score"] < VIABILITY_THRESHOLD, "adjusted_score"] = np.nan

    # === Compute softmax per precinct ===
    merged["softmax_score"] = (
        merged.groupby("precinct")["adjusted_score"]
              .transform(lambda x: softmax(x.values))
    )

    # === Output ===
    out_path = run_dir / "precinct_candidate_scores_from_alignment_softmax.csv"
    merged.to_csv(out_path, index=False)
    print(f"✅ Saved precinct candidate alignment scores → {out_path} (rows={len(merged)})")


if __name__ == "__main__":
    main()
