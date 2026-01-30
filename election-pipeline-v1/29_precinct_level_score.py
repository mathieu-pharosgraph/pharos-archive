#!/usr/bin/env python3
"""
Step 29: Compute precinct/block-level candidate socio-demographic alignment scores.

This step combines:
  - Block-level CBG/voting data (from cbg_data.path in the race config),
  - Candidate segment scores by socio-demographic subgroup
      (candidate_segment_scores_aggregated.json from Step 26),
  - Candidate-specific socio-demographic variable weights
      (sociodemo_segment_weights.json from Step 27),

to produce a final socio-demographic alignment score for each candidate in each
precinct/block (identified by the CBG id).

For each candidate and each block:
  * For each socio-demographic variable:
      - Look up the block's raw value (e.g., % Latino, median income, etc.)
      - Map that value into a position along the Low / Mid / High spectrum
      - Interpolate between the candidate's L/M/H subgroup scores
      - Weight that contribution by the candidate's variable weight
  * Sum over variables to get a total score
  * Compute a simple confidence = (#vars used) / (#vars with weights)

Outputs (in the run directory):
  - precinct_candidate_scores_sociodemo.csv
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from _common import load_race_config, drop_invalid_blocks


# Socio-demographic variable → subgroup labels (must match SOCIODEMO_GROUPS)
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

# Map from socio-demo tercile variable to underlying raw CBG column in the national file
RAW_COL_MAP = {
    "perc_white": "white",
    "perc_latino": "latino",
    "perc_black": "black",
    "perc_bachelor_plus": "bachelor_plus",
    "median_income": "median_income",
    "ssi_1": "ssi",  # if you still use *_1 names, adjust as needed
    "snap_1": "snap",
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
    "median_age": "median_age",
}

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


def interpolate_three_point(low, mid, high, value):
    """
    Piecewise linear interpolation from three points (low, mid, high) on [0,100].

    We treat:
      - low ~ 0–33,
      - mid ~ around 50,
      - high ~ 66–100.

    Returns a value in [0,1] (low=0, high=1, mid ~ 0.5) unless all three
    subgroup scores are equal, in which case returns 0.5.
    """
    vals = [low, mid, high]
    vmin, vmax = min(vals), max(vals)
    if vmax > vmin:
        low_n, mid_n, high_n = [(v - vmin) / (vmax - vmin) for v in vals]
    else:
        low_n = mid_n = high_n = 0.5

    x = float(value)
    if np.isnan(x):
        return None

    if x <= 33:
        return low_n
    if x >= 66:
        return high_n
    if x <= 50:
        # between low and mid
        return low_n + (mid_n - low_n) * ((x - 33.0) / (50.0 - 33.0))
    # between mid and high
    return mid_n + (high_n - mid_n) * ((x - 50.0) / (66.0 - 50.0))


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

    block_path = Path(cbg_cfg["path"])
    id_col = cbg_cfg.get("id_col", "block_group")
    county_col = cbg_cfg.get("county_col", "county")

    run_dir = Path(args.out_root) / args.race_id / args.stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    segment_scores_path = run_dir / "candidate_segment_scores_aggregated.json"
    weights_path = run_dir / "sociodemo_variable_weights.json"
    if not segment_scores_path.exists():
        raise FileNotFoundError(f"Missing segment scores: {segment_scores_path}")
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing socio-demo variable weights: {weights_path}")

    # Load CBG data & filter to relevant geography
    cbg_df = pd.read_csv(block_path)
    cbg_df = filter_cbg_df(cbg_df, race, cbg_cfg)
    cbg_df = drop_invalid_blocks(cbg_df, context="step29")

    cbg_df[id_col] = cbg_df[id_col].astype(str)

    if county_col not in cbg_df.columns and "county" in cbg_df.columns:
        cbg_df[county_col] = cbg_df["county"]

    # Load segment scores: candidate -> var -> subgroup_label -> score
    with segment_scores_path.open("r", encoding="utf-8") as f:
        segment_scores = json.load(f)

    # Load variable weights (list of {candidate, weights: {var: {weight: ...}}})
    with weights_path.open("r", encoding="utf-8") as f:
        weights_list = json.load(f)

    candidate_weights = {}
    for entry in weights_list:
        cand = entry.get("candidate")
        if not cand:
            continue
        wmap = {}
        for var, info in (entry.get("weights") or {}).items():
            try:
                wmap[var] = float(info.get("weight", 0.0))
            except Exception:
                continue
        candidate_weights[cand] = wmap

    # Debug: vars present in weights but missing in CBG raw columns
    all_weight_vars = set()
    for w in candidate_weights.values():
        all_weight_vars |= set(w.keys())
    missing_in_cbg = sorted(v for v in all_weight_vars if RAW_COL_MAP.get(v) not in cbg_df.columns)
    if missing_in_cbg:
        print("\n📉 Variables in weights but missing in CBG data:")
        for v in missing_in_cbg:
            print(f"  - {v}")

    records = []

    # Main loop over candidates and blocks
    for cand, var_weights in candidate_weights.items():
        cand_segs = segment_scores.get(cand, {})
        print(f"\n📊 Scoring candidate: {cand} (vars: {list(var_weights.keys())})")

        for _, row in cbg_df.iterrows():
            precinct_id = row[id_col]
            county = row.get(county_col, "unknown")

            total_score = 0.0
            matched_vars = 0
            total_vars = len(var_weights) if var_weights else 0

            for var, w in var_weights.items():
                if w <= 0:
                    continue

                raw_col = RAW_COL_MAP.get(var)
                if not raw_col or raw_col not in cbg_df.columns:
                    continue

                try:
                    value = float(row[raw_col])
                except Exception:
                    continue

                sub_scores = cand_segs.get(var) or {}
                labels = SOCIODEMO_GROUPS.get(var, [])
                if len(labels) != 3:
                    continue
                low_label, mid_label, high_label = labels

                low = sub_scores.get(low_label)
                mid = sub_scores.get(mid_label)
                high = sub_scores.get(high_label)
                if low is None or mid is None or high is None:
                    continue

                interp = interpolate_three_point(low, mid, high, value)
                if interp is None:
                    continue

                total_score += w * interp
                matched_vars += 1

            confidence = round(matched_vars / total_vars, 3) if total_vars > 0 else 0.0
            records.append({
                "county": county,
                "precinct": precinct_id,
                "candidate": cand,
                "score": round(total_score, 4),
                "confidence": confidence,
            })

    out_df = pd.DataFrame(records)

    # Normalize scores within precinct (per-candidate comparison)
    def _normalize_series(s: pd.Series) -> pd.Series:
        if s.empty:
            return s
        vmax, vmin = s.max(), s.min()
        if vmax > vmin:
            return (s - vmin) / (vmax - vmin)
        # all equal; assign neutral 0.5
        return pd.Series([0.5] * len(s), index=s.index)

    out_df["normalized_score"] = (
        out_df.groupby(["county", "precinct"])["score"].transform(_normalize_series)
    )

    # Confidence distribution
    conf_counts = Counter(out_df["confidence"])
    print("\nConfidence distribution (fraction of vars matched):")
    for c, n in sorted(conf_counts.items()):
        print(f"  {c}: {n}")

    out_path = run_dir / "precinct_candidate_scores_sociodemo.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"✅ Saved precinct-level socio-demo scores → {out_path} (rows={len(out_df)})")


if __name__ == "__main__":
    main()
