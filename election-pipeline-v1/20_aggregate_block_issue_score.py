#!/usr/bin/env python3
"""
Step 20: Aggregate block/precinct-level issue salience and position support.

Inputs (per race_id + stamp):
  - issue_position_group_scores.json  (Step 18)
      { issue: { cluster_label: { "dim: group": score, ... }, ... }, ... }

  - issue_importance_by_group.json    (Step 19)
      { "dim: group": { issue: importance, ... }, ... }

  - CBG/Voting CSV from cbg_data.path in race config
      columns:
        - id_col       (e.g. 'block_group')
        - county_col   (e.g. 'county_name')
        - state_col    (if scope=state or scope=cd)
        - cd_col       (if scope=cd)
        - one column per socio-demo dimension:
          'perc_white','perc_latino','perc_black','median_age','perc_65_plus',
          'perc_bachelor_plus','median_income','perc_ssi','perc_snap',
          'perc_married','perc_veteran','perc_employed','perc_owner_occupied',
          'household_size','perc_broadband','rent_as_perc_income',
          'perc_vote_dem','urban_index','perc_voter_turnout'
        Each of those tercile columns should be coded as {1,2,3}.

Output:
  - block_issue_alignment.json
      [
        {
          "county": "<county>",
          "precinct": "<block/precinct id>",
          "issue_salience": { issue: salience_score, ... },
          "issue_position_support": {
            issue: { cluster_label: support_score, ... },
            ...
          }
        },
        ...
      ]
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from _common import load_race_config, drop_invalid_blocks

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
    "perc_broadband": ["Low broadband access","Moderate access","High broadband access"],
    "rent_as_perc_income": ["Low rent burden","Moderate rent burden","High rent burden"],
    "perc_vote_dem": ["Low Dem support","Moderate Dem support","High Dem support"],
    "urban_index": ["Rural","Mixed","Urban"],
    "perc_voter_turnout": ["Low turnout","Moderate turnout","High turnout"],
}

def filter_cbg_df(df: pd.DataFrame, race: dict, cbg_cfg: dict) -> pd.DataFrame:
    scope = cbg_cfg.get("scope", "state" if race.get("state") else "national")
    scope = scope.lower()

    if scope == "national":
        return df

    if scope == "state":
        state = race.get("state")
        state_col = cbg_cfg.get("state_col")
        if not state or not state_col:
            raise RuntimeError(f"scope=state requires race.state and cbg_data.state_col")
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
    ap.add_argument("--config", default="src/new_race_pipes/configs/races",
                    help="Race config file or directory (per-race YAML).")
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    args = ap.parse_args()

    # Load race + cbg config
    race = load_race_config(args.config, args.race_id)
    cbg_cfg = race.get("cbg_data")
    if not cbg_cfg:
        raise RuntimeError(
            f"Race {args.race_id} has no 'cbg_data' section; add one to use Step 20."
        )

    block_path = Path(cbg_cfg["path"])
    id_col = cbg_cfg.get("id_col", "block_group")
    county_col = cbg_cfg.get("county_col", "county_name")

    run_dir = Path(args.out_root) / args.race_id / args.stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    position_path = run_dir / "issue_position_group_scores.json"
    importance_path = run_dir / "issue_importance_by_group.json"
    output_path = run_dir / "block_issue_alignment.json"

    # Guards
    if not block_path.exists():
        raise FileNotFoundError(f"CBG/Voting data not found: {block_path}")
    if not position_path.exists():
        raise FileNotFoundError(f"Missing Step 18 output: {position_path}")
    if not importance_path.exists():
        raise FileNotFoundError(f"Missing Step 19 output: {importance_path}")

    # Load
    block_df = pd.read_csv(block_path)
    block_df = filter_cbg_df(block_df, race, cbg_cfg)
    block_df = drop_invalid_blocks(block_df, context="step20")


    with position_path.open("r", encoding="utf-8") as f:
        position_scores = json.load(f)
    with importance_path.open("r", encoding="utf-8") as f:
        importance_scores = json.load(f)

    issues = list(position_scores.keys())
    clusters_by_issue = {issue: list(position_scores[issue].keys()) for issue in issues}

    outputs = []

    for _, row in block_df.iterrows():
        precinct_id = row.get(id_col)
        county = row.get(county_col)

        issue_salience = {}
        issue_position_support = {}

        for issue in issues:
            # ---- Issue salience for this block ----
            salience = 0.0
            total_importance_weight = 0.0

            # importance_scores: "dim: group" → { issue: importance, ... }
            for group_key, issue_importance in importance_scores.items():
                importance = float(issue_importance.get(issue, 0.0))
                if importance <= 0.0:
                    continue
                try:
                    dim, group_name = group_key.split(": ", 1)
                except ValueError:
                    continue
                if dim not in row:
                    continue
                if pd.isna(row[dim]):
                    continue
                try:
                    group_index = SOCIODEMO_GROUPS[dim].index(group_name)
                except (KeyError, ValueError):
                    continue

                group_value = int(row[dim])
                if group_value == group_index + 1:
                    salience += importance
                    total_importance_weight += 1.0

            issue_salience[issue] = (
                salience / total_importance_weight if total_importance_weight > 0 else 0.0
            )

            # ---- Issue position support for this block ----
            cluster_scores = {}
            for cluster_label in clusters_by_issue[issue]:
                group_support = position_scores[issue][cluster_label]  # "dim: group" → score
                support = 0.0
                total_weight = 0.0
                for group_key, score in group_support.items():
                    try:
                        dim, group_name = group_key.split(": ", 1)
                    except ValueError:
                        continue
                    if dim not in row:
                        continue
                    if pd.isna(row[dim]):
                        continue
                    try:
                        group_index = SOCIODEMO_GROUPS[dim].index(group_name)
                    except (KeyError, ValueError):
                        continue
                    group_value = int(row[dim])
                    if group_value == group_index + 1:
                        support += float(score)
                        total_weight += 1.0
                cluster_scores[cluster_label] = (
                    support / total_weight if total_weight > 0 else 0.0
                )

            issue_position_support[issue] = cluster_scores

        outputs.append(
            {
                "county": county,
                "precinct": precinct_id,
                "issue_salience": issue_salience,
                "issue_position_support": issue_position_support,
            }
        )

    output_path.write_text(json.dumps(outputs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"✅ Saved block/precinct-level issue salience and position support → {output_path}")

if __name__ == "__main__":
    main()
