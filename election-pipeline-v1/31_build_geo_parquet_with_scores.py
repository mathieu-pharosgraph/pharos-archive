#!/usr/bin/env python3
"""
Step 31: Build a geospatial parquet (geometry as WKT) with composite scores.

This step:
  - Loads block-group shapefile(s) based on race config:
      * cbg_data.shapefile (if provided), OR
      * cbg_data.shapes_root + race.state (for state/CD races)
  - Loads Step 30 output: precinct_candidate_scores_composite.csv
  - Merges geometry + scores by block_group (precinct id)
  - Converts geometry to WKT
  - Writes a clean Parquet table suitable for Athena / BigQuery

Output:
  <run_dir>/blockgroup_candidate_scores.parquet
"""

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd

from _common import load_race_config, drop_invalid_blocks
import numpy as np

# Mapping from state postal to 2-digit FIPS (as string)
STATE_TO_FIPS = {
    "AL": "01","AK": "02","AZ": "04","AR": "05","CA": "06","CO": "08","CT": "09","DE": "10",
    "DC": "11","FL": "12","GA": "13","HI": "15","ID": "16","IL": "17","IN": "18","IA": "19",
    "KS": "20","KY": "21","LA": "22","ME": "23","MD": "24","MA": "25","MI": "26","MN": "27",
    "MS": "28","MO": "29","MT": "30","NE": "31","NV": "32","NH": "33","NJ": "34","NM": "35",
    "NY": "36","NC": "37","ND": "38","OH": "39","OK": "40","OR": "41","PA": "42","RI": "44",
    "SC": "45","SD": "46","TN": "47","TX": "48","UT": "49","VT": "50","VA": "51","WA": "53",
    "WV": "54","WI": "55","WY": "56",
}


def filter_cbg_df(df: pd.DataFrame, race: dict, cbg_cfg: dict) -> pd.DataFrame:
    scope = (cbg_cfg.get("scope") or ("state" if race.get("state") else "national")).lower()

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
        if not (state and state_col and cd_col and cd_value is not None):
            raise RuntimeError("scope=cd requires race.state, cbg_data.state_col, cbg_data.cd_col, cbg_data.cd_value")
        return df[(df[state_col] == state) & (df[cd_col].astype(str) == str(cd_value).zfill(2))]

    raise ValueError(f"Unsupported cbg_data.scope={scope!r}")


def load_state_shapefile(shapes_root: Path, state_postal: str) -> gpd.GeoDataFrame:
    """Load a state-level TIGER block-group shapefile (unzipped or zip)."""
    st = state_postal.upper()
    if st not in STATE_TO_FIPS:
        raise RuntimeError(f"Unknown state postal '{st}' for shapefile lookup.")
    fips = STATE_TO_FIPS[st]

    # 1) Try unzipped bg20 pattern: .../tl_2020_23_bg20/tl_2020_23_bg20.shp
    dir_unzipped = shapes_root.parent / f"tl_2020_{fips}_bg20"
    shp_unzipped = dir_unzipped / f"tl_2020_{fips}_bg20.shp"
    if shp_unzipped.exists():
        print(f"📍 Loading unzipped shapefile for {st}: {shp_unzipped}")
        return gpd.read_file(shp_unzipped)

    # 2) Try zipped pattern: shapes_root/tl_2020_23_bg.zip
    zip_path = shapes_root / f"tl_2020_{fips}_bg.zip"
    if zip_path.exists():
        # geopandas can read directly from zip://
        print(f"📍 Loading zipped shapefile for {st}: {zip_path}")
        return gpd.read_file(f"zip://{zip_path}")

    raise FileNotFoundError(
        f"Expected shapefile for state {st} (FIPS {fips}) at either "
        f"{shp_unzipped} or {zip_path}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="src/new_race_pipes/configs/races")
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    args = ap.parse_args()

    race_cfg = load_race_config(args.config, args.race_id)
    cbg_cfg = race_cfg.get("cbg_data")
    if not cbg_cfg:
        raise RuntimeError(f"Race {args.race_id} missing cbg_data config.")

    run_dir = Path(args.out_root) / args.race_id / args.stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    composite_path = run_dir / "precinct_candidate_scores_composite.csv"
    if not composite_path.exists():
        raise FileNotFoundError(f"Missing composite scores: {composite_path}")

    # ------------------------------------------------------------------
    # Load composite scores (already filtered to race geography)
    # ------------------------------------------------------------------
    df_scores = pd.read_csv(composite_path)
    df_scores["block_group"] = df_scores["precinct"].astype(str).str.zfill(12)

    # We expect a state_col in cbg_cfg (e.g., "state_postal")
    state_col = cbg_cfg.get("state_col", "state_postal")
    if state_col not in df_scores.columns:
        # if it's not in composite, it might be in the original CBG file only
        # but in our pipeline, Step 29 carried state_postal through, so this should exist
        print(f"⚠️ Column '{state_col}' not found in composite; state filtering may not be available.")

    states = df_scores[state_col].dropna().unique().tolist() if state_col in df_scores.columns else []
    states = [s for s in states if isinstance(s, str) and s.strip()]  # clean

    # ------------------------------------------------------------------
    # Resolve shapefile(s)
    # ------------------------------------------------------------------
    # 1) Allow explicit override via cbg_data.shapefile
    if "shapefile" in cbg_cfg and cbg_cfg["shapefile"]:
        shp_path = Path(cbg_cfg["shapefile"])
        if not shp_path.exists():
            raise FileNotFoundError(f"Missing shapefile: {shp_path}")
        print(f"📍 Using explicit shapefile from config: {shp_path}")
        shape_gdf = gpd.read_file(shp_path)
    else:
        # 2) Use state-based TIGER shapefiles via shapes_root
        if not states:
            # Fall back to race_cfg.state if composite has no state column
            cfg_state = race_cfg.get("state")
            if cfg_state:
                states = [cfg_state.upper()]
            else:
                raise RuntimeError(
                    "Cannot infer state(s) for shapefile loading. "
                    "Either ensure the composite has a state column, or set "
                    "cbg_data.shapefile or cbg_data.shapes_root + race.state."
                )

        shapes_root = Path(cbg_cfg.get("shapefile_root", cbg_cfg.get("shapes_root", "data/shapes/tl_2020_bg")))
        print(f"🧭 Using shapefiles for states: {states}")
        gdfs = [load_state_shapefile(shapes_root, st) for st in sorted(states)]
        shape_gdf = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True))

        if "ALAND20" in shape_gdf.columns:
            before = len(shape_gdf)
            shape_gdf = shape_gdf[pd.to_numeric(shape_gdf["ALAND20"], errors="coerce").fillna(0) > 0]
            print(f"[shapefile] kept {len(shape_gdf):,} / {before:,} shapes with ALAND20>0")


    # ------------------------------------------------------------------
    # Normalize GEOID → block_group in shapefile
    # ------------------------------------------------------------------
    possible_cols = ["GEOID", "GEOID20", "geoid", "GEOID10", "block_group"]
    geo_col = None
    for c in possible_cols:
        if c in shape_gdf.columns:
            geo_col = c
            break
    if not geo_col:
        raise RuntimeError(f"Could not find GEOID-like column in shapefile. Found: {list(shape_gdf.columns)}")

    shape_gdf["block_group"] = shape_gdf[geo_col].astype(str).str.zfill(12)
    shape_gdf = shape_gdf[["block_group", "geometry"]].drop_duplicates().copy()

    # ------------------------------------------------------------------
    # Load CBG/voting data and filter to this race's geography
    # ------------------------------------------------------------------
    cbg_path = Path(cbg_cfg["path"])
    if not cbg_path.exists():
        raise FileNotFoundError(f"CBG/Voting data not found at {cbg_path}")

    cbg_df = pd.read_csv(cbg_path, low_memory=False)

    # Ensure a block-group key
    id_col = cbg_cfg.get("id_col", "block_group")
    if id_col not in cbg_df.columns:
        raise KeyError(f"cbg_data.id_col='{id_col}' not found in {cbg_path}")
    cbg_df["block_group"] = cbg_df[id_col].astype(str).str.zfill(12)

    # Filter by scope (national / state / cd)
    cbg_df = filter_cbg_df(cbg_df, race_cfg, cbg_cfg)
    cbg_df = drop_invalid_blocks(cbg_df, context="step31")

    # Normalize county_name
    if "county_name" in cbg_df.columns:
        cbg_df["county_name"] = cbg_df["county_name"].astype(str).str.lower().str.strip()
    elif "county" in cbg_df.columns:
        cbg_df["county_name"] = cbg_df["county"].astype(str).str.lower().str.strip()
    else:
        cbg_df["county_name"] = "unknown"

    # Derive totalvoters + turnout (for maps / tables)
    if "total_votes" in cbg_df.columns:
        cbg_df["totalvoters"] = cbg_df["total_votes"]
    else:
        cbg_df["totalvoters"] = np.nan

    if "turnout" in cbg_df.columns:
        cbg_df["totalvoterturnout1"] = cbg_df["turnout"].astype(float)
    else:
        cbg_df["totalvoterturnout1"] = np.nan

    # ------------------------------------------------------------------
    # Merge geometry + CBG attributes + composite scores
    # ------------------------------------------------------------------
    df_scores["block_group"] = df_scores["precinct"].astype(str).str.zfill(12)

    print(f"🧮 Score rows: {len(df_scores)}")
    print(f"🧮 Unique block groups in scores: {df_scores['block_group'].nunique()}")

    geo = shape_gdf.merge(
        cbg_df[["block_group", "county_name", "totalvoters", "totalvoterturnout1"]],
        on="block_group",
        how="left",
    )

    merged = geo.merge(df_scores, on="block_group", how="inner")
    print(f"🔗 Merged rows (geometry + CBG + scores): {len(merged)}")

    # ------------------------------------------------------------------
    # Convert geometry → WKT
    # ------------------------------------------------------------------
    merged["wkt"] = merged["geometry"].apply(lambda geom: geom.wkt if geom is not None else None)
    merged = merged.drop(columns=["geometry"])

    # ------------------------------------------------------------------
    # Write Parquet
    # ------------------------------------------------------------------
    out_path = run_dir / "blockgroup_candidate_scores.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(out_path, index=False)
    print(f"✅ Saved WKT-parquet → {out_path}")
    print(f"   Columns: {list(merged.columns)}")

if __name__ == "__main__":
    main()
