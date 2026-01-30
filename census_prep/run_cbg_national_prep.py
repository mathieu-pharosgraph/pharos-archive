#!/usr/bin/env python3
"""
Run full CBG prep pipeline for ALL (or selected) states, using:

- NHGIS ds267 block-group tables (0003, 0004, 0005)
- RUCC 2023
- National block-group voting file: bg-2020-RLCR.csv
- National CD118 + CD119 block equivalency files

Outputs:
- data/census/processed/block_level_census_voting_<ST>.csv      (per-state RAW)
- data/cbg/block_level_census_voting_us_raw.csv                 (national RAW)
- data/crosswalks/derived/block_to_cd119.csv                    (block_group → cd119)
- data/cbg/block_level_census_voting_us_with_cd.csv             (national with cd119 + NATIONAL terciles)
"""

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

# ------------------- state ↔ FIPS mapping -------------------

STATE_TO_FIPS = {
    "AL": 1, "AK": 2, "AZ": 4, "AR": 5, "CA": 6, "CO": 8, "CT": 9, "DE": 10,
    "FL": 12, "GA": 13, "HI": 15, "ID": 16, "IL": 17, "IN": 18, "IA": 19,
    "KS": 20, "KY": 21, "LA": 22, "ME": 23, "MD": 24, "MA": 25, "MI": 26,
    "MN": 27, "MS": 28, "MO": 29, "MT": 30, "NE": 31, "NV": 32, "NH": 33,
    "NJ": 34, "NM": 35, "NY": 36, "NC": 37, "ND": 38, "OH": 39, "OK": 40,
    "OR": 41, "PA": 42, "RI": 44, "SC": 45, "SD": 46, "TN": 47, "TX": 48,
    "UT": 49, "VT": 50, "VA": 51, "WA": 53, "WV": 54, "WI": 55, "WY": 56,
    "DC": 11,
}

US_STATES_50 = list(STATE_TO_FIPS.keys())

# ------------------- small helpers -------------------

def clean_county(s: str) -> str:
    if not isinstance(s, str):
        return s
    s = s.lower()
    s = s.replace(" county", "")
    return s.strip()

# ===================== NHGIS + RUCC =====================

def load_ds0003(nhgis3: Path, state: str) -> pd.DataFrame:
    df = pd.read_csv(nhgis3, low_memory=False)
    df = df[df["STUSAB"] == state]

    df["total_pop"] = df["ASN1E001"]
    df["white_1"] = df["ASN2E002"]
    df["black_1"] = df["ASN2E003"]
    df["bachelor_plus_1"] = df["ASP3E022"] + df["ASP3E023"] + df["ASP3E024"] + df["ASP3E025"]
    df["median_income_1"] = df["ASQPE001"]
    df["ssi_1"] = df["ASQ8E002"]
    df["snap_1"] = df["ASROE002"]
    df["married_1"] = df["ASPPE004"] + df["ASPPE013"]
    df["veteran_1"] = df["ASSHE002"]
    df["owner_occupied_1"] = df["ASS9E002"]
    df["household_size_1"] = df["ASTXE001"]
    df["broadband_1"] = df["ASWTM001"]
    df["employed_1"] = df["ASSRE004"]
    df["rent_as_perc_income_1"] = (
        df["ASVHE008"] + df["ASVHE009"] + df["ASVHE010"]
    ) / df["ASVHE001"]

    for col in [
        "white_1","black_1","bachelor_plus_1","median_income_1","ssi_1","snap_1",
        "married_1","veteran_1","owner_occupied_1","household_size_1",
        "broadband_1","employed_1","rent_as_perc_income_1"
    ]:
        df[col] = df[col].fillna(0)

    keep_cols = [
        "GISJOIN","STUSAB","COUNTY",
        "GEO_ID",
        "total_pop",
        "white_1","black_1","bachelor_plus_1","median_income_1",
        "ssi_1","snap_1","married_1","veteran_1","owner_occupied_1",
        "household_size_1","broadband_1","employed_1","rent_as_perc_income_1",
    ]
    return df[keep_cols].copy()

def load_ds0004(nhgis4: Path, state: str) -> pd.DataFrame:
    df = pd.read_csv(nhgis4, low_memory=False)
    df = df[df["STUSAB"] == state]
    df["latino_1"] = (df["ASQHM004"] + df["ASQHM026"] + df["ASQHM048"]).fillna(0)
    return df[["GISJOIN","latino_1"]].copy()

def load_ds0005(nhgis5: Path, state: str) -> pd.DataFrame:
    df = pd.read_csv(nhgis5, low_memory=False)
    df = df[df["STUSAB"] == state]
    df["median_age_1"] = df["ASNRE001"]
    df["n_65_plus_1"] = (
        df["ASNQE044"] + df["ASNQE045"] + df["ASNQE046"] + df["ASNQE047"] +
        df["ASNQE048"] + df["ASNQE049"] +
        df["ASNQE020"] + df["ASNQE021"] + df["ASNQE022"] + df["ASNQE023"] +
        df["ASNQE024"] + df["ASNQE025"]
    ) / df["ASNQE001"]
    df["n_65_plus_1"] = df["n_65_plus_1"].fillna(0)
    return df[["GISJOIN","median_age_1","n_65_plus_1"]].copy()

def attach_rucc(rucc_path: Path, state: str) -> pd.DataFrame:
    ru = pd.read_csv(rucc_path, low_memory=False, encoding="latin1")

    ru["County_Name"] = (
        ru["County_Name"]
        .astype(str)
        .str.lower()
        .str.replace(" county", "", regex=False)
        .str.strip()
    )
    ru["State"] = ru["State"].astype(str).str.upper()

    ru = ru[(ru["State"] == state.upper()) & (ru["Attribute"] == "RUCC_2023")]

    ru["rucc_code"] = (
        ru["Value"]
        .astype(str)
        .str.extract(r"(\d+)")
        .astype(float)
    )

    ru["urban_index"] = np.nan
    ru.loc[ru["rucc_code"] <= 5, "urban_index"] = 1
    ru.loc[ru["rucc_code"].between(6, 8, inclusive="both"), "urban_index"] = 2
    ru.loc[ru["rucc_code"] >= 9, "urban_index"] = 3

    ru = ru.rename(columns={"County_Name": "county"})
    return ru[["county","State","urban_index"]].rename(columns={"State": "state"}).copy()

def build_state_cbg_features(
    nhgis3: Path, nhgis4: Path, nhgis5: Path, rucc: Path, state: str
) -> pd.DataFrame:
    st = state.upper()
    d3 = load_ds0003(nhgis3, st)
    d4 = load_ds0004(nhgis4, st)
    d5 = load_ds0005(nhgis5, st)

    df = d3.merge(d4, on="GISJOIN", how="inner")
    df = df.merge(d5, on="GISJOIN", how="inner")

    geo_col = None
    for cand in ["GEO_ID", "GEOID", "GEOID20", "GEOID2"]:
        if cand in df.columns:
            geo_col = cand
            break
    if geo_col is None:
        raise RuntimeError("Cannot find GEO_ID/GEOID/GEOID20/GEOID2 in NHGIS ds0003; adjust script.")

    df["geo_id"] = (
        df[geo_col]
        .astype(str)
        .str.replace("^.*US", "", regex=True)
        .str.strip()
    )
    df["block_group"] = df["geo_id"].astype(str).str.zfill(12)

    df["county"] = df["COUNTY"].apply(clean_county)
    df["state_postal"] = st

    ru = attach_rucc(rucc, st)
    df = df.merge(ru, on="county", how="left")

    keep_cols = [
        "block_group","state_postal","county","total_pop",
        "white_1","black_1","latino_1","bachelor_plus_1","median_income_1",
        "ssi_1","snap_1","married_1","veteran_1","owner_occupied_1",
        "household_size_1","broadband_1","employed_1","rent_as_perc_income_1",
        "median_age_1","n_65_plus_1","urban_index",
    ]
    return df[keep_cols].copy()

# ===================== voting (RAW, no terciles here) =====================

def build_state_census_voting_raw(features: pd.DataFrame, voting_df: pd.DataFrame, state: str) -> pd.DataFrame:
    st = state.upper()
    v = voting_df.copy()

    v["block_group"] = (
        v["bg_GEOID"]
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(12)
    )

    df = features.merge(v, on="block_group", how="inner")

    candidate_cols = [
        "G20PRERTRU","G20PREDBID","G20PRELJOR","G20PREOWRI",
        "G20PREGHAW","G20PRECBLA","G20PREUWES","G20PREOOTH",
    ]
    for c in candidate_cols:
        if c in df.columns:
            df[c] = df[c].fillna(0)

    df["total_votes"] = df[candidate_cols].sum(axis=1)
    df["turnout"] = df["total_votes"] / df["bg_population"]
    df["dem_share"] = df["G20PREDBID"] / (df["G20PREDBID"] + df["G20PRERTRU"])

    # Keep raw numeric fields; no qcut here
    df["state_postal"] = st
    if "county_name" not in df.columns and "county" in df.columns:
        df["county_name"] = df["county"].apply(clean_county)

    return df

# ===================== NATIONAL TERCILES =====================

NATIONAL_TERCILE_VARS = [
    "median_age_1","n_65_plus_1","latino_1","white_1","black_1",
    "bachelor_plus_1","ssi_1","snap_1","married_1","veteran_1",
    "owner_occupied_1","household_size_1","broadband_1","employed_1",
    "rent_as_perc_income_1","median_income_1","dem_share","turnout",
]

def apply_national_terciles(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute NATIONAL terciles for each var in NATIONAL_TERCILE_VARS.
    - Clean ±inf
    - Drop absurd negatives (e.g. -666666666 NHGIS sentinels)
    - Use qcut over the entire national distribution
    - Fill NaNs with neutral category 2
    """
    for var in NATIONAL_TERCILE_VARS:
        if var not in df.columns:
            continue

        s = df[var]

        # Clean infinities
        clean = s.replace([np.inf, -np.inf], np.nan)

        # Drop NHGIS sentinel negatives (very conservative threshold)
        clean = clean.where(clean >= -1e6, np.nan)

        clean_no_na = clean.dropna()
        if clean_no_na.nunique() < 3:
            # Too few unique values; assign neutral 2
            df[f"{var}_cat"] = 2.0
            continue

        try:
            cats = pd.qcut(clean_no_na, q=3, labels=[1,2,3], duplicates="drop")
            cats = cats.astype(float)
        except Exception:
            df[f"{var}_cat"] = 2.0
            continue

        df[f"{var}_cat"] = 2.0  # neutral default
        df.loc[clean_no_na.index, f"{var}_cat"] = cats

    rename_map = {
        "white_1_cat": "perc_white",
        "latino_1_cat": "perc_latino",
        "black_1_cat": "perc_black",
        "median_age_1_cat": "median_age",
        "n_65_plus_1_cat": "perc_65_plus",
        "bachelor_plus_1_cat": "perc_bachelor_plus",
        "median_income_1_cat": "median_income",
        "ssi_1_cat": "perc_ssi",
        "snap_1_cat": "perc_snap",
        "married_1_cat": "perc_married",
        "veteran_1_cat": "perc_veteran",
        "employed_1_cat": "perc_employed",
        "owner_occupied_1_cat": "perc_owner_occupied",
        "household_size_1_cat": "household_size",
        "broadband_1_cat": "perc_broadband",
        "rent_as_perc_income_1_cat": "rent_as_perc_income",
        "dem_share_cat": "perc_vote_dem",
        "turnout_cat": "perc_voter_turnout",
        # urban_index remains RUCC-based (1/2/3) – no qcut
    }
    df = df.rename(columns=rename_map)

    return df

# ===================== CD118 + CD119 → cd119 =====================

def build_block_to_cd119(cd118_path: Path, cd119_path: Path, out_path: Path):
    BLOCK_COL_118 = "GEOID"
    CD_COL_118    = "CDFP"
    BLOCK_COL_119 = "GEOID"
    CD_COL_119    = "CDFP"

    df118 = pd.read_csv(cd118_path, sep=",", dtype=str, low_memory=False)
    df119 = pd.read_csv(cd119_path, sep=",", dtype=str, low_memory=False)

    if BLOCK_COL_118 not in df118.columns or CD_COL_118 not in df118.columns:
        raise RuntimeError(
            f"CD118 file missing expected columns {BLOCK_COL_118}, {CD_COL_118}; got {df118.columns[:10]}"
        )
    if BLOCK_COL_119 not in df119.columns or CD_COL_119 not in df119.columns:
        raise RuntimeError(
            f"CD119 file missing expected columns {BLOCK_COL_119}, {CD_COL_119}; got {df119.columns[:10]}"
        )

    df118["block_geoid"] = df118[BLOCK_COL_118].str.strip()
    df118["block_group"] = df118["block_geoid"].str.replace("^US", "", regex=True).str.slice(0, 12)
    df118["cd118"] = df118[CD_COL_118].str.strip()

    df119["block_geoid"] = df119[BLOCK_COL_119].str.strip()
    df119["block_group"] = df119["block_geoid"].str.replace("^US", "", regex=True).str.slice(0, 12)
    df119["cd119_override"] = df119[CD_COL_119].str.strip()

    g118 = (
        df118.groupby(["block_group","cd118"], as_index=False)
             .agg(blocks=("block_geoid","count"))
    )
    idx118 = g118.groupby("block_group")["blocks"].idxmax()
    x118 = g118.loc[idx118, ["block_group","cd118"]].copy()

    g119 = (
        df119.groupby(["block_group","cd119_override"], as_index=False)
             .agg(blocks=("block_geoid","count"))
    )
    idx119 = g119.groupby("block_group")["blocks"].idxmax()
    x119 = g119.loc[idx119, ["block_group","cd119_override"]].copy()

    merged = x118.merge(x119, on="block_group", how="left")
    merged["cd119"] = merged["cd119_override"].fillna(merged["cd118"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged[["block_group","cd119"]].to_csv(out_path, index=False)
    print(f"✅ Built block_to_cd119 crosswalk → {out_path} (rows={len(merged)})")

# ===================== main =====================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nhgis-0003", default="data/census/raw/nhgis0003_ds267_20235_blck_grp.csv")
    ap.add_argument("--nhgis-0004", default="data/census/raw/nhgis0004_ds267_20235_blck_grp.csv")
    ap.add_argument("--nhgis-0005", default="data/census/raw/nhgis0005_ds267_20235_blck_grp.csv")
    ap.add_argument("--rucc", default="data/census/raw/Ruralurbancontinuumcodes2023.csv")
    ap.add_argument("--voting-csv", default="data/voting/bg-2020-RLCR.csv")
    ap.add_argument("--cd118-txt", default="data/crosswalks/raw/National_CD118.txt")
    ap.add_argument("--cd119-txt", default="data/crosswalks/raw/NationalCD119.txt")
    ap.add_argument("--states", nargs="*", default=None,
                    help="2-letter states; default all in STATE_TO_FIPS")
    ap.add_argument("--out-state-dir", default="data/census/processed")
    ap.add_argument("--out-us-raw", default="data/cbg/block_level_census_voting_us_raw.csv")
    ap.add_argument("--out-us-cd", default="data/cbg/block_level_census_voting_us_with_cd.csv")
    ap.add_argument("--out-block-to-cd", default="data/crosswalks/derived/block_to_cd119.csv")
    args = ap.parse_args()

    nhgis3 = Path(args.nhgis_0003)
    nhgis4 = Path(args.nhgis_0004)
    nhgis5 = Path(args.nhgis_0005)
    rucc = Path(args.rucc)
    out_state_dir = Path(args.out_state_dir)
    out_state_dir.mkdir(parents=True, exist_ok=True)

    states: List[str] = [s.upper() for s in (args.states or US_STATES_50)]

    v_all = pd.read_csv(args.voting_csv, low_memory=False)

    state_outputs = []

    for st in states:
        print(f"\n=== State {st} ===")
        if st not in STATE_TO_FIPS:
            print(f"⚠️ Unknown state code {st}; skipping")
            continue
        fips = STATE_TO_FIPS[st]
        v_state = v_all[v_all["bg_state_fp"] == fips].copy()
        if v_state.empty:
            print(f"⚠️ No voting rows for {st} (bg_state_fp={fips}); skipping")
            continue

        features = build_state_cbg_features(nhgis3, nhgis4, nhgis5, rucc, st)
        merged_raw = build_state_census_voting_raw(features, v_state, st)

        out_state = out_state_dir / f"block_level_census_voting_{st}.csv"
        merged_raw.to_csv(out_state, index=False)
        print(f"✅ Saved {st} state RAW file → {out_state} (rows={len(merged_raw)})")

        state_outputs.append(merged_raw)

    if not state_outputs:
        raise RuntimeError("No state outputs produced; check voting file and state list.")

    # Stack national RAW
    us_raw = pd.concat(state_outputs, ignore_index=True)
    out_us_raw_path = Path(args.out_us_raw)
    out_us_raw_path.parent.mkdir(parents=True, exist_ok=True)
    us_raw.to_csv(out_us_raw_path, index=False)
    print(f"\n✅ Wrote national RAW CBG file → {out_us_raw_path} (rows={len(us_raw)})")

    # Apply NATIONAL terciles on a copy
    us_with_cats = apply_national_terciles(us_raw.copy())

    # Build block_group → cd119 from BEFs
    block_to_cd_path = Path(args.out_block_to_cd)
    build_block_to_cd119(Path(args.cd118_txt), Path(args.cd119_txt), block_to_cd_path)
    xwalk = pd.read_csv(block_to_cd_path, dtype=str)

    us_with_cd = us_with_cats.merge(xwalk, on="block_group", how="left")

    out_us_cd_path = Path(args.out_us_cd)
    out_us_cd_path.parent.mkdir(parents=True, exist_ok=True)
    us_with_cd.to_csv(out_us_cd_path, index=False)
    print(f"✅ Wrote national CBG+CD+NATIONAL terciles file → {out_us_cd_path} (rows={len(us_with_cd)})")

    # NEW: canonical national file for configs
    canonical_us_path = Path("data/cbg/block_level_census_voting_us.csv")
    canonical_us_path.parent.mkdir(parents=True, exist_ok=True)
    us_with_cd.to_csv(canonical_us_path, index=False)
    print(f"✅ Also wrote canonical national CBG file → {canonical_us_path}")

if __name__ == "__main__":
    main()
