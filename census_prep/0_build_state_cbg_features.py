#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

def clean_county(s: str) -> str:
    if not isinstance(s, str):
        return s
    s = s.lower()
    s = s.replace(" county", "")
    return s.strip()

def load_ds0003(path: Path, state: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df = df[df["STUSAB"] == state]  # uppercase 2-letter
    # replicate your Stata logic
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

    keep_cols = ["GISJOIN","STATEA","STUSAB","COUNTY","total_pop"] + [
        "white_1","black_1","bachelor_plus_1","median_income_1","ssi_1","snap_1",
        "married_1","veteran_1","owner_occupied_1","household_size_1",
        "broadband_1","employed_1","rent_as_perc_income_1",
    ]
    df = df[keep_cols].copy()
    return df

def load_ds0004(path: Path, state: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df = df[df["STUSAB"] == state]
    df["total_pop"] = df["ASQHE001"]
    df["latino_1"] = (
        df["ASQHM004"] + df["ASQHM026"] + df["ASQHM048"]
    ).fillna(0)

    keep_cols = ["GISJOIN","total_pop","latino_1"]
    return df[keep_cols].copy()

def load_ds0005(path: Path, state: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df = df[df["STUSAB"] == state]
    df["median_age_1"] = df["ASNRE001"]
    df["n_65_plus_1"] = (
        df["ASNQE044"] + df["ASNQE045"] + df["ASNQE046"] + df["ASNQE047"] +
        df["ASNQE048"] + df["ASNQE049"] +
        df["ASNQE020"] + df["ASNQE021"] + df["ASNQE022"] + df["ASNQE023"] +
        df["ASNQE024"] + df["ASNQE025"]
    ) / df["ASNQE001"]
    df["n_65_plus_1"] = df["n_65_plus_1"].fillna(0)

    keep_cols = ["GISJOIN","median_age_1","n_65_plus_1"]
    return df[keep_cols].copy()

def attach_rucc(rucc_path: Path, state: str) -> pd.DataFrame:
    ru = pd.read_csv(rucc_path, low_memory=False)
    ru["county_name"] = ru["county_name"].apply(clean_county)
    ru = ru[(ru["attribute"] == "RUCC_2023") & (ru["state"] == state)]
    ru = ru.rename(columns={"county_name": "county"})
    ru["urban"] = (
        ru["value"].astype(str)
        .str.replace(r"[^0-9]", "", regex=True)
        .astype(float)
    )
    ru["urban"] = 11 - ru["urban"]

    ru["urban_index"] = np.nan
    ru.loc[ru["urban"] <= 5, "urban_index"] = 1
    ru.loc[ru["urban"].between(6, 8, inclusive="both"), "urban_index"] = 2
    ru.loc[ru["urban"] >= 9, "urban_index"] = 3
    ru["urban_index"] = ru["urban_index"].astype("Int64")

    return ru[["state","county","urban_index"]].copy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True, help="2-letter state code, e.g. CO")
    ap.add_argument("--nhgis-0003", required=True)
    ap.add_argument("--nhgis-0004", required=True)
    ap.add_argument("--nhgis-0005", required=True)
    ap.add_argument("--rucc", required=True, help="Ruralurbancontinuumcodes2023.csv")
    ap.add_argument("--out", default="data/census/interim/cbg_features_state.parquet")
    args = ap.parse_args()

    st = args.state.upper()
    p3 = Path(args.nhgis_0003)
    p4 = Path(args.nhgis_0004)
    p5 = Path(args.nhgis_0005)
    prucc = Path(args.rucc)

    d3 = load_ds0003(p3, st)
    d4 = load_ds0004(p4, st)
    d5 = load_ds0005(p5, st)

    # merge on GISJOIN (your Stata code used geo_id, but NHGIS often has GISJOIN)
    df = d3.merge(d4, on="GISJOIN", how="inner")
    df = df.merge(d5, on="GISJOIN", how="inner")

    # derive block group id like Stata's geo_id handling (strip "US" prefix)
    # NHGIS usually has GEOID / GEOID2 cols; adjust to your exact file.
    if "GEOID" in df.columns:
        geo_col = "GEOID"
    elif "GEOID2" in df.columns:
        geo_col = "GEOID2"
    else:
        raise RuntimeError("Cannot find GEOID/GEOID2 in NHGIS ds0003; adjust script.")

    df["geo_id"] = (
        df[geo_col].astype(str)
        .str.replace("^US", "", regex=True)
        .str.strip()
    )
    df["block_group"] = (
        df["geo_id"].astype(float).astype(int).astype(str).str.zfill(12)
    )

    # clean county names
    df["county"] = df["COUNTY"].apply(clean_county)

    # attach RUCC / urban_index
    rucc = attach_rucc(prucc, st)
    df = df.merge(rucc, on="county", how="left")

    # keep the fields you need for later (mirroring census_1_2_3_urban_co.dta)
    out_cols = [
        "block_group","state","county","total_pop",
        "white_1","black_1","latino_1","bachelor_plus_1","median_income_1",
        "ssi_1","snap_1","married_1","veteran_1","owner_occupied_1",
        "household_size_1","broadband_1","employed_1","rent_as_perc_income_1",
        "median_age_1","n_65_plus_1","urban_index",
    ]
    # state_postal
    df["state_postal"] = st
    if "state" not in df.columns:
        df["state"] = st

    out = df[out_cols + ["state_postal"]].copy()

    out_path = Path(args.out)
    out_path = out_path.with_name(f"cbg_features_state_{st}.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    print(f"✅ Saved state CBG features for {st} → {out_path} (rows={len(out)})")

if __name__ == "__main__":
    main()
