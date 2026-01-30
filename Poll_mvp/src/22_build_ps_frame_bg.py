# -*- coding: utf-8 -*-
import censusdata as cd
import pandas as pd
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
import os
import re

# ---- env / config ----
load_dotenv("src/secret.env")  # loads CENSUS_API_KEY if present there; harmless if missing
CENSUS_API_KEY = os.getenv("CENSUS_API_KEY")

# Use ACS 2022 because censusdata doesn't bundle the 2023 variable catalog
ACS_YEAR = 2022

# Pilot states (FIPS): CA, CO, NY. Add more as needed.
# FIPS for 50 states + DC
ALL_STATES = [f"{i:02d}" for i in
    [1,2,4,5,6,8,9,10,11,12,13,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,
     30,31,32,33,34,35,36,37,38,39,40,41,42,44,45,46,47,48,49,50,51,53,54,55,56]]

# Optionally override via env: ACS_STATES="06,08,36" or "ALL"
_env = os.getenv("ACS_STATES", "ALL")
STATES = ALL_STATES if _env.upper()=="ALL" else [s.strip().zfill(2) for s in _env.split(",")]

# Outputs
PS_OUT   = Path('data/acs/ps_frame_bg.parquet')        # BG × age_band × sex × race_eth × edu with n_pop
FEAT_OUT = Path('data/acs/bg_features_2022.parquet')   # “NYC-style” BG features for UI/segments

PS_OUT.parent.mkdir(parents=True, exist_ok=True)
FEAT_OUT.parent.mkdir(parents=True, exist_ok=True)

# ---- utility: download explicit columns ----


def _robust_keys_from_censusgeo(obj):
    """
    Accepts either a censusgeo object or its string repr; returns zero-padded codes.
    """
    # 1) censusgeo object path (preferred)
    if hasattr(obj, 'geo'):  # censusdata.censusgeo
        d = dict(obj.geo)  # e.g. [('state','06'),('county','001'),('tract','400100'),('block group','1')]
        st = str(d.get('state', '')).zfill(2)
        co = str(d.get('county','')).zfill(3)
        tr = str(d.get('tract','')).zfill(6)
        bg = str(d.get('block group','')).zfill(1)
        return st, co, tr, bg

    # 2) string fallback
    s = str(obj)
    def g(pat): 
        m = re.search(pat, s)
        return m.group(1) if m else ''
    st = g(r"state:\s*'?(\d+)'?").zfill(2)
    co = g(r"county:\s*'?(\d+)'?").zfill(3)
    tr = g(r"tract:\s*'?(\d+)'?").zfill(6)
    bg = g(r"block group:\s*'?(\d+)'?").zfill(1)
    return st, co, tr, bg

def fetch_cols(state: str, cols: list[str], year: int = ACS_YEAR):
    geo = cd.censusgeo([('state', state), ('county','*'), ('tract','*'), ('block group','*')])
    return cd.download('acs5', year, geo, cols, key=CENSUS_API_KEY)

def normalize_geo_index_keepidx(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a key map (state, county, tract, block_group) + geo_idx from df.index.
    Works whether the index contains censusgeo objects or their string repr.
    """
    idx = df.index.to_series()
    keys = idx.apply(_robust_keys_from_censusgeo)
    parts = pd.DataFrame(keys.tolist(), index=idx.index,
                         columns=['state','county','tract','block_group'])
    parts["geo_idx"] = idx.astype(str).values
    return parts

# ---- AGE × SEX from B01001 ----
def b01001_age_sex_with_idx(t_b01001: pd.DataFrame) -> pd.DataFrame:
    male_cols = {
        '18-29': [f'B01001_{i:03d}E' for i in range(7,12)],
        '30-44': [f'B01001_{i:03d}E' for i in range(12,16)],
        '45-64': [f'B01001_{i:03d}E' for i in range(16,22)],
        '65+':   [f'B01001_{i:03d}E' for i in range(22,26)],
    }
    fem_cols = {
        '18-29': [f'B01001_{i:03d}E' for i in range(31,36)],
        '30-44': [f'B01001_{i:03d}E' for i in range(36,40)],
        '45-64': [f'B01001_{i:03d}E' for i in range(40,46)],
        '65+':   [f'B01001_{i:03d}E' for i in range(46,50)],
    }
    rows = []
    geo_idx = t_b01001.index.to_series().astype(str)
    for age in ['18-29','30-44','45-64','65+']:
        m = t_b01001[male_cols[age]].sum(axis=1)
        f = t_b01001[fem_cols[age]].sum(axis=1)
        rows.append(pd.DataFrame({"geo_idx": geo_idx.values, "age_band": age, "sex": "M", "n": m.values}))
        rows.append(pd.DataFrame({"geo_idx": geo_idx.values, "age_band": age, "sex": "F", "n": f.values}))
    return pd.concat(rows, ignore_index=True)

# ---- RACE/ETH from B03002 ----
def b03002_race_eth_with_idx(t_b03002: pd.DataFrame) -> pd.DataFrame:
    base = pd.DataFrame({
        "Hispanic":  t_b03002['B03002_012E'],
        "NH_White":  t_b03002['B03002_003E'],
        "NH_Black":  t_b03002['B03002_004E'],
        "NH_Asian":  t_b03002['B03002_006E'],
        "NH_Other":  t_b03002['B03002_001E'] - (t_b03002['B03002_012E']+t_b03002['B03002_003E']+t_b03002['B03002_004E']+t_b03002['B03002_006E']),
    })
    out = base.stack().reset_index()
    out.columns = ["geo_idx", "race_eth", "n"]
    out["geo_idx"] = out["geo_idx"].astype(str)
    return out

# ---- EDU from B15003 ----
def b15003_edu_with_idx(t_b15003: pd.DataFrame) -> pd.DataFrame:
    hs   = t_b15003[[f'B15003_{i:03d}E' for i in range(2,17)]].sum(axis=1)
    some = t_b15003[[f'B15003_{i:03d}E' for i in range(17,22)]].sum(axis=1)
    bap  = t_b15003[[f'B15003_{i:03d}E' for i in range(22,26)]].sum(axis=1)
    base = pd.DataFrame({"HS_or_less": hs, "SomeCollege": some, "BAplus": bap})
    out = base.stack().reset_index()
    out.columns = ["geo_idx", "edu", "n"]
    out["geo_idx"] = out["geo_idx"].astype(str)
    return out

# ---- build BG-level “NYC-style” features for UI/segments ----
def build_bg_features() -> pd.DataFrame:
    B03002_cols = ['B03002_001E','B03002_003E','B03002_004E','B03002_012E']
    B01001_cols = ['B01001_001E'] + [f'B01001_{i:03d}E' for i in range(20,26)] + [f'B01001_{i:03d}E' for i in range(44,50)]
    B01002_cols = ['B01002_001E']
    B15003_cols = ['B15003_001E'] + [f'B15003_{i:03d}E' for i in range(22,26)]
    B19013_cols = ['B19013_001E']
    B19056_cols = ['B19056_001E','B19056_002E']
    B19058_cols = ['B19058_001E','B19058_002E']
    B12001_cols = ['B12001_001E','B12001_004E','B12001_014E']
    B21001_cols = ['B21001_001E','B21001_002E']
    B23025_cols = ['B23025_001E','B23025_004E']
    B25003_cols = ['B25003_001E','B25003_002E']
    B25010_cols = ['B25010_001E']
    B28002_cols = ['B28002_001E','B28002_004E']
    B25071_cols = ['B25071_001E']

    frames = []
    for st in STATES:
        f = []
        for cols in [B03002_cols, B01001_cols, B01002_cols, B15003_cols, B19013_cols,
                     B19056_cols, B19058_cols, B12001_cols, B21001_cols, B23025_cols,
                     B25003_cols, B25010_cols, B28002_cols, B25071_cols]:
            f.append(fetch_cols(st, cols))
        df = pd.concat(f, axis=1)
        frames.append(df)

    # keep censusgeo index so we can read codes robustly
    df = pd.concat(frames, axis=0)                  # NO reset_index here

    # derive features first (same as before)
    df['perc_white']  = (df['B03002_003E']/df['B03002_001E']).clip(0,1)
    df['perc_black']  = (df['B03002_004E']/df['B03002_001E']).clip(0,1)
    df['perc_latino'] = (df['B03002_012E']/df['B03002_001E']).clip(0,1)
    df['median_age']  = df['B01002_001E']
    over65 = (df['B01001_020E']+df['B01001_021E']+df['B01001_022E']+df['B01001_023E']+
            df['B01001_024E']+df['B01001_025E']+df['B01001_044E']+df['B01001_045E']+
            df['B01001_046E']+df['B01001_047E']+df['B01001_048E']+df['B01001_049E'])
    df['perc_65_plus']         = (over65 / df['B01001_001E']).clip(0,1)
    ba_plus                    = sum(df[f'B15003_{i:03d}E'] for i in range(22,26))
    df['perc_bachelor_plus']   = (ba_plus / df['B15003_001E']).clip(0,1)
    df['median_income']        = df['B19013_001E']
    df['perc_ssi']             = (df['B19056_002E'] / df['B19056_001E']).clip(0,1)
    df['perc_snap']            = (df['B19058_002E'] / df['B19058_001E']).clip(0,1)
    df['perc_married']         = ((df['B12001_004E']+df['B12001_014E']) / df['B12001_001E']).clip(0,1)
    df['perc_veteran']         = (df['B21001_002E'] / df['B21001_001E']).clip(0,1)
    df['perc_employed']        = (df['B23025_004E'] / df['B23025_001E']).clip(0,1)
    df['perc_owner_occupied']  = (df['B25003_002E'] / df['B25003_001E']).clip(0,1)
    df['household_size']       = df['B25010_001E']
    df['perc_broadband']       = (df['B28002_004E'] / df['B28002_001E']).clip(0,1)
    df['rent_as_perc_income']  = df['B25071_001E']

    # robust keys from the censusgeo index
    keys = normalize_geo_index_keepidx(df)          # uses _robust_keys_from_censusgeo(...)
    df = df.reset_index(drop=True)                  # now flatten
    df[['state','county','tract','block_group']] = keys[['state','county','tract','block_group']].reset_index(drop=True)

    keep = ['state','county','tract','block_group',
            'perc_white','perc_latino','perc_black','median_age','perc_65_plus',
            'perc_bachelor_plus','median_income','perc_ssi','perc_snap',
            'perc_married','perc_veteran','perc_employed','perc_owner_occupied',
            'household_size','perc_broadband','rent_as_perc_income']
    return df[keep]

# ---- main build ----
if __name__ == "__main__":
    # 0) BG features (for UI/segments)
    feats = build_bg_features()
    feats.to_parquet(FEAT_OUT, index=False)
    print("Wrote", FEAT_OUT, "| rows =", len(feats))

    # 1) Build PS cells (age×sex×race_eth×edu) per BG
    frames = []
    for st in STATES:
        # explicit columns for PS construction
        B01001_cols = [f'B01001_{i:03d}E' for i in range(7,26)] + [f'B01001_{i:03d}E' for i in range(31,50)]
        B03002_cols = ['B03002_001E','B03002_003E','B03002_004E','B03002_006E','B03002_012E']
        B15003_cols = [f'B15003_{i:03d}E' for i in range(1,26)]

        t1 = fetch_cols(st, B01001_cols)
        t2 = fetch_cols(st, B03002_cols)
        t3 = fetch_cols(st, B15003_cols)

        # key map with same index
        gmap = normalize_geo_index_keepidx(t1)  # index == t1.index
        gmap["geo_idx"] = gmap["geo_idx"].astype(str)

        # component distributions WITH geo_idx
        age_sex = b01001_age_sex_with_idx(t1)   # geo_idx, age_band, sex, n
        race    = b03002_race_eth_with_idx(t2)  # geo_idx, race_eth, n
        edu     = b15003_edu_with_idx(t3)       # geo_idx, edu, n

        # proportions within BG by geo_idx
        def to_prop(df, by_cols, col_name):
            d = df.copy()
            d["p"] = d["n"] / d.groupby("geo_idx")["n"].transform("sum")
            keep = ["geo_idx"] + by_cols + ["p"]
            return d[keep].rename(columns={"p": col_name})

        A = to_prop(age_sex, ["age_band","sex"], "p_age_sex")
        R = to_prop(race,     ["race_eth"],      "p_race")
        E = to_prop(edu,      ["edu"],           "p_edu")

        # merge components ONLY on geo_idx (no keys yet)
        M = A.merge(R, on="geo_idx", how="inner") \
             .merge(E, on="geo_idx", how="inner")

        # attach keys once
        M = M.merge(gmap.reset_index(drop=True), on="geo_idx", how="left")

        # BG totals (18+) from age_sex (sum of n by geo_idx)
        pop18 = (age_sex.groupby("geo_idx", as_index=False)["n"]
                        .sum().rename(columns={"n":"n18"}))
        M = M.merge(pop18, on="geo_idx", how="left")

        # size each cell by BG adult population
        M["n_pop"] = (M["p_age_sex"] * M["p_race"] * M["p_edu"] * M["n18"]).round(2)

        frames.append(M[["state","county","tract","block_group","age_band","sex","race_eth","edu","n_pop"]])

    ps_all = pd.concat(frames, ignore_index=True)
    ps_all = ps_all[ps_all['n_pop'] > 0]
    PS_OUT.parent.mkdir(parents=True, exist_ok=True)
    ps_all.to_parquet(PS_OUT, index=False)
    print('Wrote', PS_OUT, '| rows =', len(ps_all))
