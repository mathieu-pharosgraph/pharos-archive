# -*- coding: utf-8 -*-
"""
25_make_ps_cells_with_party.py (robust)
Join BG party shares to PS cells and expand across party.

Inputs:
  --ps_parquet  data/acs/ps_frame_bg.parquet
  --party_bg    outputs/ps/ps_party_bg.parquet   (pi_D/pi_R/pi_I)  OR
                outputs/waves/<WAVE>/partyid_bg.parquet (dem_share/ind_share/rep_share)
Outputs:
  outputs/ps/ps_cells_party_bg.parquet  with [state,county,tract,block_group,party,age_band,sex,race_eth,edu,n_pop]
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def zpad(val, w):
    try:
        return str(int(float(val))).zfill(w)
    except Exception:
        s = str(val).strip()
        return s.zfill(w) if s else "".zfill(w)

def standardize_keys(df):
    df = df.copy()
    # coerce to zero-padded strings
    df["state"]       = df["state"].apply(lambda x: zpad(x, 2))
    df["county"]      = df["county"].apply(lambda x: zpad(x, 3))
    df["tract"]       = df["tract"].apply(lambda x: zpad(x, 6))
    df["block_group"] = df["block_group"].apply(lambda x: zpad(x, 1))
    return df

def load_party_shares(path: str) -> pd.DataFrame:
    p = pd.read_parquet(path)
    # Standardize keys
    keys = ["state","county","tract","block_group"]
    missing = [k for k in keys if k not in p.columns]
    if missing:
        raise RuntimeError(f"Party file is missing BG keys: {missing}")

    p = standardize_keys(p)

    # Accept either naming scheme and standardize to dem/ind/rep
    cols = set(p.columns)
    if {"dem_share","ind_share","rep_share"} <= cols:
        dem, ind, rep = "dem_share","ind_share","rep_share"
    elif {"pi_D","pi_I","pi_R"} <= cols:
        # county fallback naming
        dem, ind, rep = "pi_D","pi_I","pi_R"
    else:
        # try MEDSL-style or probability columns
        candidates = {
            "dem_share": [c for c in cols if "dem" in c.lower()],
            "ind_share": [c for c in cols if "ind" in c.lower()],
            "rep_share": [c for c in cols if "rep" in c.lower() or "gop" in c.lower()],
        }
        try:
            dem = candidates["dem_share"][0]
            ind = candidates["ind_share"][0]
            rep = candidates["rep_share"][0]
        except Exception:
            raise RuntimeError("Cannot find party share columns in party_bg file.")

    pr = p[keys + [dem, ind, rep]].rename(columns={dem:"dem_share", ind:"ind_share", rep:"rep_share"})
    # Clip & renormalize any numeric drift; fill NA later from national mix
    for k in ["dem_share","ind_share","rep_share"]:
        pr[k] = pd.to_numeric(pr[k], errors="coerce")
    s = pr[["dem_share","ind_share","rep_share"]].sum(axis=1)
    # Avoid divide by zero; keep NaN where all three are NaN (we'll fill)
    m = s > 0
    pr.loc[m, ["dem_share","ind_share","rep_share"]] = pr.loc[m, ["dem_share","ind_share","rep_share"]].div(s[m], axis=0)
    return pr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ps_parquet", default="data/acs/ps_frame_bg.parquet")
    ap.add_argument("--party_bg",   required=True)
    ap.add_argument("--out",        default="outputs/ps/ps_cells_party_bg.parquet")
    args = ap.parse_args()

    ps = pd.read_parquet(args.ps_parquet)
    if not {"state","county","tract","block_group","age_band","sex","race_eth","edu","n_pop"} <= set(ps.columns):
        raise RuntimeError("ps_frame_bg.parquet missing required columns.")

    ps = standardize_keys(ps)

    party = load_party_shares(args.party_bg)

    # Left join
    keys = ["state","county","tract","block_group"]
    df = ps.merge(party, on=keys, how="left", validate="many_to_one")

    # Fill NA party shares using national shares from available rows (or 1/3 each if none)
    nat_dem = df["dem_share"].mean(skipna=True)
    nat_ind = df["ind_share"].mean(skipna=True)
    nat_rep = df["rep_share"].mean(skipna=True)
    if not np.isfinite(nat_dem) or not np.isfinite(nat_ind) or not np.isfinite(nat_rep):
        nat_dem = nat_ind = nat_rep = 1/3

    for k, v in [("dem_share", nat_dem), ("ind_share", nat_ind), ("rep_share", nat_rep)]:
        df[k] = df[k].fillna(v)

    # Expand party dimension
    rows = []
    for g, col in [("Democrats","dem_share"), ("Independents","ind_share"), ("Republicans","rep_share")]:
        tmp = df.copy()
        tmp["party"] = g
        tmp["n_pop"] = (pd.to_numeric(tmp["n_pop"], errors="coerce").fillna(0.0) *
                        pd.to_numeric(tmp[col], errors="coerce").fillna(0.0))
        rows.append(tmp)

    out = pd.concat(rows, ignore_index=True)

    out_cols = ["state","county","tract","block_group","party","age_band","sex","race_eth","edu","n_pop"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out[out_cols].to_parquet(args.out, index=False)
    print("Wrote", args.out, "| rows =", len(out), "| n_pop>0 =", int((out['n_pop']>0).sum()))

if __name__ == "__main__":
    main()
