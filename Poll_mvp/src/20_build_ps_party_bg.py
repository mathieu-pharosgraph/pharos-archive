# -*- coding: utf-8 -*-
"""
20_build_ps_party_bg.py (robust)
Create a block-group poststrat frame with party mix (pi_D, pi_R, pi_I) using CES.
- Keys are handled as zero-padded strings
- County mix -> BG; fallback to state, then national

Usage:
PYTHONPATH=. python src/Poll_mvp/src/20_build_ps_party_bg.py \
  --cces_csv "$PRIORS" \
  --bg_features data/acs/bg_features_2022.parquet \
  --out outputs/ps/ps_party_bg.parquet
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

# ---------------- helpers ----------------
def zpad(val, w):
    """Zero-pad any input to width w; handles None/NaN/'1.0' etc."""
    try:
        return str(int(float(val))).zfill(w)
    except Exception:
        s = str(val).strip()
        return s.zfill(w) if s else "".zfill(w)

def standardize_bg_keys(bg: pd.DataFrame) -> pd.DataFrame:
    """Ensure BG keys are zero-padded strings; build county/state fips; drop empties."""
    out = bg.copy()
    out["state"]       = out["state"].apply(lambda x: zpad(x, 2))
    out["county"]      = out["county"].apply(lambda x: zpad(x, 3))
    out["tract"]       = out["tract"].apply(lambda x: zpad(x, 6))
    out["block_group"] = out["block_group"].apply(lambda x: zpad(x, 1))
    # string fips
    out["countyfips"] = out["state"] + out["county"]     # 'SSCCC'
    out["statefips"]  = out["state"]                     # 'SS'
    # drop rows with empty keys
    out = out[(out["state"]!="") & (out["county"]!="")]
    return out

def load_cces_party_by_county_and_state(cces_csv: Path):
    """
    Returns:
      pi_c    : county-level shares ['countyfips','pi_D','pi_R','pi_I','statefips']
      state_w : state-level shares  ['statefips','pi_D','pi_R','pi_I']
      nat     : dict {'pi_D','pi_R','pi_I'}
    """
    # read minimally needed CES columns
    base_cols = ["pid3", "countyfips", "commonweight"]
    head = pd.read_csv(cces_csv, nrows=0)
    use = [c for c in base_cols if c in head.columns]
    if "pid3" not in use or "countyfips" not in use:
        raise RuntimeError("CES file must contain 'pid3' and 'countyfips' columns.")

    df0 = pd.read_csv(cces_csv, usecols=use)
    df  = df0.copy()

    # party recode (numeric pid3: 1=Dem, 2=Rep, 3=Ind)
    v = pd.to_numeric(df["pid3"], errors="coerce").astype("Int64")
    df["party"] = v.map({1:"Democrats", 2:"Republicans", 3:"Independents"})
    df["w"]     = pd.to_numeric(df.get("commonweight", 1.0), errors="coerce").fillna(1.0)

    # FIPS as strings
    df["countyfips"] = pd.to_numeric(df["countyfips"], errors="coerce")\
                           .astype("Int64").astype(str).str.zfill(5)
    df["statefips"]  = df["countyfips"].str[:2]

    df = df[df["party"].notna() & df["countyfips"].notna()].copy()
    if df.empty:
        raise RuntimeError("No usable CES rows after recode (pid3/countyfips missing).")

    # ----- county-level party shares -----
    wide_c = (df.pivot_table(index="countyfips", columns="party", values="w",
                             aggfunc="sum", fill_value=0.0)
                .reindex(columns=["Democrats","Republicans","Independents"], fill_value=0.0))
    tot_c  = wide_c.sum(axis=1).replace(0, np.nan)
    pi_c   = (wide_c.div(tot_c, axis=0)
                     .rename(columns={"Democrats":"pi_D","Republicans":"pi_R","Independents":"pi_I"})
                     .reset_index())
    pi_c["statefips"] = pi_c["countyfips"].str[:2]

    # ----- state-level fallback -----
    st = df.groupby(["statefips","party"], as_index=False)["w"].sum()
    st_wide = (st.pivot_table(index="statefips", columns="party", values="w",
                              aggfunc="sum", fill_value=0.0)
                 .reindex(columns=["Democrats","Republicans","Independents"], fill_value=0.0))
    st_tot  = st_wide.sum(axis=1).replace(0, np.nan)
    state_w = (st_wide.div(st_tot, axis=0)
                      .rename(columns={"Democrats":"pi_D","Republicans":"pi_R","Independents":"pi_I"})
                      .reset_index())

    # ----- national fallback -----
    nat = {
        "pi_D": float((df["w"]*(df["party"]=="Democrats")).sum()/df["w"].sum()),
        "pi_R": float((df["w"]*(df["party"]=="Republicans")).sum()/df["w"].sum()),
        "pi_I": float((df["w"]*(df["party"]=="Independents")).sum()/df["w"].sum()),
    }
    return pi_c, state_w, nat

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cces_csv", default=str(Path().home() / "CES.csv"))
    ap.add_argument("--bg_features", default="data/acs/bg_features_2022.parquet")
    ap.add_argument("--out", default="outputs/ps/ps_party_bg.parquet")
    args = ap.parse_args()

    # CES-derived county/state mixes
    pi_c, state_w, nat = load_cces_party_by_county_and_state(Path(args.cces_csv))

    # BG features (must have state/county/tract/block_group); standardize keys
    bg = pd.read_parquet(args.bg_features)
    bg = standardize_bg_keys(bg)

    # attach county mix
    out = bg.merge(pi_c[["countyfips","pi_D","pi_R","pi_I"]], on="countyfips", how="left")

    # state fallback
    state_w = state_w.rename(columns={"pi_D":"pi_D_state","pi_R":"pi_R_state","pi_I":"pi_I_state"})
    out = out.merge(state_w, left_on="statefips", right_on="statefips", how="left")

    for k in ["pi_D","pi_R","pi_I"]:
        out[k] = out[k].fillna(out[f"{k}_state"])
        out.drop(columns=[f"{k}_state"], inplace=True)

    # national fallback
    out["pi_D"] = out["pi_D"].fillna(nat["pi_D"])
    out["pi_R"] = out["pi_R"].fillna(nat["pi_R"])
    out["pi_I"] = out["pi_I"].fillna(nat["pi_I"])

    # row-normalize (guard against any numeric drift)
    s = (out[["pi_D","pi_R","pi_I"]].sum(axis=1)).replace(0, np.nan)
    out[["pi_D","pi_R","pi_I"]] = out[["pi_D","pi_R","pi_I"]].div(s, axis=0)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out_cols = ["state","county","tract","block_group","pi_D","pi_R","pi_I"]
    out[out_cols].to_parquet(args.out, index=False)
    print("Wrote", args.out, "| rows =", len(out))

if __name__ == "__main__":
    main()
