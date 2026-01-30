# -*- coding: utf-8 -*-
"""
15_build_priors_cells.py (robust)
Learn P(approve | party × age_band × sex × race_eth × edu) from CES microdata.
Writes: data/priors/priors_cells.parquet

Usage:
PYTHONPATH=. python src/Poll_mvp/src/15_build_priors_cells.py \
  --cces_csv "$PRIORS" \
  --ps_parquet data/acs/ps_frame_bg.parquet \
  --out data/priors/priors_cells.parquet \
  [--debug]
"""
from __future__ import annotations
import argparse, re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression


# --------- column candidates (case-sensitive) ----------
CAND = {
    "approve":  ["CC24_433a","presjob","pres_approve","presapproval","pres_approval"],
    "pid3":     ["pid3","pid3_t"],  # prefer numeric pid3, fallback to text pid3_t
    "birthyr":  ["birthyr"],
    "gender_t": ["gender4_t","gender_t","gender_text"],
    "gender_n": ["gender4","gender","sex"],  # numeric 1/2
    "educ":     ["educ","education"],
    "race":     ["race","race_omb","race_all"],
    "hisp":     ["hispanic","hisp","hispanic_t"],
}

def _pick(cols, keys):
    for k in keys:
        if k in cols: return k
    return None

# --------- recoders ----------
def to_age_band(birthyr, survey_year=2024):
    a = pd.to_numeric(birthyr, errors="coerce")
    age = survey_year - a
    return pd.cut(age, bins=[17,29,44,64,120], labels=["18-29","30-44","45-64","65+"])

def to_sex(series_text: pd.Series|None, series_num: pd.Series|None):
    # prefer text if present
    if series_text is not None:
        ss = series_text.astype(str).str.strip().str.lower()
        out = pd.Series(np.nan, index=series_text.index, dtype=object)
        out.loc[ss.str.startswith("m")] = "M"
        out.loc[ss.str.startswith("f")] = "F"
        return out
    if series_num is not None:
        v = pd.to_numeric(series_num, errors="coerce")
        out = pd.Series(np.nan, index=series_num.index, dtype=object)
        out.loc[v==1] = "M"
        out.loc[v==2] = "F"
        return out
    return pd.Series(np.nan, index=range(0), dtype=object)  # empty, triggers drop later

def to_race_eth(race: pd.Series|None, hisp: pd.Series|None):
    if race is None:
        return pd.Series(np.nan, index=range(0), dtype=object)
    r = race.astype(str).str.lower()
    if hisp is not None:
        h = hisp.astype(str).str.lower()
        h = h.isin(["1","yes","true","y","hispanic","latino"])
    else:
        h = pd.Series(False, index=r.index)

    out=[]
    for rr, hh in zip(r, h):
        if hh:
            out.append("Hispanic")
        elif "white" in rr:
            out.append("NH_White")
        elif "black" in rr or "african" in rr:
            out.append("NH_Black")
        elif "asian" in rr:
            out.append("NH_Asian")
        else:
            out.append("NH_Other")
    return pd.Series(out, index=r.index, dtype=object)

def to_edu(educ: pd.Series|None):
    if educ is None:
        return pd.Series(np.nan, index=range(0), dtype=object)
    e = educ.astype(str).str.lower()
    def map3(x):
        if any(k in x for k in ["less than","no hs","high school","hs diploma","ged"]): return "HS_or_less"
        if any(k in x for k in ["some college","associate","2-year","aa"]):            return "SomeCollege"
        if any(k in x for k in ["bachelor","ba","bs","graduate","master","phd","jd","md","professional"]): return "BAplus"
        return "SomeCollege"
    return e.map(map3)

def to_party(pid3_numeric: pd.Series|None, pid3_text: pd.Series|None):
    # prefer numeric pid3 1/2/3; fallback: text "Dem/Rep/Ind"
    if pid3_numeric is not None:
        v = pd.to_numeric(pid3_numeric, errors="coerce").astype("Int64")
        return v.map({1:"Democrats", 2:"Republicans", 3:"Independents"})
    if pid3_text is not None:
        s = pid3_text.astype(str).str.lower()
        out = pd.Series(np.nan, index=s.index, dtype=object)
        out.loc[s.str.startswith("dem")] = "Democrats"
        out.loc[s.str.startswith("rep") | s.str.contains("gop")] = "Republicans"
        out.loc[s.str.startswith("ind") | s.str.contains("unaff") | s.str.contains("none")] = "Independents"
        return out
    return pd.Series(np.nan, index=range(0), dtype=object)

def to_approve_bin(cc24_433a):
    # CC24_433a is 4-point: 1–2 approve, 3–4 disapprove
    v = pd.to_numeric(cc24_433a, errors="coerce")
    out = pd.Series(np.nan, index=v.index)
    out.loc[v<=2] = 1
    out.loc[v>=3] = 0
    return out

# --------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cces_csv", required=True)
    ap.add_argument("--ps_parquet", default="data/acs/ps_frame_bg.parquet")
    ap.add_argument("--out", default="data/priors/priors_cells.parquet")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    head = pd.read_csv(args.cces_csv, nrows=0)
    cols = list(head.columns)

    col_approve = _pick(cols, CAND["approve"])
    col_pid3n   = _pick(cols, ["pid3"])            # numeric
    col_pid3t   = _pick(cols, ["pid3_t"])          # text fallback
    col_birth   = _pick(cols, CAND["birthyr"])
    col_gent    = _pick(cols, CAND["gender_t"])
    col_genn    = _pick(cols, CAND["gender_n"])
    col_educ    = _pick(cols, CAND["educ"])
    col_race    = _pick(cols, CAND["race"])
    col_hisp    = _pick(cols, CAND["hisp"])

    use = [c for c in [col_approve,col_pid3n,col_pid3t,col_birth,col_gent,col_genn,col_educ,col_race,col_hisp] if c]
    df  = pd.read_csv(args.cces_csv, usecols=use)

    if args.debug:
        print("[15] columns used:", use)

    # recode
    approve  = to_approve_bin(df[col_approve]) if col_approve else pd.Series(np.nan, index=df.index)
    party    = to_party(df.get(col_pid3n), df.get(col_pid3t))
    age_band = to_age_band(df.get(col_birth))
    sex      = to_sex(df.get(col_gent), df.get(col_genn))
    edu      = to_edu(df.get(col_educ))
    race_eth = to_race_eth(df.get(col_race), df.get(col_hisp))

    rec = pd.DataFrame({
        "approve": approve,
        "party": party,
        "age_band": age_band,
        "sex": sex,
        "edu": edu,
        "race_eth": race_eth
    })

    # keep rows with all five dims + approve
    before = len(rec)
    rec = rec.dropna()
    after = len(rec)
    if args.debug:
        print(f"[15] rows before dropna: {before}, after: {after}")
        for c in rec.columns:
            print(f"[15] {c} uniques:", rec[c].dropna().unique()[:10])

    if rec.empty:
        raise RuntimeError("No usable rows after recode; check CES columns or mappings.")

    # fit weighted logistic on one-hots (if weight present, use it; else equal)
    # Remember: priors are just for the *cell behavior*, not geo mix.
    # We’ll estimate coefficients implicitly via ohe+LR and then predict per cell grid.
    # For stability, we use a modest C=1.0 and limit to the five categorical dims.
    # Build one-hot pipeline

    cats = ["party","age_band","sex","race_eth","edu"]

    # version-robust OHE: sklearn>=1.2 => sparse_output, older => sparse
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # sklearn<1.2
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    pipe = Pipeline([
        ("ohe",  ohe),
        ("poly", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ("clf",  LogisticRegression(max_iter=1000, C=5.0, solver="lbfgs"))
    ])

    w = np.ones(len(rec), dtype=float)  # or CES weights if you wire them
    pipe.fit(rec[cats], rec["approve"].astype(int), clf__sample_weight=w)

    # Build cell grid from PS file categories (ensures alignment)
    ps = pd.read_parquet(args.ps_parquet)
    levels = {
        "party":    ["Democrats","Republicans","Independents"],
        "age_band": ["18-29","30-44","45-64","65+"],
        "sex":      sorted(ps["sex"].dropna().unique().tolist()),
        "race_eth": sorted(ps["race_eth"].dropna().unique().tolist()),
        "edu":      ["HS_or_less","SomeCollege","BAplus"],
    }
    grid = (pd.MultiIndex.from_product([levels[k] for k in ["party","age_band","sex","race_eth","edu"]],
                                       names=["party","age_band","sex","race_eth","edu"])
              .to_frame(index=False))

    # Predict p_prior per cell
    p = pipe.predict_proba(grid[cats])[:,1]
    out = grid.copy()
    out["p_prior"] = np.clip(p, 1e-4, 1-1e-4)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print("Wrote", args.out, "| cells =", len(out))

if __name__ == "__main__":
    main()
