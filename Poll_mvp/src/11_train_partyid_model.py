# -*- coding: utf-8 -*-
"""
11_train_partyid_model.py (weighted, robust)
Train a multinomial classifier for Party ID (Dem/Ind/Rep) from CES,
features: age_band, sex, race_eth, edu, state, county.
Saves: data/priors/partyid_model.joblib
"""
from __future__ import annotations
import argparse, joblib, numpy as np, pandas as pd, re
from pathlib import Path
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# 2-letter postal → 2-digit FIPS (string)
ST_POSTAL_TO_FIPS = {
    "AL":"01","AK":"02","AZ":"04","AR":"05","CA":"06","CO":"08","CT":"09","DE":"10","DC":"11",
    "FL":"12","GA":"13","HI":"15","ID":"16","IL":"17","IN":"18","IA":"19","KS":"20","KY":"21",
    "LA":"22","ME":"23","MD":"24","MA":"25","MI":"26","MN":"27","MS":"28","MO":"29","MT":"30",
    "NE":"31","NV":"32","NH":"33","NJ":"34","NM":"35","NY":"36","NC":"37","ND":"38","OH":"39",
    "OK":"40","OR":"41","PA":"42","RI":"44","SC":"45","SD":"46","TN":"47","TX":"48","UT":"49",
    "VT":"50","VA":"51","WA":"53","WV":"54","WI":"55","WY":"56"
}

def to_state_fips(col):
    """Return 2-digit FIPS for state; accepts postal, FIPS digits, or mixed."""
    s = col.astype(str).str.strip()
    # try postal
    post = s.str.extract(r'([A-Za-z]{2})')[0].str.upper()
    fips_from_post = post.map(ST_POSTAL_TO_FIPS)
    # try digits
    digs = s.str.extract(r'(\d{1,2})')[0]
    fips_from_digs = digs.str.zfill(2)
    # prefer postal mapping if available, else digits, else "00"
    out = fips_from_post.where(fips_from_post.notna(), fips_from_digs)
    out = out.where(out.notna(), "00")
    return out

def to_age_band(birthyr, survey_year=2024):
    a = pd.to_numeric(birthyr, errors="coerce")
    age = survey_year - a
    return pd.cut(age, bins=[17,29,44,64,120], labels=["18-29","30-44","45-64","65+"])

def to_sex(series_text=None, series_num=None):
    if series_text is not None:
        ss = series_text.astype(str).str.strip().str.lower()
        out = pd.Series(np.nan, index=series_text.index, dtype=object)
        out.loc[ss.str.startswith("m")] = "M"
        out.loc[ss.str.startswith("f")] = "F"
        return out
    if series_num is not None:
        v = pd.to_numeric(series_num, errors="coerce")
        out = pd.Series(np.nan, index=series_num.index, dtype=object)
        out.loc[v == 1] = "M"
        out.loc[v == 2] = "F"
        return out
    return pd.Series(np.nan, index=pd.RangeIndex(0), dtype=object)

def to_race_eth(race, hispanic):
    r = race.astype(str).str.lower()
    h = hispanic.astype(str).str.lower().isin(["1","yes","true","y"])
    out=[]
    for rr, hh in zip(r, h):
        if hh: out.append("Hispanic")
        elif "white" in rr: out.append("NH_White")
        elif "black" in rr or "african" in rr: out.append("NH_Black")
        elif "asian" in rr: out.append("NH_Asian")
        else: out.append("NH_Other")
    return pd.Series(out, index=r.index)

def to_edu(educ):
    e = educ.astype(str).str.lower()
    def map3(x):
        if any(k in x for k in ["less than","no hs","high school","hs diploma","ged"]): return "HS_or_less"
        if any(k in x for k in ["some college","associate","2-year","aa"]): return "SomeCollege"
        if any(k in x for k in ["bachelor","ba","bs","graduate","master","phd","jd","md","professional"]): return "BAplus"
        return "SomeCollege"
    return e.map(map3)

def to_party_label_from_pid7(pid7):
    """pid7 → Dem/Rep/Ind (leaners folded into parties)."""
    v = pd.to_numeric(pid7, errors="coerce").astype("Int64")
    return v.map({
        1: "Dem", 2: "Dem", 3: "Dem",  # strong/nv/lean Dem
        4: "Ind",
        5: "Rep", 6: "Rep", 7: "Rep"   # lean/nv/strong Rep
    })

def to_party_label_from_pid7_text(pid7_text):
    """Textual pid7 (e.g., 'Lean Democrat') → Dem/Rep/Ind."""
    s = pid7_text.astype(str).str.lower()
    out = pd.Series(pd.NA, index=s.index, dtype=object)
    out.loc[s.str.contains("lean") & s.str.contains("dem")] = "Dem"
    out.loc[s.str.contains("lean") & s.str.contains("rep")] = "Rep"
    out.loc[s.str.contains("strong") & s.str.contains("dem")] = "Dem"
    out.loc[s.str.contains("strong") & s.str.contains("rep")] = "Rep"
    out.loc[s.str.contains("not very strong") & s.str.contains("dem")] = "Dem"
    out.loc[s.str.contains("not very strong") & s.str.contains("rep")] = "Rep"
    out.loc[s.str.startswith("ind")] = "Ind"
    return out


def to_state(col):
    s = col.astype(str).str.strip()
    ext = s.str.extract(r'([A-Za-z]{2}|\d{1,2})')[0]
    out = ext.where(ext.notna(), "00").str.upper()
    return out.where(out.str.len()==2, out.str.zfill(2))

def to_party_label(pid3):
    v = pd.to_numeric(pid3, errors="coerce").astype("Int64")
    return v.map({1:"Dem", 2:"Rep", 3:"Ind"})

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_model", default="data/priors/partyid_model.joblib")
    args = ap.parse_args()

    # --- detect columns ---
    head = pd.read_csv(args.in_csv, nrows=0)
    cols = set(head.columns)

    # party label columns (prefer pid7)
    col_pid7_num = next((c for c in ["CC24_pid7", "pid7"] if c in cols), None)
    col_pid7_txt = next((c for c in ["CC24_pid7_t", "pid7_t"] if c in cols), None)
    col_pid3_num = "pid3"   if "pid3"   in cols else None
    col_pid3_txt = "pid3_t" if "pid3_t" in cols else None

    # feature cols
    col_gender = "gender4_t" if "gender4_t" in cols else ("gender4" if "gender4" in cols else None)
    col_birth  = "birthyr"   if "birthyr"   in cols else None
    col_educ   = "educ"      if "educ"      in cols else None
    col_race   = "race"      if "race"      in cols else None
    col_hisp   = "hispanic"  if "hispanic"  in cols else None
    col_state  = "inputstate" if "inputstate" in cols else None
    col_county = "countyfips" if "countyfips" in cols else None

    # weights
    col_wt = "commonweight_vv_post" if "commonweight_vv_post" in cols else ("commonweight" if "commonweight" in cols else None)

    # build read list
    use = [c for c in [
        col_pid7_num, col_pid7_txt, col_pid3_num, col_pid3_txt,
        col_birth, col_gender, col_educ, col_race, col_hisp, col_state, col_county, col_wt
    ] if c]
    if not all([col_birth, col_gender, col_educ, col_race, col_hisp]):
        raise RuntimeError("Missing required CES columns: birthyr / gender4(_t) / educ / race / hispanic")

    df = pd.read_csv(args.in_csv, usecols=use)

    # y: prefer pid7 numeric → pid7 text → pid3 numeric → pid3 text
    if col_pid7_num:
        y = to_party_label_from_pid7(df[col_pid7_num]); src = col_pid7_num
    elif col_pid7_txt:
        y = to_party_label_from_pid7_text(df[col_pid7_txt]); src = col_pid7_txt
    elif col_pid3_num:
        y = to_party_label_from_pid3(df[col_pid3_num]); src = col_pid3_num
    elif col_pid3_txt:
        y = to_party_label_from_pid3(df[col_pid3_txt]); src = col_pid3_txt
    else:
        raise RuntimeError("No pid7/pid3 column found for party label.")

    # quick log so you can confirm we used pid7 and the mix looks sane
    print(f"Party source used: {src}")
    print("Raw label distribution (unweighted):")
    print(y.value_counts(dropna=True))

    # sex recode
    if col_gender == "gender4_t":
        sex_series = to_sex(series_text=df[col_gender], series_num=None)
    elif col_gender == "gender4":
        sex_series = to_sex(series_text=None, series_num=df[col_gender])
    else:
        sex_series = pd.Series(np.nan, index=df.index, dtype=object)

    # feature matrix
    X = pd.DataFrame({
        "age_band": to_age_band(df[col_birth]),
        "sex":      sex_series,
        "race_eth": to_race_eth(df[col_race], df[col_hisp]),
        "edu":      to_edu(df[col_educ]),
        "state":    to_state_fips(df[col_state]) if col_state else pd.Series("00", index=df.index),
        "county":   (pd.to_numeric(df[col_county], errors="coerce").astype("Int64").astype(str).str.zfill(5))
                    if col_county and col_county in df.columns else pd.Series("00000", index=df.index)
    })


    # keep rows with valid y + core demos
    keep = y.notna() & X[["age_band","sex","race_eth","edu"]].notna().all(axis=1)
    X, y = X[keep], y[keep]
    if col_wt:
        wt = pd.to_numeric(df.loc[keep, col_wt], errors="coerce").fillna(1.0).values
    else:
        wt = np.ones(len(X), dtype=float)

    # OHE + multinomial logistic (weighted)
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    pipe = Pipeline([
        ("ohe", ohe),
        ("clf", LogisticRegression(max_iter=800, C=1.5, solver="lbfgs", multi_class="multinomial")),
    ])
    pipe.fit(X, y, clf__sample_weight=wt)

    Path(args.out_model).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipe": pipe, "classes": pipe.named_steps["clf"].classes_.tolist()},
                args.out_model)
    print("Wrote", args.out_model, "| classes:", pipe.named_steps["clf"].classes_.tolist())
