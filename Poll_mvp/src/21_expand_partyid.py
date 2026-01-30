# -*- coding: utf-8 -*-
"""
21_expand_partyid.py  (per-cell party probabilities, CES-calibrated)
Predict raw P(Dem), P(Ind), P(Rep) for each PS cell with the trained model,
then calibrate those probabilities so national and subgroup (race/edu/age) mixes
match CES pid7 (weighted).

Inputs:
  - data/acs/ps_frame_bg.parquet
  - data/priors/partyid_model.joblib
  - $PRIORS (env) path to CES CSV for target mix (pid7)
Output:
  - outputs/ps/ps_party_probs_cells.parquet  (prob_D, prob_I, prob_R per cell; calibrated)
"""
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# -------------------- CES recoders / targets --------------------
def to_party_label_from_pid7(pid7):
    """pid7 → Dem/Rep/Ind (leaners folded into parties)."""
    v = pd.to_numeric(pid7, errors="coerce").astype("Int64")
    return v.map({1: "Dem", 2: "Dem", 3: "Dem", 4: "Ind", 5: "Rep", 6: "Rep", 7: "Rep"})

def recode_race_eth(race, hisp):
    """Canonical race_eth; handles numeric or text race + hispanic flag."""
    h = hisp.astype(str).str.strip().str.lower().isin(["1", "true", "yes", "y"]) if hisp is not None else pd.Series(False, index=race.index)
    rv = pd.to_numeric(race, errors="coerce")
    out = pd.Series("NH_Other", index=race.index)
    if rv.notna().any():
        out[h] = "Hispanic"
        out[(~h) & (rv == 1)] = "NH_White"
        out[(~h) & (rv == 2)] = "NH_Black"
        out[(~h) & (rv == 4)] = "NH_Asian"
        return out
    s = race.astype(str).str.strip().str.lower()
    out[h] = "Hispanic"
    out[(~h) & s.str.contains("white")] = "NH_White"
    out[(~h) & (s.str.contains("black") | s.str.contains("african"))] = "NH_Black"
    out[(~h) & s.str.contains("asian")] = "NH_Asian"
    return out

def recode_edu(educ):
    """Map CES educ to HS_or_less / SomeCollege / BAplus (numeric or text)."""
    v = pd.to_numeric(educ, errors="coerce")
    out = pd.Series("SomeCollege", index=educ.index)
    if v.notna().any():
        # adjust bounds if your codebook differs
        out[v <= 3] = "HS_or_less"
        out[v >= 6] = "BAplus"
        return out
    e = educ.astype(str).str.strip().str.lower()
    out[e.str.contains("less than|no hs|high school|hs diploma|ged")] = "HS_or_less"
    out[e.str.contains("associate|some college|2-year|aa")] = "SomeCollege"
    out[e.str.contains("bachelor|ba|bs|graduate|master|phd|jd|md|professional")] = "BAplus"
    return out

def recode_age_band(birthyr, survey_year=2024):
    a = pd.to_numeric(birthyr, errors="coerce")
    age = survey_year - a
    return pd.cut(age, bins=[17, 29, 44, 64, 120], labels=["18-29", "30-44", "45-64", "65+"])

def ces_target_mix(ces_path: str) -> dict[str, float]:
    """National pid7 mix (weighted)."""
    head = pd.read_csv(ces_path, nrows=0)
    cols = set(head.columns)
    pid7 = "CC24_pid7" if "CC24_pid7" in cols else ("pid7" if "pid7" in cols else None)
    wt   = "commonweight_vv_post" if "commonweight_vv_post" in cols else ("commonweight" if "commonweight" in cols else None)
    df   = pd.read_csv(ces_path, usecols=[c for c in [pid7, wt] if c])
    y    = to_party_label_from_pid7(df[pid7])
    w    = pd.to_numeric(df.get(wt, 1.0), errors="coerce").fillna(1.0)
    tot  = float(w[y.notna()].sum())
    return {
        "Dem": float(w[y == "Dem"].sum() / tot),
        "Ind": float(w[y == "Ind"].sum() / tot),
        "Rep": float(w[y == "Rep"].sum() / tot),
    }

def ces_target_by_race(ces_path: str):
    head = pd.read_csv(ces_path, nrows=0); cols = set(head.columns)
    pid7 = "CC24_pid7" if "CC24_pid7" in cols else ("pid7" if "pid7" in cols else None)
    wt   = "commonweight_vv_post" if "commonweight_vv_post" in cols else ("commonweight" if "commonweight" in cols else None)
    use  = [c for c in [pid7, "race", "hispanic", wt] if c]
    df   = pd.read_csv(ces_path, usecols=use)
    y    = to_party_label_from_pid7(df[pid7])
    w    = pd.to_numeric(df.get(wt, 1.0), errors="coerce").fillna(1.0)
    re   = recode_race_eth(df.get("race"), df.get("hispanic"))
    T    = (pd.crosstab(re, y, w, aggfunc="sum")
            .reindex(columns=["Dem", "Ind", "Rep"], fill_value=0.0))
    return ((T.T / T.sum(axis=1)).T).to_dict(orient="index")

def ces_target_by_edu(ces_path: str):
    head = pd.read_csv(ces_path, nrows=0); cols = set(head.columns)
    pid7 = "CC24_pid7" if "CC24_pid7" in cols else ("pid7" if "pid7" in cols else None)
    wt   = "commonweight_vv_post" if "commonweight_vv_post" in cols else ("commonweight" if "commonweight" in cols else None)
    df   = pd.read_csv(ces_path, usecols=[c for c in [pid7, "educ", wt] if c])
    y    = to_party_label_from_pid7(df[pid7])
    w    = pd.to_numeric(df.get(wt, 1.0), errors="coerce").fillna(1.0)
    edu  = recode_edu(df["educ"])
    T    = (pd.crosstab(edu, y, w, aggfunc="sum")
            .reindex(columns=["Dem", "Ind", "Rep"], fill_value=0.0))
    return ((T.T / T.sum(axis=1)).T).to_dict(orient="index")

def ces_target_by_age(ces_path: str, survey_year=2024):
    head = pd.read_csv(ces_path, nrows=0); cols = set(head.columns)
    pid7 = "CC24_pid7" if "CC24_pid7" in cols else ("pid7" if "pid7" in cols else None)
    wt   = "commonweight_vv_post" if "commonweight_vv_post" in cols else ("commonweight" if "commonweight" in cols else None)
    df   = pd.read_csv(ces_path, usecols=[c for c in [pid7, "birthyr", wt] if c])
    y    = to_party_label_from_pid7(df[pid7])
    w    = pd.to_numeric(df.get(wt, 1.0), errors="coerce").fillna(1.0)
    ageb = recode_age_band(df["birthyr"], survey_year=survey_year)
    T    = (pd.crosstab(ageb, y, w, aggfunc="sum")
            .reindex(columns=["Dem", "Ind", "Rep"], fill_value=0.0))
    return ((T.T / T.sum(axis=1)).T).to_dict(orient="index")

# -------------------- Load PS + model, predict raw probs --------------------
PS  = pd.read_parquet("data/acs/ps_frame_bg.parquet")
mdl = joblib.load("data/priors/partyid_model.joblib")
pipe, classes = mdl["pipe"], mdl["classes"]   # e.g., ['Dem','Ind','Rep']

X = pd.DataFrame({
    "age_band": PS["age_band"],
    "sex":      PS["sex"],
    "race_eth": PS["race_eth"],
    "edu":      PS["edu"],
    "state":    PS["state"].astype(str).str.zfill(2),
    "county":   (PS["state"].astype(str).str.zfill(2) + PS["county"].astype(str).str.zfill(3))
})

probs = pipe.predict_proba(X)
P_raw = pd.DataFrame(probs, columns=classes, index=PS.index).rename(columns={"Dem":"prob_D","Ind":"prob_I","Rep":"prob_R"})

pp = pd.DataFrame({
    "state":       PS["state"].values,
    "county":      PS["county"].values,
    "tract":       PS["tract"].values,
    "block_group": PS["block_group"].values,
    "age_band":    PS["age_band"].values,
    "sex":         PS["sex"].values,
    "race_eth":    PS["race_eth"].values,
    "edu":         PS["edu"].values,
    "n_pop":       PS["n_pop"].values,
    "prob_D":      P_raw["prob_D"].values,
    "prob_I":      P_raw["prob_I"].values,
    "prob_R":      P_raw["prob_R"].values,
})

# -------------------- CES targets & calibration --------------------
ces_csv = os.environ.get("PRIORS")
if not ces_csv or not Path(ces_csv).exists():
    raise RuntimeError("Set $PRIORS to your CES CSV to calibrate party mix (pid7).")

# national calibration (logit offsets alpha)
target = ces_target_mix(ces_csv)  # {'Dem':x, 'Ind':y, 'Rep':z}
t_dem, t_ind, t_rep = target["Dem"], target["Ind"], target["Rep"]

eps = 1e-8
pD = pp["prob_D"].clip(eps, 1-eps).values
pI = pp["prob_I"].clip(eps, 1-eps).values
pR = pp["prob_R"].clip(eps, 1-eps).values
L  = np.stack([np.log(pD), np.log(pI), np.log(pR)], axis=1)   # class logits (up to constant)
w  = pp["n_pop"].values

def mix(alpha):
    S = L + alpha[None, :]
    S = S - S.max(axis=1, keepdims=True)
    e = np.exp(S); P = e / e.sum(axis=1, keepdims=True)
    return (w[:, None] * P).sum(axis=0) / (w.sum() + 1e-12)

alpha = np.zeros(3, dtype=float)
for _ in range(50):
    cur = mix(alpha)
    upd = np.log([t_dem, t_ind, t_rep]) - np.log(np.clip(cur, eps, 1.0))
    alpha += upd
    alpha -= alpha.mean()

# margins: race → edu → age (IPF-style)
S_nat  = L + alpha[None, :]
race_v = pp["race_eth"].values
edu_v  = pp["edu"].values
age_v  = pp["age_band"].values

ces_by_race = ces_target_by_race(ces_csv)
ces_by_edu  = ces_target_by_edu(ces_csv)
ces_by_age  = ces_target_by_age(ces_csv, survey_year=2024)

def apply_dim_pass(S_in, group_vals, targets_dict, iters=1):
    S = S_in.copy()
    for _ in range(iters):
        for gval, tgt in targets_dict.items():
            idx = np.where(group_vals == gval)[0]
            if idx.size == 0: continue
            tgt_vec = np.array([tgt.get("Dem",0.0), tgt.get("Ind",0.0), tgt.get("Rep",0.0)], dtype=float)
            # current mixture for this group
            Sg = S[idx, :] - S[idx, :].max(axis=1, keepdims=True)
            Pg = np.exp(Sg); Pg = Pg / Pg.sum(axis=1, keepdims=True)
            cur = (w[idx, None] * Pg).sum(axis=0) / (w[idx].sum() + 1e-12)
            # update offsets (centered)
            upd = np.log(np.clip(tgt_vec, eps, 1.0)) - np.log(np.clip(cur, eps, 1.0))
            upd -= upd.mean()
            S[idx, :] += upd[None, :]
    return S

# typically 2 outer cycles suffice
for _ in range(2):
    S_nat = apply_dim_pass(S_nat, race_v, ces_by_race, iters=1)
    S_nat = apply_dim_pass(S_nat, edu_v,  ces_by_edu,  iters=1)
    S_nat = apply_dim_pass(S_nat, age_v,  ces_by_age,  iters=1)

# final calibrated probs
S_fin = S_nat - S_nat.max(axis=1, keepdims=True)
P_fin = np.exp(S_fin); P_fin = P_fin / P_fin.sum(axis=1, keepdims=True)
pp["prob_D"], pp["prob_I"], pp["prob_R"] = P_fin[:, 0], P_fin[:, 1], P_fin[:, 2]

# sanity: national mix
nat = (pp[["prob_D","prob_I","prob_R"]].mul(pp["n_pop"], axis=0).sum() / pp["n_pop"].sum())
print("Calibrated national party mix (%):", (nat * 100).round(1).to_dict())

# write
Path("outputs/ps").mkdir(parents=True, exist_ok=True)
pp.to_parquet("outputs/ps/ps_party_probs_cells.parquet", index=False)
print("Wrote outputs/ps/ps_party_probs_cells.parquet | rows:", len(pp))
