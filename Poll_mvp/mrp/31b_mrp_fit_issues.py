# -*- coding: utf-8 -*-
"""
31b_mrp_fit_issues.py
Fit issues MRP (multinomial softmax) on CES respondents, save posterior + meta.

Usage:
  export PRIORS=/path/to/ces.csv
  # Optional: export ISSUE_COL=CC24_mip_text   # if you prefer a free-text column
  PYTHONPATH=. python src/Poll_mvp/mrp/31b_mrp_fit_issues.py
"""
from __future__ import annotations
import os, json, re
from pathlib import Path
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az

# --------- Config ---------
PRIORS = os.environ.get("PRIORS")
OUT = Path("outputs/mrp")
OUT.mkdir(parents=True, exist_ok=True)

# ====== Recoders (minimal, consistent with approval script) ======
def recode_age_band(birthyr, survey_year=2024):
    a = pd.to_numeric(birthyr, errors="coerce")
    age = survey_year - a
    return pd.Categorical(pd.cut(age, [17,29,44,64,120],
                        labels=["18-29","30-44","45-64","65+"]))

def recode_sex(s):
    s = s.astype(str).str.strip().str.lower()
    x = pd.Series("F", index=s.index, dtype="object")
    x[s.str.startswith("m")] = "M"
    return pd.Categorical(x)

def recode_race_eth(race, hisp):
    h = hisp.astype(str).str.strip().str.lower().isin(["1","true","yes","y"]) if hisp is not None else pd.Series(False, index=race.index)
    rv = pd.to_numeric(race, errors="coerce")
    out = pd.Series("NH_Other", index=race.index, dtype="object")
    if rv.notna().any():
        out[h] = "Hispanic"
        out[(~h) & (rv==1)] = "NH_White"
        out[(~h) & (rv==2)] = "NH_Black"
        out[(~h) & (rv==4)] = "NH_Asian"
    else:
        s = race.astype(str).str.lower()
        out[h] = "Hispanic"
        out[(~h) & s.str.contains("white")] = "NH_White"
        out[(~h) & (s.str.contains("black")|s.str.contains("african"))] = "NH_Black"
        out[(~h) & s.str.contains("asian")] = "NH_Asian"
    return pd.Categorical(out)

def recode_edu(educ):
    v = pd.to_numeric(educ, errors="coerce")
    out = pd.Series("SomeCollege", index=educ.index, dtype="object")
    if v.notna().any():
        out[v<=3] = "HS_or_less"
        out[v>=6] = "BAplus"
        return pd.Categorical(out)
    e = educ.astype(str).str.lower()
    out[e.str.contains("less than|no hs|high school|hs diploma|ged")] = "HS_or_less"
    out[e.str.contains("associate|some college|2-year|aa")] = "SomeCollege"
    out[e.str.contains("bachelor|ba|bs|graduate|master|phd|jd|md|professional")] = "BAplus"
    return pd.Categorical(out)

def to_party3(pid7, pid3):
    if pid7 is not None:
        v = pd.to_numeric(pid7, errors="coerce").astype("Int64")
        lab = v.map({1:"Dem",2:"Dem",3:"Dem",4:"Ind",5:"Rep",6:"Rep",7:"Rep"})
    else:
        v = pd.to_numeric(pid3, errors="coerce").astype("Int64")
        lab = v.map({1:"Dem",2:"Rep",3:"Ind"})
    return pd.Categorical(lab)

def to_state_fips(s):
    s = pd.Series(s).astype(str).str.strip()
    digs = s.str.extract(r'(\d{1,2})')[0]
    return pd.Categorical(digs.str.zfill(2))

def to_county_fips(ss, cc):
    s = pd.Series(ss).astype(str)
    c = pd.Series(cc).astype(str)
    s2 = s.str.extract(r'(\d{1,2})')[0].fillna("").str.zfill(2)
    cnum = c.str.replace(r"\D", "", regex=True)
    is_c5 = cnum.str.len() >= 5
    fips = np.where(is_c5, cnum.str[-5:].str.zfill(5), s2 + cnum.str.zfill(3))
    return pd.Categorical(fips)

# ====== Canonical issue labels for the CC24_305 battery ======
# EDIT to match your CES 2024 codebook if needed.
CC24_305_LABELS = {
    1:  "Economy",
    2:  "Inflation",
    3:  "Immigration",
    4:  "Crime",
    5:  "Healthcare",
    6:  "Abortion",
    7:  "Guns",
    8:  "Climate",
    9:  "Education",
    10: "ForeignPolicy",
    11: "Taxes",
    12: "Housing",
    13: "Energy",
    14: "Democracy",
}

# Fallback keyword rules (used if ISSUE_COL / text is provided)
ISSUE_CANON_RULES = [
    ("Inflation",     ["inflation", "prices", "cost of living", "cost-of-living"]),
    ("Economy",       ["economy", "jobs", "unemployment", "wages"]),
    ("Immigration",   ["immigration", "border"]),
    ("Abortion",      ["abortion", "roe", "choice", "pro-life", "prolife", "pro life"]),
    ("Crime",         ["crime", "safety", "police", "violence"]),
    ("Healthcare",    ["health", "healthcare", "obamacare", "medicare", "medicaid", "drug prices"]),
    ("Guns",          ["guns", "gun", "2a", "second amendment", "firearm"]),
    ("Climate",       ["climate", "environment", "global warming", "carbon", "energy transition"]),
    ("Education",     ["education", "schools", "curriculum", "college", "student debt"]),
    ("ForeignPolicy", ["foreign", "ukraine", "israel", "china", "war", "terror"]),
    ("Taxes",         ["tax", "taxes"]),
    ("Housing",       ["housing", "rent", "mortgage"]),
    ("Energy",        ["energy", "oil", "gas", "electricity"]),
    ("Democracy",     ["democracy", "election", "voting", "vote", "rights"]),
]

def _canonize_free_text_issue(s: pd.Series) -> pd.Categorical:
    t = s.astype(str).str.lower()
    out = pd.Series(pd.NA, index=s.index, dtype="object")
    for label, kws in ISSUE_CANON_RULES:
        mask = False
        for kw in kws:
            mask = mask | t.str.contains(rf"\b{re.escape(kw)}\b", na=False)
        out[mask & out.isna()] = label
    return pd.Categorical(out)

def _collapse_issue_onehot(df: pd.DataFrame) -> pd.Categorical | None:
    """
    For wide one-hot like issue_Economy, issue_Immigration, ..., pick argmax per row.
    """
    issue_cols = [c for c in df.columns if c.lower().startswith("issue_")]
    if not issue_cols:
        return None
    sub = df[issue_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    maxv = sub.max(axis=1)
    is_max = sub.eq(maxv, axis=0)
    tie = is_max.sum(axis=1) != 1
    choice_idx = is_max.idxmax(axis=1)
    canon = choice_idx.where(~tie)
    canon = canon.str.replace(r"^issue_", "", regex=True)
    return pd.Categorical(canon)

def _resolve_from_cc24_305(df: pd.DataFrame) -> pd.Categorical | None:
    """
    Resolve issue from the CC24_305_* battery by taking the column with the highest value.
    Assumes larger number => more important/concern.
    """
    cols = [c for c in df.columns if re.fullmatch(r"CC24_305_\d+", c)]
    if not cols:
        return None
    sub = df[cols].apply(pd.to_numeric, errors="coerce")
    # If scale is descending (e.g., 1=Most Important), invert so 'higher is more'
    # We'll detect by comparing mean of col with suffix 1 vs suffix 2 and tweak if needed
    # (Light heuristic; adjust if your scale is known.)
    # For stability, just use argmin/argmax both and pick one with larger spread:
    argmax = sub.values.argmax(axis=1)
    argmin = sub.values.argmin(axis=1)
    # choose between argmax/argmin by which has larger std across rows
    use_argmin = np.nanstd(sub.values.min(axis=1)) > np.nanstd(sub.values.max(axis=1))
    winner_idx = argmin if use_argmin else argmax

    # map column index -> k suffix
    k_by_pos = [int(c.split("_")[-1]) for c in cols]
    chosen_k = np.array([k_by_pos[i] if i < len(k_by_pos) else np.nan for i in winner_idx])

    labels = pd.Series(chosen_k).map(CC24_305_LABELS)
    return pd.Categorical(labels)

def resolve_issue_column(df: pd.DataFrame) -> pd.Categorical:
    # 0) Try the CC24_305 battery first (present in your file)
    cc305 = _resolve_from_cc24_305(df)
    if cc305 is not None:
        print("Resolved issues from CC24_305_* battery.")
        return cc305

    # 1) Explicit env override (free-text)
    issue_col = os.environ.get("ISSUE_COL")
    if issue_col and issue_col in df.columns:
        print(f"Resolved issues from ISSUE_COL={issue_col}.")
        return _canonize_free_text_issue(df[issue_col])

    # 2) Common CES fields (free text or canonical)
    candidates = [
        "issue",
        "mip","MIP",
        "most_important_issue","mostimportantissue",
        "most_important_problem","mostimportantproblem",
        "CC24_most_important_problem","CC23_most_important_problem",
        "CC24_MIP","CC23_MIP"
    ]
    for c in candidates:
        if c in df.columns:
            print(f"Resolved issues from column: {c}")
            if c == "issue":
                return pd.Categorical(df[c].astype(str))
            return _canonize_free_text_issue(df[c])

    # 3) Wide one‑hot
    onehot = _collapse_issue_onehot(df)
    if onehot is not None:
        print("Resolved issues from wide one‑hot issue_* columns.")
        return onehot

    sample = ", ".join(sorted(df.columns)[:40])
    raise KeyError(
        "Could not resolve an issue column. "
        "Set env ISSUE_COL=<col_with_issue_text> or ensure CC24_305_* is present. "
        f"Columns seen (first 40): {sample}"
    )

# ====== Load CES & construct modeling frame ======
def load_ces(path: str) -> pd.DataFrame:
    """
    Load CES; build party/demos/geo/weights; resolve a canonical 'issue' category.
    Returns tidy rows with columns:
      issue, party3, age_band, sex, race_eth, edu, state_fips, county_fips, wt
    """
    # Read full file so issue resolution can inspect any columns it needs
    df_full = pd.read_csv(path)

    # --- party & demos ---
    pid7 = df_full["CC24_pid7"] if "CC24_pid7" in df_full.columns else (
           df_full["pid7"]      if "pid7"      in df_full.columns else None)
    party3   = to_party3(pid7, df_full["pid3"] if "pid3" in df_full.columns else None)
    sex      = recode_sex(df_full["gender4_t"] if "gender4_t" in df_full.columns else df_full["gender4"])
    age      = recode_age_band(df_full["birthyr"])
    race_eth = recode_race_eth(df_full["race"], df_full["hispanic"] if "hispanic" in df_full.columns else None)
    edu      = recode_edu(df_full["educ"])

    # --- state / county FIPS ---
    state_fips = None
    for cand in ["state_fips", "inputstate", "state"]:
        if cand in df_full.columns:
            state_fips = to_state_fips(df_full[cand])
            break
    if state_fips is None:
        state_fips = pd.Categorical(["00"] * len(df_full))

    county_fips = (
        to_county_fips(state_fips.astype(str), df_full["countyfips"])
        if "countyfips" in df_full.columns
        else pd.Categorical(["00000"] * len(df_full))
    )

    # --- weights ---
    wt = pd.to_numeric(
        df_full.get("commonweight_vv_post", df_full.get("commonweight", 1.0)),
        errors="coerce"
    ).fillna(1.0)

    # --- issues (canonical) ---
    issue_cat = resolve_issue_column(df_full)

    # --- tidy frame ---
    out = pd.DataFrame({
        "issue": issue_cat,
        "party3": party3,
        "age_band": age,
        "sex": sex,
        "race_eth": race_eth,
        "edu": edu,
        "state_fips": state_fips,
        "county_fips": county_fips,
        "wt": wt,
    }).dropna()

    # quick visibility
    counts = pd.Series(out["issue"]).value_counts(dropna=False)
    print("Issue coverage (top 12):")
    print(counts.head(12))
    print("N rows after dropna:", len(out))
    return out


# ====== Main ======
def main():
    if not PRIORS:
        raise SystemExit("Set $PRIORS to CES CSV (e.g., export PRIORS=/path/to/ces.csv).")

    df = load_ces(PRIORS)

    # helper: encode categories -> integer indices, save category lists
    def enc(s: pd.Series):
        c = s.astype("category")
        return c.cat.codes.values, list(c.cat.categories)

    # Collapse to multinomial counts
    y = pd.Categorical(df["issue"])
    K = len(y.categories)
    df["_k"] = y.codes  # 0..K-1

    group_cols = ["party3","age_band","sex","race_eth","edu","state_fips","county_fips"]

    tmp = (
        df.assign(w=df["wt"].astype(float))
          .groupby(group_cols + ["_k"], as_index=False, observed=True)
          .agg(cnt=("w","sum"))
    )

    # Pivot to [N_groups, K]; ensure all K classes exist as columns 0..K-1
    wide = tmp.pivot_table(index=group_cols, columns="_k", values="cnt", fill_value=0.0, observed=True)
    wide = wide.reindex(columns=range(K), fill_value=0.0).reset_index()

    cnt_mat = np.round(wide.drop(columns=group_cols).values).astype(int)
    n_obs   = cnt_mat.sum(axis=1).astype(int)
    good    = n_obs > 0
    wide    = wide.loc[good].reset_index(drop=True)
    cnt_mat = cnt_mat[good]
    n_obs   = n_obs[good]

    # Indices for model
    idx_party, parties   = enc(wide["party3"])
    idx_age,   ages      = enc(wide["age_band"])
    idx_sex,   sexes     = enc(wide["sex"])
    idx_race,  races     = enc(wide["race_eth"])
    idx_edu,   edus      = enc(wide["edu"])
    idx_state, states    = enc(wide["state_fips"])
    idx_county, counties = enc(wide["county_fips"])

    P,A,X,R,E,S,C = len(parties),len(ages),len(sexes),len(races),len(edus),len(states),len(counties)

    # ---- Model ----
    with pm.Model() as m:
        # class-specific intercepts/effects
        alpha   = pm.Normal("alpha", 0, 1.0, shape=K)
        b_party = pm.Normal("b_party", 0, 0.6, shape=(K, P))
        b_age   = pm.Normal("b_age",   0, 0.4, shape=(K, A))
        b_sex   = pm.Normal("b_sex",   0, 0.3, shape=(K, X))
        b_race  = pm.Normal("b_race",  0, 0.5, shape=(K, R))
        b_edu   = pm.Normal("b_edu",   0, 0.5, shape=(K, E))

        sigma_state  = pm.HalfNormal("sigma_state", 0.4, shape=K)
        a_state_raw  = pm.Normal("a_state_raw", 0, 1, shape=(K, S))
        a_state      = pm.Deterministic("a_state", a_state_raw * sigma_state[:, None])

        sigma_county = pm.HalfNormal("sigma_county", 0.3, shape=K)
        a_county_raw = pm.Normal("a_county_raw", 0, 1, shape=(K, C))
        a_county     = pm.Deterministic("a_county", a_county_raw * sigma_county[:, None])

        # logits: [N, K]
        eta = (
            alpha[None, :]
            + b_party[:, idx_party].T
            + b_age[:,   idx_age].T
            + b_sex[:,   idx_sex].T
            + b_race[:,  idx_race].T
            + b_edu[:,   idx_edu].T
            + a_state[:, idx_state].T
            + a_county[:, idx_county].T
        )

        # IDENTIFICATION: center logits across classes (sum-to-zero)
        eta_centered = eta - pm.math.mean(eta, axis=1, keepdims=True)
        p = pm.Deterministic("p", pm.math.softmax(eta_centered, axis=1))

        # Likelihood
        pm.Multinomial("y", n=n_obs, p=p, observed=cnt_mat)

        # Sampler (classic). For macOS/ARM, consider the JAX/Numpyro line below.
        idata = pm.sample(1000, tune=1000, target_accept=0.9, chains=4, random_seed=42)
        # JAX/Numpyro sampler (no PyTensor C compilation):
        # idata = pm.sampling_jax.sample_numpyro_nuts(
        #     draws=1000, tune=1000, chains=4, target_accept=0.9, random_seed=42
        # )

        az.to_netcdf(idata, OUT / "issues_idata.nc")

    # Metadata for post-strat
    meta = {
        "issue": list(y.categories),
        "party3": parties, "age_band": ages, "sex": sexes,
        "race_eth": races, "edu": edus, "state_fips": states, "county_fips": counties
    }
    (OUT / "issues_meta.json").write_text(json.dumps(meta, indent=2))
    print("Saved", OUT / "issues_idata.nc", "and", OUT / "issues_meta.json")

if __name__ == "__main__":
    main()
