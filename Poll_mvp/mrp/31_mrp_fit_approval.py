# -*- coding: utf-8 -*-
"""
31_mrp_fit_approval.py
Fit approval MRP on CES respondents (binary logistic with geo pooling),
save posterior (NetCDF) + category meta for post-strat.
"""
from __future__ import annotations
import os, json
from pathlib import Path
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az

PRIORS = os.environ.get("PRIORS")
OUT = Path("outputs/mrp")
OUT.mkdir(parents=True, exist_ok=True)

def recode_age_band(birthyr, survey_year=2024):
    a = pd.to_numeric(birthyr, errors="coerce")
    age = survey_year - a
    return pd.Categorical(pd.cut(age, [17,29,44,64,120],
                        labels=["18-29","30-44","45-64","65+"]))

def recode_sex(s):
    s = s.astype(str).str.strip().str.lower()
    x = pd.Series("F", index=s.index, dtype="object")
    x[s.str.startswith("m")] = "M"
    x[s.str.startswith("f")] = "F"
    return pd.Categorical(x)

def recode_race_eth(race, hisp):
    # hisp is truthy if respondent is Hispanic/Latino
    h = False
    if hisp is not None:
        h = hisp.astype(str).str.strip().str.lower().isin(["1","true","yes","y"])
    else:
        h = pd.Series(False, index=race.index)

    rv = pd.to_numeric(race, errors="coerce")
    out = pd.Series("NH_Other", index=race.index, dtype="object")

    # If we have numeric race codes, map them when NOT Hispanic
    # (common CCES coding: 1=White, 2=Black, 4=Asian; adjust if yours differs)
    if rv.notna().any():
        out[h] = "Hispanic"
        out[~h & (rv==1)] = "NH_White"
        out[~h & (rv==2)] = "NH_Black"
        out[~h & (rv==4)] = "NH_Asian"
    else:
        # text labels
        s = race.astype(str).str.lower()
        out[h] = "Hispanic"
        out[~h & s.str.contains("white", na=False)] = "NH_White"
        out[~h & (s.str.contains("black|african", na=False))] = "NH_Black"
        out[~h & s.str.contains("asian", na=False)] = "NH_Asian"

    return pd.Categorical(out, categories=["NH_White","NH_Black","NH_Asian","Hispanic","NH_Other"])


def recode_edu(educ):
    v = pd.to_numeric(educ, errors="coerce")
    out = pd.Series("SomeCollege", index=educ.index, dtype="object")
    if v.notna().any():
        out[v<=3] = "HS_or_less"
        out[v>=6] = "BAplus"
    else:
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
    s = s.astype(str).str.strip()
    digs = s.str.extract(r'(\d{1,2})')[0]
    return pd.Categorical(digs.str.zfill(2))

def to_county_fips(ss, cc):
    """
    Build 5-digit county FIPS.
    - If `cc` already looks like a 5-digit code, keep it (zero-pad to width 5).
    - Otherwise, treat `cc` as 3-digit county code and prefix 2-digit state FIPS from `ss`.
    Accepts Series/array/Categorical.
    """
    s = pd.Series(ss).astype(str)
    c = pd.Series(cc).astype(str)

    # normalize state to 2-digit
    s2 = s.str.extract(r'(\d{1,2})')[0].fillna("").str.zfill(2)

    # strip non-digits from county; detect if it's already 5-digit
    cnum = c.str.replace(r"\D", "", regex=True)
    is_c5 = cnum.str.len() >= 5

    # compose: if already 5 digits keep it, else state + 3-digit county
    fips = np.where(is_c5, cnum.str[-5:].str.zfill(5), s2 + cnum.str.zfill(3))
    return pd.Categorical(fips)


def load_ces(path: str) -> pd.DataFrame:
    """
    Load respondent microdata (CES). Build binary approval + party/demos/geo/weights.
    Returns: approve, party3, age_band, sex, race_eth, edu, state_fips, county_fips, wt
    """
    # CSV or Parquet
    is_parquet = str(path).lower().endswith((".parquet", ".parq", ".pq"))
    if is_parquet:
        df = pd.read_parquet(path)
    else:
        head = pd.read_csv(path, nrows=0)
        cols = set(head.columns)
        use = [c for c in [
            "presjob","approve","CC24_433a","CC24_433b",
            "CC24_pid7","pid7","pid3","gender4_t","gender4",
            "birthyr","race","hispanic","educ",
            "inputstate","state","state_fips","countyfips",
            "commonweight_vv_post","commonweight","weight","wgt","WEIGHT"
        ] if c in cols]
        df = pd.read_csv(path, usecols=use)

    # --- approval (binary) ---
    # Prefer CC24_433b when present (your file has it). Keep only 1..4; drop 8 (DK).
    if "CC24_433b" in df.columns:
        v = pd.to_numeric(df["CC24_433b"], errors="coerce")
        v = v.where(v.isin([1, 2, 3, 4]))  # set 8/other to NaN
        appr = pd.Series(np.nan, index=v.index, dtype="float")
        # Mapping B (3–4 = approve), as confirmed by your diagnostic
        appr[v >= 3] = 1.0
        appr[v <= 2] = 0.0

    elif "presjob" in df.columns:
        s = df["presjob"].astype(str).str.lower()
        appr = (s.str.contains("approve") & ~s.str.contains("disapprove")).astype(float)

    elif "CC24_433a" in df.columns:
        v = pd.to_numeric(df["CC24_433a"], errors="coerce")
        v = v.where(v.isin([1, 2, 3, 4]))
        appr = pd.Series(np.nan, index=v.index, dtype="float")
        # CC24_433a is the other item; keep your original 1–2 approve, 3–4 disapprove
        appr[v <= 2] = 1.0
        appr[v >= 3] = 0.0

    elif "approve" in df.columns:
        s = df["approve"].astype(str).str.lower()
        appr = (s.str.contains("approve") & ~s.str.contains("disapprove")).astype(float)

    else:
        raise ValueError("No recognizable approval column (CC24_433b / presjob / CC24_433a / approve).")

    df["_approve"] = appr


    # --- party/demos/geo/weights (unchanged logic) ---
    pid7 = df["CC24_pid7"] if "CC24_pid7" in df.columns else (df["pid7"] if "pid7" in df.columns else None)
    party3 = to_party3(pid7, df["pid3"] if "pid3" in df.columns else None)

    sex = recode_sex(df["gender4_t"] if "gender4_t" in df.columns else df["gender4"])
    age = recode_age_band(df["birthyr"])
    race_eth = recode_race_eth(df["race"], df["hispanic"] if "hispanic" in df.columns else None)
    edu = recode_edu(df["educ"])

    # ------------- geo -------------
    state_fips = None
    for cand in ["state_fips","inputstate","state"]:
        if cand in df.columns:
            state_fips = to_state_fips(df[cand])
            break
    if state_fips is None:
        state_fips = pd.Categorical(["00"] * len(df))

    if "countyfips" in df.columns:
        county_fips = to_county_fips(state_fips.astype(str), df["countyfips"])
    else:
        county_fips = pd.Categorical(["00000"] * len(df))

    wt = pd.to_numeric(
        df.get("commonweight_vv_post",
               df.get("commonweight",
                      df.get("weight", df.get("wgt", df.get("WEIGHT", 1.0))))),
        errors="coerce"
    ).fillna(1.0)

    out = pd.DataFrame({
        "approve": df["_approve"],
        "party3": party3,
        "age_band": age,
        "sex": sex,
        "race_eth": race_eth,
        "edu": edu,
        "state_fips": state_fips,
        "county_fips": county_fips,
        "wt": wt
    }).dropna(subset=["approve","party3","age_band","sex","race_eth","edu","state_fips","county_fips","wt"])

    return out




def main():
    if not PRIORS:
        raise SystemExit("Set $PRIORS to CES CSV/Parquet.")
    df = load_ces(PRIORS)

    def enc(s: pd.Series):
        c = s.astype("category")
        return c.cat.codes.values, list(c.cat.categories)

    # ---- Master vocab from PS (ACS) ----
    ps = pd.read_parquet("data/acs/ps_frame_bg.parquet")
    ps_states   = sorted(ps["state"].astype(str).str.zfill(2).unique().tolist())
    ps_counties = sorted((ps["state"].astype(str).str.zfill(2) +
                          ps["county"].astype(str).str.zfill(3)).unique().tolist())
    ps_state_set   = set(ps_states)
    ps_county_set  = set(ps_counties)

    # ---- Reconstruct proper SSCCC county_key in CES ----
    g = df.copy()
    s2 = g["state_fips"].astype(str).str.extract(r"(\d{1,2})")[0].fillna("").str.zfill(2)

    # Pull last 3 digits from whatever is in county_fips; if last digit is 0, assume ×10 → divide by 10
    cf  = g["county_fips"].astype(str).str.replace(r"\D", "", regex=True)
    last3 = cf.str[-3:].str.zfill(3)
    ends0 = last3.str[-1] == "0"
    c3_fix = np.where(ends0, (last3.astype(int) // 10).astype(int), last3.astype(int))
    c3_fix = pd.Series(c3_fix, index=g.index).astype(int).astype(str).str.zfill(3)

    g["county_key"] = s2 + c3_fix

    # ---- Keep only rows that exist in PS (required for post-strat) ----
    # State filter
    m_state = s2.isin(ps_state_set)
    if not m_state.all():
        dropped = int((~m_state).sum())
        print(f"Dropping {dropped} CES rows with states not in PS.")
        g = g.loc[m_state].copy()

    # County filter
    m_cty = g["county_key"].isin(ps_county_set)
    if not m_cty.all():
        dropped = int((~m_cty).sum())
        print(f"Dropping {dropped} CES rows with counties not in PS (after normalization).")
        g = g.loc[m_cty].copy()

    # ---- Weighted successes and group ----
    g["_k_wt"] = g["approve"] * g["wt"]
    group_cols = ["party3","age_band","sex","race_eth","edu","state_fips","county_key"]
    g = (g.groupby(group_cols, as_index=False, observed=True)
           .agg(k=("_k_wt","sum"), n=("wt","sum")))

    # integerize & clean
    g["k"] = g["k"].round().astype(int)
    g["n"] = g["n"].round().astype(int)
    g = g[(g["n"] > 0) & (g["k"] >= 0) & (g["k"] <= g["n"])].reset_index(drop=True)
    assert len(g) > 0, "No groups produced; check inputs."
    print("Groups:", len(g), "| sums: k=", g["k"].sum(), " n=", g["n"].sum())

    # ---- Indices (Demo from observed; Geo from PS master) ----
    idx_party, parties   = enc(g["party3"])
    idx_age,   ages      = enc(g["age_band"])
    idx_sex,   sexes     = enc(g["sex"])
    idx_race,  races     = enc(g["race_eth"])
    idx_edu,   edus      = enc(g["edu"])

    # States → PS master
    state_codes = pd.Categorical(
        g["state_fips"].astype(str).str.zfill(2), categories=ps_states
    ).codes
    if (state_codes < 0).any():
        bad = g.loc[state_codes < 0, "state_fips"].astype(str).unique()[:5]
        raise ValueError(f"31: CES states not in PS master list: {bad}")

    # Counties → PS master (SSCCC)
    county_codes = pd.Categorical(
        g["county_key"], categories=ps_counties
    ).codes
    if (county_codes < 0).any():
        bad = g.loc[county_codes < 0, "county_key"].astype(str).unique()[:5]
        raise ValueError(f"31: CES counties not in PS master list after normalization: {bad}")

    idx_state, states    = state_codes, ps_states
    idx_county, counties = county_codes, ps_counties

    # observed data
    k_obs = g["k"].values
    n_obs = g["n"].values

    P,A,X,R,E,S,C = len(parties), len(ages), len(sexes), len(races), len(edus), len(states), len(counties)

    with pm.Model() as m:
        alpha = pm.Normal("alpha", 0, 1.5)

        b_party = pm.Normal("b_party", 0, 0.8, shape=P)
        b_age   = pm.Normal("b_age",   0, 0.5, shape=A)
        b_sex   = pm.Normal("b_sex",   0, 0.3, shape=X)
        b_race  = pm.Normal("b_race",  0, 0.6, shape=R)
        b_edu   = pm.Normal("b_edu",   0, 0.6, shape=E)

        b_party_age  = pm.Normal("b_party_age",  0, 0.25, shape=(P,A))
        b_party_edu  = pm.Normal("b_party_edu",  0, 0.25, shape=(P,E))
        b_party_race = pm.Normal("b_party_race", 0, 0.25, shape=(P,R))

        sigma_state  = pm.HalfNormal("sigma_state", 0.6)
        a_state_raw  = pm.Normal("a_state_raw", 0, 1, shape=S)
        a_state      = pm.Deterministic("a_state", a_state_raw * sigma_state)

        sigma_county = pm.HalfNormal("sigma_county", 0.4)
        a_county_raw = pm.Normal("a_county_raw", 0, 1, shape=C)
        a_county     = pm.Deterministic("a_county", a_county_raw * sigma_county)

        eta = (
            alpha
            + b_party[idx_party] + b_age[idx_age] + b_sex[idx_sex] + b_race[idx_race] + b_edu[idx_edu]
            + b_party_age[idx_party, idx_age] + b_party_edu[idx_party, idx_edu] + b_party_race[idx_party, idx_race]
            + a_state[idx_state] + a_county[idx_county]
        )

        pm.Binomial("y", n=n_obs, logit_p=eta, observed=k_obs)
        idata = pm.sample(1000, tune=1000, target_accept=0.9, chains=4, random_seed=42)
        az.to_netcdf(idata, OUT/"approval_idata.nc")

    # Meta matches PS exactly (so 32’s mapping never fails)
    meta = {
        "party3": parties, "age_band": ages, "sex": sexes, "race_eth": races, "edu": edus,
        "state_fips": states,                   # == ps_states
        "county_fips": counties                 # == ps_counties (full list, SSCCC)
    }
    (OUT/"approval_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
