# -*- coding: utf-8 -*-
"""
30_calibrate_and_project_multi.py  (per-cell party probs)
Calibrate party priors to the current wave (by-party if present, else national),
then project approval to BG/tract/county using per-cell party probabilities.

Inputs:
  --wave_json    outputs/waves/<DATE>/constraints.json
  --priors_cells data/priors/priors_cells.parquet
  --party_probs  outputs/ps/ps_party_probs_cells.parquet   (from step 21)
Outputs:
  outputs/projections/<DATE>/{bg,tract,county}_approval.{parquet,csv}
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

PARTIES = ["Democrats","Republicans","Independents"]

def _to_prob(x):
    if x is None: return None
    try:
        f=float(x); return f/100.0 if f>1 else f
    except: return None

def load_wave_targets(fp: Path):
    D = json.loads(fp.read_text())
    nat = _to_prob(D.get("national", {}).get("approve_pct"))
    bp  = {}
    for k, v in (D.get("by_party") or {}).items():
        if not isinstance(v, dict): continue
        p = _to_prob(v.get("approve_pct"))
        if p is None: continue
        lk = k.strip().lower()
        if lk.startswith("dem"): bp["Democrats"]   = p
        elif lk.startswith("rep") or "gop" in lk: bp["Republicans"] = p
        elif lk.startswith("ind") or "american" in lk: bp["Independents"] = p
    return nat, bp

def logit(p): return np.log(p/(1-p))
def inv(x):   return 1/(1+np.exp(-x))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave_json",    required=True)
    ap.add_argument("--priors_cells", default="data/priors/priors_cells.parquet")
    ap.add_argument("--party_probs",  default="outputs/ps/ps_party_probs_cells.parquet")
    ap.add_argument("--outdir")
    args = ap.parse_args()

    date = Path(args.wave_json).parts[-2] if "waves" in str(args.wave_json) else "wave"
    outdir = Path(args.outdir or f"outputs/projections/{date}")
    outdir.mkdir(parents=True, exist_ok=True)

    nat, by_party = load_wave_targets(Path(args.wave_json))
    pri = pd.read_parquet(args.priors_cells)     # [party, age_band, sex, race_eth, edu, p_prior]
    pp  = pd.read_parquet(args.party_probs)      # [state, county, tract, block_group, age_band, sex, race_eth, edu, n_pop, prob_D, prob_I, prob_R]

    # ---- build per-cell party weights w_{z,g} from party probs ----
    pp_w = pp[["age_band","sex","race_eth","edu","n_pop","prob_D","prob_I","prob_R"]].copy()
    pp_w["w_D"] = pp_w["n_pop"] * pp_w["prob_D"]
    pp_w["w_R"] = pp_w["n_pop"] * pp_w["prob_R"]
    pp_w["w_I"] = pp_w["n_pop"] * pp_w["prob_I"]
    cell_dims = ["age_band","sex","race_eth","edu"]

    # join priors per party to the weights
    pri_cell = pri.merge(
        pp_w[cell_dims+["w_D","w_R","w_I"]], on=cell_dims, how="left"
    )

    # choose the weight column for each party
    pri_cell["w_party"] = np.where(pri_cell["party"]=="Democrats",   pri_cell["w_D"],
                        np.where(pri_cell["party"]=="Republicans", pri_cell["w_R"],
                                    pri_cell["w_I"]))

    # solver: bisection for one party delta given weights + priors and target q
    def solve_delta(logit_p, weights, q, iters=50):
        a,b = -10.0, 10.0
        def mix(d):
            return float(np.sum(weights * (1.0/(1.0+np.exp(-(logit_p + d))))) / (np.sum(weights)+1e-12))
        for _ in range(iters):
            m = 0.5*(a+b)
            (a,b) = (m,b) if mix(m) < q else (a,m)
        return 0.5*(a+b)

    # precompute logit priors
    eps = 1e-6
    pri_cell["p_clip"]  = pri_cell["p_prior"].clip(eps, 1-eps)
    pri_cell["logit_p"] = np.log(pri_cell["p_clip"]/(1-pri_cell["p_clip"]))

    deltas = {"Democrats":0.0, "Republicans":0.0, "Independents":0.0}

    if by_party:
        for g in deltas.keys():
            qg = by_party.get(g, None)
            if qg is None: continue
            sub = pri_cell.loc[pri_cell["party"]==g, ["logit_p","w_party"]].dropna()
            if len(sub)==0 or not (0<qg<1): continue
            deltas[g] = solve_delta(sub["logit_p"].values, sub["w_party"].values, qg)
    else:
        # national-only calibration: single delta that matches nat when using national party weights
        # approximate by solving a single delta on the whole cell set weighted by expected party membership
        if nat is not None and 0<nat<1:
            # expected party membership weights per cell:
            w_tot = pp_w["w_D"] + pp_w["w_R"] + pp_w["w_I"]
            # use overall average logit prior across parties as a proxy (weighted)
            pri_cell["w_any"] = pri_cell["w_party"]      # same column for each party slice
            sub = pri_cell[["logit_p","w_any"]].dropna()
            delta_all = solve_delta(sub["logit_p"].values, sub["w_any"].values, nat)
            for g in deltas: deltas[g] = delta_all

    # calibrated per-cell party approvals p*_{z,g} = sigmoid(logit(p) + delta_g)
    pri_cell["delta_party"] = pri_cell["party"].map(deltas)
    pri_cell["p_calib"] = 1.0/(1.0 + np.exp(-(pri_cell["logit_p"] + pri_cell["delta_party"])))

    # pivot to wide by party for one-pass join
    pri_w = (pri_cell
            .pivot_table(index=cell_dims, columns="party", values="p_calib")
            .reset_index()
            .rename(columns={"Democrats":"pcal_D","Republicans":"pcal_R","Independents":"pcal_I"}))

    # mix with per-cell party probabilities → expected approval per cell
    ppj = pp.merge(pri_w, on=cell_dims, how="left")
    ppj["p_cell"] = (ppj["prob_D"]*ppj["pcal_D"].fillna(0.0) +
                    ppj["prob_R"]*ppj["pcal_R"].fillna(0.0) +
                    ppj["prob_I"]*ppj["pcal_I"].fillna(0.0))
    ppj["approve_contrib"] = ppj["n_pop"]*ppj["p_cell"]

    # aggregate to BG / tract / county as before, but use ppj:
    bg = (ppj.groupby(["state","county","tract","block_group"], as_index=False)
            .agg(n_pop=("n_pop","sum"), approve_sum=("approve_contrib","sum")))
    bg["approve"] = bg["approve_sum"]/bg["n_pop"]

    # ---- party weights for national-only calibration (expected party mix nationwide) ----
    totN = pp["n_pop"].sum()
    w_party = {
        "Democrats":   float((pp["n_pop"]*pp["prob_D"]).sum()/totN),
        "Republicans": float((pp["n_pop"]*pp["prob_R"]).sum()/totN),
        "Independents":float((pp["n_pop"]*pp["prob_I"]).sum()/totN),
    }

    # ---- per-party deltas (exact if by_party present; else single delta by national mix) ----
    eps = 1e-6
    pri["p_prior_clip"] = pri["p_prior"].clip(eps,1-eps)
    deltas = {g:0.0 for g in PARTIES}
    if by_party:
        for g,tgt in by_party.items():
            mp = float(pri.loc[pri["party"]==g, "p_prior"].mean())
            if 0<mp<1 and 0<tgt<1:
                deltas[g] = logit(tgt) - logit(mp)
    elif nat is not None and 0<nat<1:
        # solve single delta so mixture matches nat using national party weights
        def mix(delta):
            s=0.0
            for g,wg in w_party.items():
                mp = float(pri.loc[pri["party"]==g, "p_prior"].mean())
                s += wg * inv(logit(mp)+delta)
            return s
        a,b=-6,6
        for _ in range(50):
            m=0.5*(a+b)
            if mix(m)<nat: a=m
            else: b=m
        delta=0.5*(a+b)
        for g in PARTIES: deltas[g]=delta

    # calibrated party approvals
    calibrated = {
        "Democrats":   inv(logit(float(pri.loc[pri["party"]=="Democrats","p_prior"].mean())) + deltas["Democrats"]),
        "Republicans": inv(logit(float(pri.loc[pri["party"]=="Republicans","p_prior"].mean())) + deltas["Republicans"]),
        "Independents":inv(logit(float(pri.loc[pri["party"]=="Independents","p_prior"].mean())) + deltas["Independents"]),
    }

    # ---- expected approval per cell from per-party probabilities ----
    pD = float(calibrated["Democrats"]);   pR = float(calibrated["Republicans"]);   pI = float(calibrated["Independents"])
    pp["p_cell"] = pp["prob_D"]*pD + pp["prob_R"]*pR + pp["prob_I"]*pI
    pp["approve_contrib"] = pp["n_pop"] * pp["p_cell"]

    # ---- aggregate to geographies ----
    bg = (pp.groupby(["state","county","tract","block_group"], as_index=False)
             .agg(n_pop=("n_pop","sum"), approve_sum=("approve_contrib","sum")))
    bg["approve"] = bg["approve_sum"]/bg["n_pop"]
    cols = ["state","county","tract","block_group","n_pop","approve"]
    bg[cols].to_parquet(outdir/"bg_approval.parquet", index=False);      bg[cols].to_csv(outdir/"bg_approval.csv", index=False)

    def wavg(df, val, w): return float(np.average(df[val], weights=df[w]))
    tract = (bg.groupby(["state","county","tract"], as_index=False)
               .apply(lambda g: pd.Series({"n_pop": float(g["n_pop"].sum()), "approve": wavg(g,"approve","n_pop")})))
    county = (bg.groupby(["state","county"], as_index=False)
                .apply(lambda g: pd.Series({"n_pop": float(g["n_pop"].sum()), "approve": wavg(g,"approve","n_pop")})))

    tract.to_parquet(outdir/"tract_approval.parquet", index=False);  tract.to_csv(outdir/"tract_approval.csv", index=False)
    county.to_parquet(outdir/"county_approval.parquet", index=False);county.to_csv(outdir/"county_approval.csv", index=False)

    print("Calibrated party approvals:", {k: round(v,4) for k,v in calibrated.items()})
    print("Wrote projections to", outdir)

if __name__ == "__main__":
    main()
