# -*- coding: utf-8 -*-
"""
30_calibrate_and_project_party_only.py
Calibrate party priors to the current wave and project approval to BG/tract/county.

Inputs:
  --wave_json   outputs/waves/<DATE>/constraints.json   (from step 00)
  --priors_json data/priors/priors_party.json           (from step 10)
  --ps_bg       outputs/ps/ps_party_bg.parquet          (from step 20)
Outputs:
  outputs/projections/<DATE>/{bg,tract,county}_approval.{parquet,csv}

Usage:
  PYTHONPATH=. python src/Poll_mvp/src/30_calibrate_and_project_party_only.py \
    --wave_json outputs/waves/2025-05-20/constraints.json \
    --priors_json data/priors/priors_party.json \
    --ps_bg outputs/ps/ps_party_bg.parquet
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
        f = float(x)
        return f/100.0 if f > 1.0 else f
    except Exception:
        return None

def load_wave_targets(wave_json: Path):
    D = json.loads(Path(wave_json).read_text())
    nat = _to_prob(D.get("national",{}).get("approve_pct"))
    bp  = {}
    for k,v in (D.get("by_party") or {}).items():
        if not isinstance(v, dict): continue
        t = _to_prob(v.get("approve_pct"))
        if t is None: continue
        # normalize labels to our canonical set
        lk = k.strip().lower()
        if lk.startswith("dem"): bp["Democrats"] = t
        elif lk.startswith("rep") or "gop" in lk: bp["Republicans"] = t
        elif lk.startswith("ind") or "american" in lk: bp["Independents"] = t
    return nat, bp

def load_priors(priors_json: Path):
    rows = json.loads(Path(priors_json).read_text())
    prior = {}
    for r in rows:
        g = r.get("party")
        p = r.get("p_approve")
        if g in PARTIES and p is not None:
            prior[g] = float(p)
    # sanity fallback
    for g in PARTIES:
        prior.setdefault(g, 0.5)
    return prior

def calibrate(prior: dict, nat_target: float | None, by_party: dict):
    """
    If by_party targets exist → set calibrated = targets exactly.
    Else solve a single delta so national mixture matches nat_target using prior's party weights.
    """
    if by_party:
        return {g: by_party.get(g, prior[g]) for g in PARTIES}

    if nat_target is None:
        return prior

    # use prior mix weights for national calibration
    # assume equal party weights if unknown; here we use 1/3 each
    w = {g: 1/3 for g in PARTIES}
    # solve delta in logit space by bisection
    def logit(p): return np.log(p/(1-p))
    def inv(x): return 1/(1+np.exp(-x))
    a = -6.0; b = 6.0
    for _ in range(50):
        m = 0.5*(a+b)
        mix = sum(w[g]*inv(logit(prior[g])+m) for g in PARTIES)
        if mix < nat_target: a = m
        else: b = m
    delta = 0.5*(a+b)
    return {g: inv(logit(prior[g])+delta) for g in PARTIES}

def project(ps_bg_path: Path, calibrated: dict, outdir: Path):
    ps = pd.read_parquet(ps_bg_path)
    ps["approve_hat"] = (ps["pi_D"]*calibrated["Democrats"] +
                         ps["pi_R"]*calibrated["Republicans"] +
                         ps["pi_I"]*calibrated["Independents"])

    outdir.mkdir(parents=True, exist_ok=True)
    cols = ["state","county","tract","block_group","pi_D","pi_R","pi_I","approve_hat"]
    ps[cols].to_parquet(outdir/"bg_approval.parquet", index=False)
    ps[cols].to_csv(outdir/"bg_approval.csv", index=False)

    # roll up (equal-weight; if you add pop later, use it as weight)
    agg = {"approve_hat":"mean","pi_D":"mean","pi_R":"mean","pi_I":"mean"}
    tract = (ps.groupby(["state","county","tract"], as_index=False)
               .agg(agg))
    county = (ps.groupby(["state","county"], as_index=False)
                .agg(agg))

    tract.to_parquet(outdir/"tract_approval.parquet", index=False)
    tract.to_csv(outdir/"tract_approval.csv", index=False)
    county.to_parquet(outdir/"county_approval.parquet", index=False)
    county.to_csv(outdir/"county_approval.csv", index=False)

    print("Wrote:", outdir)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave_json", required=True)
    ap.add_argument("--priors_json", required=True)
    ap.add_argument("--ps_bg", required=True)
    ap.add_argument("--outdir")
    args = ap.parse_args()

    date = Path(args.wave_json).parts[-2] if "waves" in str(args.wave_json) else "wave"
    outdir = Path(args.outdir or f"outputs/projections/{date}")

    nat, by_party = load_wave_targets(Path(args.wave_json))
    prior = load_priors(Path(args.priors_json))
    calibrated = calibrate(prior, nat, by_party)

    print("Targets (by party):", by_party or "(none) — using national only")
    print("Priors:", prior)
    print("Calibrated:", calibrated)

    project(Path(args.ps_bg), calibrated, outdir)

if __name__ == "__main__":
    main()
