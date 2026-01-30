# -*- coding: utf-8 -*-
"""
30_mrp_calibrate_to_wave.py
Calibrate MRP draws to wave aggregates (approval):
- by-party deltas (if by-party targets present), else national delta
- apply deltas to per-party cell logits for each draw, recompute p_cell, aggregate
Writes calibrated BG posterior mean/CI.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import arviz as az

def _to_prob(x):
    if x is None: return None
    try: f=float(x); return f/100.0 if f>1 else f
    except: return None

def load_wave_targets(fp: Path):
    D = json.loads(fp.read_text())
    nat = _to_prob(D.get("national",{}).get("approve_pct"))
    bp={}
    for k,v in (D.get("by_party") or {}).items():
        if isinstance(v,dict):
            p=_to_prob(v.get("approve_pct"))
            if p is None: continue
            lk=k.strip().lower()
            if lk.startswith("dem"): bp["Dem"]=p
            elif lk.startswith("rep") or "gop" in lk: bp["Rep"]=p
            elif lk.startswith("ind"): bp["Ind"]=p
    return nat, bp

def main(wave="2025-05-20", draw_sel=300):
    # Load MRP posterior (approval)
    idata = az.from_netcdf("outputs/mrp/approval_idata.nc").posterior
    idata = idata.stack(sample=("chain","draw"))
    if idata.sizes["sample"]>draw_sel:
        keep = np.linspace(0, idata.sizes["sample"]-1, draw_sel, dtype=int)
        idata = idata.isel(sample=keep)

    meta  = json.loads(Path("outputs/mrp/approval_meta.json").read_text())
    # per-cell party probs for integration
    pp = pd.read_parquet("outputs/ps/ps_party_probs_cells.parquet")

    # map indices
    def idx(series, levels):
        cat = pd.Categorical(series, categories=levels)
        c = cat.codes.values
        return np.where(c<0, 0, c)

    idx_age   = idx(pp["age_band"], meta["age_band"])
    idx_sex   = idx(pp["sex"], meta["sex"])
    idx_race  = idx(pp["race_eth"], meta["race_eth"])
    idx_edu   = idx(pp["edu"], meta["edu"])
    idx_state = idx(pp["state"].astype(str).str.zfill(2), meta["state_fips"])
    idx_county= idx((pp["state"].astype(str).str.zfill(2)+pp["county"].astype(str).str.zfill(3)), meta["county_fips"])

    party_lvls = meta["party3"]; pD=party_lvls.index("Dem"); pI=party_lvls.index("Ind"); pR=party_lvls.index("Rep")

    alpha        = idata["alpha"].values
    b_party      = idata["b_party"].values
    b_age        = idata["b_age"].values
    b_sex        = idata["b_sex"].values
    b_race       = idata["b_race"].values
    b_edu        = idata["b_edu"].values
    b_party_age  = idata["b_party_age"].values
    b_party_edu  = idata["b_party_edu"].values
    b_party_race = idata["b_party_race"].values
    a_state      = idata["a_state"].values
    a_county     = idata["a_county"].values

    # base terms per sample,row
    n = len(pp); samp = alpha.shape[0]
    base = (alpha[:,None]
            + b_age[:, idx_age] + b_sex[:, idx_sex] + b_race[:, idx_race] + b_edu[:, idx_edu]
            + a_state[:, idx_state] + a_county[:, idx_county])

    def eta_for_party(pix):
        return (base + b_party[:, [pix]]
                + b_party_age[:, pix, idx_age] + b_party_edu[:, pix, idx_edu] + b_party_race[:, pix, idx_race])

    etaD = eta_for_party(pD); etaI = eta_for_party(pI); etaR = eta_for_party(pR)

    # wave targets
    nat, by_party = load_wave_targets(Path(f"outputs/waves/{wave}/constraints.json"))

    # solve deltas per draw so by-party (or national) targets are met
    n_pop = pp["n_pop"].values
    probD = pp["prob_D"].values; probI = pp["prob_I"].values; probR = pp["prob_R"].values

    def solve_delta_single(eta, weights, target):
        # find d s.t. mean(sigmoid(eta + d), weights) == target
        a,b=-10,10
        for _ in range(40):
            m=0.5*(a+b)
            p = 1/(1+np.exp(-(eta + m)))
            mix = (weights*p).sum()/(weights.sum()+1e-12)
            if mix < target: a=m
            else: b=m
        return 0.5*(a+b)

    # weights for party splits per draw
    wD = n_pop*probD; wI = n_pop*probI; wR = n_pop*probR

    # per-draw deltas
    dD = np.zeros(samp); dI = np.zeros(samp); dR = np.zeros(samp)
    if by_party:
        for s in range(samp):
            if "Dem" in by_party: dD[s] = solve_delta_single(etaD[s], wD, by_party["Dem"])
            if "Ind" in by_party: dI[s] = solve_delta_single(etaI[s], wI, by_party["Ind"])
            if "Rep" in by_party: dR[s] = solve_delta_single(etaR[s], wR, by_party["Rep"])
    elif nat is not None:
        # single delta across parties (approximate)
        for s in range(samp):
            a,b=-10,10
            for _ in range(40):
                m=0.5*(a+b)
                p = (probD*(1/(1+np.exp(-(etaD[s]+m)))) +
                     probI*(1/(1+np.exp(-(etaI[s]+m)))) +
                     probR*(1/(1+np.exp(-(etaR[s]+m)))))
                mix = (n_pop*p).sum()/(n_pop.sum()+1e-12)
                if mix < nat: a=m
                else: b=m
            dD[s]=dI[s]=dR[s]=0.5*(a+b)

    # calibrated per-cell approval draws
    pcell = (probD[None,:]*(1/(1+np.exp(-(etaD + dD[:,None])))) +
             probI[None,:]*(1/(1+np.exp(-(etaI + dI[:,None])))) +
             probR[None,:]*(1/(1+np.exp(-(etaR + dR[:,None])))))

    contrib = pcell * n_pop[None,:]  # [sample, rows]

    # aggregate to BG
    pp_keys = pp[["state","county","tract","block_group"]].copy()
    pp_keys["idx"] = np.arange(len(pp))
    grp = pp_keys.groupby(["state","county","tract","block_group"])["idx"].apply(lambda s: s.values).to_dict()

    rows=[]
    for geok, idxs in grp.items():
        wsum = n_pop[idxs].sum()
        draws = contrib[:, idxs].sum(axis=1)/(wsum+1e-12)
        rows.append([*geok, wsum, draws.mean(), np.quantile(draws,0.1), np.quantile(draws,0.9)])
    bg = pd.DataFrame(rows, columns=["state","county","tract","block_group","n_pop","mean","lo","hi"])
    out = Path(f"outputs/mrp/posterior/{wave}_bg_approval.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    bg.to_parquet(out, index=False)
    print("Wrote", out)

if __name__ == "__main__":
    main()
