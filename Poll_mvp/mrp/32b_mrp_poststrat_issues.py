# -*- coding: utf-8 -*-
"""
32b_mrp_poststrat_issues.py (streaming, low-memory)
Post-stratify multinomial issues MRP to BG/tract/county and write:
- outputs/mrp/posterior/{WAVE}_bg_issues.parquet   (long: one row per geo × issue, p in 0..1)
- outputs/mrp/posterior/{WAVE}_tract_issues.parquet
- outputs/mrp/posterior/{WAVE}_county_issues.parquet
- outputs/mrp/posterior/{WAVE}_issues_cells.parquet  (national cells: age×sex×race×edu × issue)
"""
from __future__ import annotations
import json, os
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import arviz as az

WAVE = os.environ.get("WAVE", "2025-05-20")
OUTP = Path("outputs/mrp/posterior"); OUTP.mkdir(parents=True, exist_ok=True)

# Tunables for memory
DRAW_BATCH = int(os.environ.get("DRAW_BATCH", 10))     # draws per mini-batch
CHUNK_ROWS = int(os.environ.get("CHUNK_ROWS", 30000))  # PS rows per chunk

def load_ps() -> pd.DataFrame:
    ps = pd.read_parquet("data/acs/ps_frame_bg.parquet")
    req = {"state","county","tract","block_group","age_band","sex","race_eth","edu"}
    missing = [c for c in req if c not in ps.columns]
    if missing:
        raise KeyError(f"ps_frame_bg.parquet missing columns: {missing}")
    # strings / padding
    ps["state"] = ps["state"].astype(str).str.zfill(2)
    ps["county"] = ps["county"].astype(str).str.zfill(3)
    ps["tract"] = ps["tract"].astype(str).str.zfill(6)
    ps["block_group"] = ps["block_group"].astype(str).str.zfill(1)
    for c in ["age_band","sex","race_eth","edu"]:
        ps[c] = ps[c].astype(str)
    # population column
    if "n_pop" not in ps.columns:
        for alt in ["pop", "N", "population", "weight"]:
            if alt in ps.columns:
                ps = ps.rename(columns={alt: "n_pop"})
                break
    if "n_pop" not in ps.columns:
        raise KeyError("ps_frame_bg.parquet must contain n_pop (or alias pop/N/weight).")
    ps["n_pop"] = pd.to_numeric(ps["n_pop"], errors="coerce").fillna(0.0)
    return ps

def idx_from_levels(series, levels):
    s = pd.Series(series).astype(str)
    lvls = [str(x) for x in levels]
    cat = pd.Categorical(s, categories=lvls)
    codes = cat.codes
    return np.where(codes < 0, 0, codes)

def get_sample_first(ppc, name: str):
    x = ppc[name]
    if "sample" not in x.dims:
        x = x.stack(sample=("chain","draw"))
    dims = list(x.dims)
    dims.remove("sample")
    x = x.transpose("sample", *dims)
    return x.values

def softmax32(z, axis=-1):
    # stable softmax in float32
    z = z.astype(np.float32, copy=False)
    z = z - np.max(z, axis=axis, keepdims=True)
    ez = np.exp(z, dtype=np.float32)
    return ez / (np.sum(ez, axis=axis, keepdims=True) + 1e-12)

def make_geoid(state, county, tract, bg):
    return str(state).zfill(2)+str(county).zfill(3)+str(tract).zfill(6)+str(bg).zfill(1)

def poststrat_issues(draw_sel=300, chunk=CHUNK_ROWS, draw_batch=DRAW_BATCH):
    # --- load posterior ---
    idata = az.from_netcdf("outputs/mrp/issues_idata.nc")
    meta  = json.loads(Path("outputs/mrp/issues_meta.json").read_text())
    issues = list(meta["issue"])

    # stack / subsample
    ppc = idata.posterior.stack(sample=("chain","draw"))
    S_all = ppc.sizes["sample"]
    if S_all > draw_sel:
        keep = np.linspace(0, S_all - 1, draw_sel, dtype=int)
        ppc = ppc.isel(sample=keep)
    S = ppc.sizes["sample"]

    # sample-first arrays (cast to float32 to cut memory)
    alpha       = get_sample_first(ppc, "alpha").astype(np.float32)      # [S, K]
    b_party     = get_sample_first(ppc, "b_party").astype(np.float32)    # [S, K, P]
    b_age       = get_sample_first(ppc, "b_age").astype(np.float32)      # [S, K, A]
    b_sex       = get_sample_first(ppc, "b_sex").astype(np.float32)      # [S, K, X]
    b_race      = get_sample_first(ppc, "b_race").astype(np.float32)     # [S, K, R]
    b_edu       = get_sample_first(ppc, "b_edu").astype(np.float32)      # [S, K, E]
    a_state     = get_sample_first(ppc, "a_state").astype(np.float32)    # [S, K, S]
    a_county    = get_sample_first(ppc, "a_county").astype(np.float32)   # [S, K, C]
    S, K = alpha.shape
    print(f"Using {S} draws × {K} issues (float32).")

    # --- PS + party mix ---
    ps = load_ps()
    keys = ["state","county","tract","block_group","age_band","sex","race_eth","edu"]
    pp = pd.read_parquet("outputs/ps/ps_party_probs_cells.parquet")
    for c in ["prob_D","prob_I","prob_R"]:
        if c not in pp.columns:
            pp[c] = 0.0

    psj = ps.merge(pp[keys + ["prob_D","prob_I","prob_R"]], on=keys, how="left")
    psj[["prob_D","prob_I","prob_R"]] = psj[["prob_D","prob_I","prob_R"]].fillna(0.0)

    # normalize party mix to sum=1 (equal thirds if all zero)
    ssum = psj.eval("prob_D + prob_I + prob_R").to_numpy()
    mask = ssum > 1e-9
    psj.loc[mask, ["prob_D","prob_I","prob_R"]] = psj.loc[mask, ["prob_D","prob_I","prob_R"]].div(ssum[mask], axis=0)
    psj.loc[~mask, ["prob_D","prob_I","prob_R"]] = (1/3, 1/3, 1/3)

    # indices to model levels
    ia = idx_from_levels(psj["age_band"],  meta["age_band"])
    ix = idx_from_levels(psj["sex"],       meta["sex"])
    ir = idx_from_levels(psj["race_eth"],  meta["race_eth"])
    ie = idx_from_levels(psj["edu"],       meta["edu"])
    is_ = idx_from_levels(psj["state"],    meta["state_fips"])
    ic = idx_from_levels(psj["state"] + psj["county"], meta["county_fips"])

    # party order
    pD = meta["party3"].index("Dem") if "Dem" in meta["party3"] else 0
    pI = meta["party3"].index("Ind") if "Ind" in meta["party3"] else 1
    pR = meta["party3"].index("Rep") if "Rep" in meta["party3"] else 2

    n = len(psj)
    n_pop = psj["n_pop"].to_numpy(dtype=np.float32)
    probD = psj["prob_D"].to_numpy(dtype=np.float32)
    probI = psj["prob_I"].to_numpy(dtype=np.float32)
    probR = psj["prob_R"].to_numpy(dtype=np.float32)

    # outputs
    rows_bg, rows_tr, rows_ct = [], [], []
    # national socio-demo aggregator: (age,sex,race,edu,issue) -> [sum_wp, sum_w]
    cells_agg = defaultdict(lambda: [0.0, 0.0])

    print(f"Chunking {n:,} PS rows with CHUNK_ROWS={chunk} and DRAW_BATCH={draw_batch}…")
    for start in range(0, n, chunk):
        sl = slice(start, min(start + chunk, n))
        ia_, ix_, ir_, ie_ = ia[sl], ix[sl], ir[sl], ie[sl]
        is__, ic__ = is_[sl], ic[sl]
        nsl = n_pop[sl]
        pDsl, pIsl, pRsl = probD[sl], probI[sl], probR[sl]
        R = len(ia_)
        if R == 0:
            continue

        # running average of probabilities over draws: p_mean_acc / seen
        p_mean_acc = np.zeros((K, R), dtype=np.float64)
        seen = 0

        for s0 in range(0, S, draw_batch):
            s1 = min(s0 + draw_batch, S)
            sb = s1 - s0

            # slice draws
            a   = alpha[s0:s1, :, None]                 # [sb,K,1]
            bA  = b_age[s0:s1, :, ia_]                  # [sb,K,R]
            bSx = b_sex[s0:s1, :, ix_]                  # [sb,K,R]
            bR  = b_race[s0:s1, :, ir_]                 # [sb,K,R]
            bE  = b_edu[s0:s1, :, ie_]                  # [sb,K,R]
            aSt = a_state[s0:s1, :, is__]               # [sb,K,R]
            aCt = a_county[s0:s1, :, ic__]              # [sb,K,R]

            base = a + bA + bSx + bR + bE + aSt + aCt   # [sb,K,R]
            eta_D = base + b_party[s0:s1, :, [pD]]      # [sb,K,R]
            eta_I = base + b_party[s0:s1, :, [pI]]
            eta_R = base + b_party[s0:s1, :, [pR]]

            p_D = softmax32(eta_D, axis=1)              # [sb,K,R]
            p_I = softmax32(eta_I, axis=1)
            p_R = softmax32(eta_R, axis=1)

            # mix by party distrib
            p_cell = (pDsl[None, None, :] * p_D +
                      pIsl[None, None, :] * p_I +
                      pRsl[None, None, :] * p_R)        # [sb,K,R]

            p_mean_acc += p_cell.sum(axis=0, dtype=np.float64)   # sum over draws in batch
            seen += sb

            # free big intermediates promptly
            del a, bA, bSx, bR, bE, aSt, aCt, base, eta_D, eta_I, eta_R, p_D, p_I, p_R, p_cell

        p_mean = (p_mean_acc / max(seen, 1)).astype(np.float32)   # [K,R]

        # Block view for grouping
        block = psj.iloc[sl][["state","county","tract","block_group","age_band","sex","race_eth","edu"]].copy()
        block["idx"] = np.arange(R, dtype=np.int32)

        # --- BG aggregation ---
        grp = block.groupby(["state","county","tract","block_group"])["idx"].apply(lambda s: s.to_numpy())
        for (st,co,tr,bg), idxs in grp.items():
            w = nsl[idxs]
            if w.sum() <= 0:
                continue
            Pk = (p_mean[:, idxs] * w[None, :]).sum(axis=1) / (w.sum() + 1e-12)
            rows_bg.extend([ [st,co,tr,bg, issues[k], float(Pk[k])] for k in range(K) ])

        # --- TRACT aggregation ---
        grp = block.groupby(["state","county","tract"])["idx"].apply(lambda s: s.to_numpy())
        for (st,co,tr), idxs in grp.items():
            w = nsl[idxs]
            if w.sum() <= 0:
                continue
            Pk = (p_mean[:, idxs] * w[None, :]).sum(axis=1) / (w.sum() + 1e-12)
            rows_tr.extend([ [st,co,tr, issues[k], float(Pk[k])] for k in range(K) ])

        # --- COUNTY aggregation ---
        grp = block.groupby(["state","county"])["idx"].apply(lambda s: s.to_numpy())
        for (st,co), idxs in grp.items():
            w = nsl[idxs]
            if w.sum() <= 0:
                continue
            Pk = (p_mean[:, idxs] * w[None, :]).sum(axis=1) / (w.sum() + 1e-12)
            rows_ct.extend([ [st,co, issues[k], float(Pk[k])] for k in range(K) ])

        # --- National socio-demo cells (stream-aggregate) ---
        # For each issue k, add weighted probs by (age,sex,race,edu)
        dims_df = block[["age_band","sex","race_eth","edu"]].copy()
        dims_df["w"] = nsl
        for k, lab in enumerate(issues):
            dims_df["wp"] = p_mean[k, :].astype(np.float64) * dims_df["w"].values
            agg = (dims_df.groupby(["age_band","sex","race_eth","edu"], as_index=False)
                          .agg(wp=("wp","sum"), w=("w","sum")))
            for _, row in agg.iterrows():
                key = (row["age_band"], row["sex"], row["race_eth"], row["edu"], lab)
                acc_wp, acc_w = cells_agg[key]
                cells_agg[key] = [acc_wp + float(row["wp"]), acc_w + float(row["w"])]

        # free per-chunk objects
        del block, grp, p_mean, p_mean_acc, dims_df

        if (start // chunk) % 10 == 0:
            print(f" processed {sl.stop:,}/{n:,} rows…")

    # --- Write outputs ---
    bg = pd.DataFrame(rows_bg, columns=["state","county","tract","block_group","issue","p"])
    tr = pd.DataFrame(rows_tr, columns=["state","county","tract","issue","p"])
    ct = pd.DataFrame(rows_ct, columns=["state","county","issue","p"])
    bg.to_parquet(OUTP / f"{WAVE}_bg_issues.parquet", index=False)
    tr.to_parquet(OUTP / f"{WAVE}_tract_issues.parquet", index=False)
    ct.to_parquet(OUTP / f"{WAVE}_county_issues.parquet", index=False)
    print("Wrote:", OUTP / f"{WAVE}_bg_issues.parquet")
    print("Wrote:", OUTP / f"{WAVE}_tract_issues.parquet")
    print("Wrote:", OUTP / f"{WAVE}_county_issues.parquet")

    # cells from aggregator
    if cells_agg:
        rows = []
        for (age,sex,race,edu,lab), (wp, w) in cells_agg.items():
            if w <= 0: 
                continue
            rows.append([age,sex,race,edu,lab, float(wp/w), float(w)])
        cells = pd.DataFrame(rows, columns=["age_band","sex","race_eth","edu","issue","p","n_pop"])
        cells.to_parquet(OUTP / f"{WAVE}_issues_cells.parquet", index=False)
        print("Wrote:", OUTP / f"{WAVE}_issues_cells.parquet")
    else:
        print("No cell aggregates produced; skipped issues_cells output.")

if __name__ == "__main__":
    print("Starting issues post-strat…")
    try:
        poststrat_issues()
        print("Done.")
    except Exception as e:
        import traceback, sys
        print("ERROR in poststrat_issues:", e)
        traceback.print_exc()
        sys.exit(1)
