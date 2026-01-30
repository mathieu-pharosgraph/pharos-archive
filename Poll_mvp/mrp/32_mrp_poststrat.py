# -*- coding: utf-8 -*-
"""
32_mrp_poststrat.py
Post-stratify MRP posterior to BG/tract/county; write posterior mean & CIs.

Optimized for memory:
- Processes PS in small chunks
- Writes each chunk to disk, then concatenates
"""
from __future__ import annotations
import json, tempfile, os
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import arviz as az
import re

OUT = Path("outputs/mrp/posterior")
OUT.mkdir(parents=True, exist_ok=True)


def load_ps() -> pd.DataFrame:
    ps = pd.read_parquet("data/acs/ps_frame_bg.parquet")

    # geo: ensure strings and zero-padded geocodes
    ps["state"] = ps["state"].astype(str).str.zfill(2)
    ps["county"] = ps["county"].astype(str).str.zfill(3)
    ps["tract"] = ps["tract"].astype(str).str.zfill(6)
    ps["block_group"] = ps["block_group"].astype(str).str.zfill(1)

    # ---- Canonicalize sociodemo keys to match 31 meta ----
    # age_band: accept '18-29','30-44','45-64','65+' OR numeric 1/2/3/4
    ab = ps["age_band"].astype(str).str.strip()
    ab = ab.map({"1":"18-29","2":"30-44","3":"45-64","4":"65+",
                 "18-29":"18-29","30-44":"30-44","45-64":"45-64","65+":"65+"}).fillna(ab)
    ps["age_band"] = ab

    # sex: 'M'/'F' or numeric 1/2
    sx = ps["sex"].astype(str).str.strip().str.upper()
    sx = sx.map({"1":"M","2":"F","M":"M","F":"F"}).fillna(sx)
    ps["sex"] = sx

    # race_eth: expect 'NH_White','NH_Black','NH_Asian','Hispanic'
    re_ = ps["race_eth"].astype(str).str.strip().str.lower()
    re_ = (re_.replace({"^white$":"NH_White","^black$":"NH_Black","^asian$":"NH_Asian",
                        "^hispanic$":"Hispanic","^latino$":"Hispanic"}, regex=True)
               .replace({"^1$":"NH_White","^2$":"NH_Black","^4$":"NH_Asian"}, regex=True))
    # if nothing matched, keep original (but capitalized if already correct)
    re_ = re_.replace({"nh_white":"NH_White","nh_black":"NH_Black","nh_asian":"NH_Asian"}, regex=True)
    ps["race_eth"] = re_

    # edu: 'HS_or_less','SomeCollege','BAplus' or numeric 1/2/3
    ed = ps["edu"].astype(str).str.strip()
    ed = ed.map({"1":"HS_or_less","2":"SomeCollege","3":"BAplus",
                 "HS_or_less":"HS_or_less","SomeCollege":"SomeCollege","BAplus":"BAplus"}).fillna(ed)
    ps["edu"] = ed

    # cast to str (stable merges)
    for c in ["age_band","sex","race_eth","edu"]:
        ps[c] = ps[c].astype(str)

    # population column (error if missing)
    if "n_pop" not in ps.columns:
        for alt in ["pop", "N", "population", "weight"]:
            if alt in ps.columns:
                ps = ps.rename(columns={alt: "n_pop"})
                break
    if "n_pop" not in ps.columns:
        raise KeyError("ps_frame_bg.parquet must contain n_pop (or an alias like pop/N/weight).")
    ps["n_pop"] = pd.to_numeric(ps["n_pop"], errors="coerce").fillna(0.0)
    return ps



def idx_from_levels(series, levels):
    s = pd.Series(series).astype(str)
    cats = [str(x) for x in levels]
    c = pd.Categorical(s, categories=cats)
    bad = s[c.isna()].dropna().unique()
    if len(bad) > 0:
        # show a few offending values so you can extend the canonicalizers above
        raise ValueError(f"Unmatched categories in '{series.name}': {bad[:10]}. "
                         f"Expected one of: {cats}")
    return c.codes



def pick_wave_tag() -> str:
    waves = sorted(Path("outputs/waves").glob("*"))
    if waves:
        return waves[0].name
    return datetime.utcnow().strftime("wave-%Y%m%d")


def get_sample_first(ppc, name: str):
    """Ensure posterior var is [sample, ...]."""
    x = ppc[name]
    if "sample" not in x.dims:
        x = x.stack(sample=("chain", "draw"))
    dims = list(x.dims)
    dims.remove("sample")
    x = x.transpose("sample", *dims)
    return x.values


def poststrat_approval(draw_sel=200, chunk=20000, wave=None):
    # --- load posterior ---
    idata = az.from_netcdf("outputs/mrp/approval_idata.nc")
    meta = json.loads(Path("outputs/mrp/approval_meta.json").read_text())

    ppc = idata.posterior.stack(sample=("chain", "draw"))
    if ppc.sizes["sample"] > draw_sel:
        keep = np.linspace(0, ppc.sizes["sample"] - 1, draw_sel, dtype=int)
        ppc = ppc.isel(sample=keep)

    # sample-first arrays
    alpha        = get_sample_first(ppc, "alpha").squeeze()  # [S]
    b_party      = get_sample_first(ppc, "b_party")          # [S,P]
    b_age        = get_sample_first(ppc, "b_age")            # [S,A]
    b_sex        = get_sample_first(ppc, "b_sex")            # [S,X]
    b_race       = get_sample_first(ppc, "b_race")           # [S,R]
    b_edu        = get_sample_first(ppc, "b_edu")            # [S,E]
    b_party_age  = get_sample_first(ppc, "b_party_age")      # [S,P,A]
    b_party_edu  = get_sample_first(ppc, "b_party_edu")      # [S,P,E]
    b_party_race = get_sample_first(ppc, "b_party_race")     # [S,P,R]
    a_state      = get_sample_first(ppc, "a_state")          # [S,S]
    a_county     = get_sample_first(ppc, "a_county")         # [S,C]

    # --- PS + party mix ---
    ps = load_ps()
    keys = ["state","county","tract","block_group","age_band","sex","race_eth","edu"]

    # --- Prefer cell party mix with state, else national-by-cell ---
    pp_party_state = Path("outputs/ps/ps_party_probs_cells_state.parquet")
    pp_party       = Path("outputs/ps/ps_party_probs_cells.parquet")

    if pp_party_state.exists():
        pp   = pd.read_parquet(pp_party_state)
        keys = ["state","age_band","sex","race_eth","edu"]
    else:
        pp   = pd.read_parquet(pp_party)
        keys = ["age_band","sex","race_eth","edu"]

    # If what we loaded is LONG form (has 'party' but no prob_*), pivot to wide
    if "party" in pp.columns and not {"prob_D","prob_I","prob_R"}.issubset(pp.columns):
        # normalize join keys (present ones) for a correct groupby/pivot
        for k in keys:
            if k in pp.columns:
                pp[k] = pp[k].astype(str)

        n_party = (pp.groupby(keys, as_index=False)["party"]
                    .nunique()
                    .rename(columns={"party":"n_party"}))
        frac_ge2 = float((n_party["n_party"] >= 2).mean())
        print(f"Cells with ≥2 party rows: {frac_ge2:.3%}")

        if frac_ge2 < 0.80:
            # sparse → fall back to national-by-cell and reset keys accordingly
            print("Party cells file looks sparse; falling back to ps_party_probs_cells.parquet")
            pp   = pd.read_parquet("outputs/ps/ps_party_probs_cells.parquet")
            keys = ["age_band","sex","race_eth","edu"]
        else:
            # bucket party → prob_D/I/R
            par    = pp["party"].astype(str).str.strip().str.lower()
            bucket = np.where(par.str.startswith("dem"), "prob_D",
                    np.where(par.str.startswith("rep") | par.str.contains("gop"), "prob_R", "prob_I"))

            work = pp[keys].copy()
            work["_party"] = bucket
            if "n_pop" not in pp.columns:
                raise KeyError("Long-form party mix must include 'n_pop' per (state×cell×party) row.")
            work["val"] = pd.to_numeric(pp["n_pop"], errors="coerce").fillna(0.0)

            grp  = work.groupby(keys + ["_party"], as_index=False).agg(val=("val","sum"))
            wide = grp.pivot_table(index=keys, columns="_party", values="val", fill_value=0.0).reset_index()
            for c in ["prob_D","prob_I","prob_R"]:
                if c not in wide.columns: wide[c] = 0.0
            S = wide[["prob_D","prob_I","prob_R"]].sum(axis=1)
            m = S > 0
            wide.loc[m, ["prob_D","prob_I","prob_R"]] = wide.loc[m, ["prob_D","prob_I","prob_R"]].div(S[m], axis=0)
            wide.loc[~m, ["prob_D","prob_I","prob_R"]] = (1/3, 1/3, 1/3)
            pp = wide

            if not {"prob_D","prob_I","prob_R"}.issubset(pp.columns):
                raise KeyError("After pivot: prob_D/I/R still missing.")

    # Final dtype normalization for a reliable merge
    for k in keys:
        if k in pp.columns:
            pp[k] = pp[k].astype(str)

    # If we’re in state-aware mode, ensure state is 2-digit FIPS
    if "state" in keys and "state" in pp.columns:
        # allow digits, USPS, or names → convert to 2-digit FIPS
        usps2fips = {
            'AL':'01','AK':'02','AZ':'04','AR':'05','CA':'06','CO':'08','CT':'09','DE':'10','DC':'11','FL':'12','GA':'13',
            'HI':'15','ID':'16','IL':'17','IN':'18','IA':'19','KS':'20','KY':'21','LA':'22','ME':'23','MD':'24','MA':'25',
            'MI':'26','MN':'27','MS':'28','MO':'29','MT':'30','NE':'31','NV':'32','NH':'33','NJ':'34','NM':'35','NY':'36',
            'NC':'37','ND':'38','OH':'39','OK':'40','OR':'41','PA':'42','RI':'44','SC':'45','SD':'46','TN':'47','TX':'48',
            'UT':'49','VT':'50','VA':'51','WA':'53','WV':'54','WI':'55','WY':'56'
        }
        # try USPS, else extract digits, then zfill
        pp["state"] = (pp["state"].str.upper().map(usps2fips)
                    .fillna(pp["state"].str.extract(r"(\d{1,2})")[0])
                    .fillna(pp["state"]))
        pp["state"] = pp["state"].astype(str).str.zfill(2)

    # (Re)build 'lower' for the name-based renamer used below
    lower = {c.lower(): c for c in pp.columns}
    def pick(regex):
        for lc, orig in lower.items():
            if re.search(regex, lc):
                return orig
        return None

    # optional name-based renaming (harmless if already correct)
    cand_D = (pick(r"(prob|p)?_?dem\b") or lower.get("p_d") or lower.get("prob_d") or lower.get("dem"))
    cand_I = (pick(r"(prob|p)?_?ind\b") or lower.get("p_i") or lower.get("prob_i") or lower.get("ind"))
    cand_R = (pick(r"(prob|p)?_?(rep|gop)\b") or lower.get("p_r") or lower.get("prob_r") or lower.get("rep") or lower.get("gop"))
    ren_party = {}
    if cand_D: ren_party[cand_D] = "prob_D"
    if cand_I: ren_party[cand_I] = "prob_I"
    if cand_R: ren_party[cand_R] = "prob_R"
    if ren_party:
        pp = pp.rename(columns=ren_party)

    # Merge party mix into PS
    psj = ps.merge(pp[keys + ["prob_D","prob_I","prob_R"]], on=keys, how="left")


    # --- Join coverage diagnostics ---
    matched = psj[["prob_D","prob_I","prob_R"]].notna().all(axis=1).mean()
    print(f"Party mix join coverage: {matched:.3%} of BG cells")
    if matched < 0.95:
        # if many BG cells missed, something's wrong with keys; print a quick sample
        missing_rows = (~psj[["prob_D","prob_I","prob_R"]].notna().all(axis=1)).sum()
        print(f"WARNING: {missing_rows} BG cells missing party mix; check key harmonization.")
    # fill any residual gaps conservatively with equal thirds (rare)
    psj[["prob_D","prob_I","prob_R"]] = psj[["prob_D","prob_I","prob_R"]].fillna(1/3)

    # normalize to sum to 1 row-wise (safety)
    s = psj["prob_D"] + psj["prob_I"] + psj["prob_R"]
    psj.loc[s>1e-9, ["prob_D","prob_I","prob_R"]] = psj.loc[s>1e-9, ["prob_D","prob_I","prob_R"]].div(s[s>1e-9], axis=0)
    psj.loc[s<=1e-9, ["prob_D","prob_I","prob_R"]] = (1/3, 1/3, 1/3)

    # --- Harmonize race_eth to the model meta categories ---
    valid_races = [str(x) for x in meta["race_eth"]]  # e.g. ['NH_Asian','NH_Black','NH_Other','NH_White']

    # normalize case/variants first
    psj["race_eth"] = psj["race_eth"].astype(str).str.strip()
    psj["race_eth"] = psj["race_eth"].replace({
        "nh_white": "NH_White",
        "nh_black": "NH_Black",
        "nh_asian": "NH_Asian",
        "nh_other": "NH_Other",
        "NH-other": "NH_Other",
    }, regex=True)

    # If the fitted model does NOT have 'Hispanic' in meta, fold any Hispanics into NH_Other
    if "Hispanic" not in valid_races:
        psj.loc[psj["race_eth"].str.lower() == "hispanic", "race_eth"] = "NH_Other"

    # Anything still not in the model’s race set → NH_Other as a safe sink
    psj.loc[~psj["race_eth"].isin(valid_races), "race_eth"] = "NH_Other"

    # --- category match diagnostics (should be ~100% for each) ---
    def _match_rate(col, cats):
        v = psj[col].astype(str)
        r = float(v.isin([str(x) for x in cats]).mean())
        print(f"Match {col}: {r:.3%}")
    _match_rate("age_band", meta["age_band"])
    _match_rate("sex",      meta["sex"])
    _match_rate("race_eth", meta["race_eth"])
    _match_rate("edu",      meta["edu"])

    # --- indices for all factors (compute BEFORE the chunk loop) ---
    idx_age   = idx_from_levels(psj["age_band"], meta["age_band"])
    idx_sex   = idx_from_levels(psj["sex"],      meta["sex"])
    idx_race  = idx_from_levels(psj["race_eth"], meta["race_eth"])
    idx_edu   = idx_from_levels(psj["edu"],      meta["edu"])

    # state index
    idx_state = idx_from_levels(psj["state"], meta["state_fips"])

    # county index (SSCCC, now that 31 writes SSCCC in meta)
    ps_county_key = (
        psj["state"].astype(str).str.zfill(2) +
        psj["county"].astype(str).str.zfill(3)
    )
    idx_county = idx_from_levels(ps_county_key, meta["county_fips"])


    party_lvls = meta["party3"]
    pD_idx = party_lvls.index("Dem") if "Dem" in party_lvls else 0
    pI_idx = party_lvls.index("Ind") if "Ind" in party_lvls else 1
    pR_idx = party_lvls.index("Rep") if "Rep" in party_lvls else 2

    n = len(psj)
    n_pop = psj["n_pop"].to_numpy()
    probD = psj["prob_D"].to_numpy()
    probI = psj["prob_I"].to_numpy()
    probR = psj["prob_R"].to_numpy()

    wave_tag = wave or pick_wave_tag()
    tmpdir = tempfile.mkdtemp(prefix="mrp_chunks_")
    tmp_files: list[Path] = []

    # --- chunk through PS to control memory ---
    for start in range(0, n, chunk):
        sl = slice(start, min(start + chunk, n))
        ia, ix, ir, ie = idx_age[sl], idx_sex[sl], idx_race[sl], idx_edu[sl]
        is_, ic = idx_state[sl], idx_county[sl]
        nsl = n_pop[sl]
        pDsl, pIsl, pRsl = probD[sl], probI[sl], probR[sl]
        rows = ia.shape[0]
        if rows == 0:
            continue

        # base component per draw, per row  -> [S, rows]
        alpha_exp = np.add.outer(alpha, np.zeros(rows))
        base = (alpha_exp
                + b_age[:, ia] + b_sex[:, ix] + b_race[:, ir] + b_edu[:, ie]
                + a_state[:, is_] + a_county[:, ic])

        # per-party logits and probabilities
        eta_D = (base + b_party[:, [pD_idx]]
                 + b_party_age[:, pD_idx, ia] + b_party_edu[:, pD_idx, ie] + b_party_race[:, pD_idx, ir])
        eta_I = (base + b_party[:, [pI_idx]]
                 + b_party_age[:, pI_idx, ia] + b_party_edu[:, pI_idx, ie] + b_party_race[:, pI_idx, ir])
        eta_R = (base + b_party[:, [pR_idx]]
                 + b_party_age[:, pR_idx, ia] + b_party_edu[:, pR_idx, ie] + b_party_race[:, pR_idx, ir])

        p_D = 1.0 / (1.0 + np.exp(-eta_D))
        p_I = 1.0 / (1.0 + np.exp(-eta_I))
        p_R = 1.0 / (1.0 + np.exp(-eta_R))

        # --- Optional by-party calibration (national only) ---
        cons = {}
        try:
            cons = json.loads(Path(f"outputs/waves/{wave or pick_wave_tag()}/constraints.json").read_text())
        except Exception:
            cons = {}

        by_party = (cons.get("by_party") or {})
        targets = {}
        for label, blob in by_party.items():
            if isinstance(blob, dict) and "approve_pct" in blob:
                v = float(blob["approve_pct"])
                targets[label.strip().lower()] = v/100.0 if v > 1 else v

        # Map incoming labels to our 3 groups
        t_D = targets.get("democrats", None)
        t_R = targets.get("republicans", None)
        t_I = targets.get("independents", None)

        if any(v is not None for v in [t_D,t_R,t_I]):
            def wmean(mat):
                # mat: [S, rows], nsl: row weights
                return float((mat.mean(axis=0) * nsl).sum() / (nsl.sum() + 1e-12))

            def solve_delta(p_mat, target):
                # solve delta in logit space so mean(p') = target
                p = np.clip(p_mat, 1e-6, 1-1e-6)
                def invlogit(x): return 1/(1+np.exp(-x))
                z = np.log(p/(1-p))
                a,b = -6,6
                for _ in range(40):
                    m = 0.5*(a+b)
                    q = invlogit(z + m)
                    mu = wmean(q)
                    if mu < target: a = m
                    else:           b = m
                return 0.5*(a+b)

            if t_D is not None:
                dD = solve_delta(p_D, t_D)
                p_D = 1/(1+np.exp(-(np.log(np.clip(p_D,1e-6,1-1e-6)/(1-np.clip(p_D,1e-6,1-1e-6))) + dD)))
            if t_I is not None:
                dI = solve_delta(p_I, t_I)
                p_I = 1/(1+np.exp(-(np.log(np.clip(p_I,1e-6,1-1e-6)/(1-np.clip(p_I,1e-6,1-1e-6))) + dI)))
            if t_R is not None:
                dR = solve_delta(p_R, t_R)
                p_R = 1/(1+np.exp(-(np.log(np.clip(p_R,1e-6,1-1e-6)/(1-np.clip(p_R,1e-6,1-1e-6))) + dR)))

        # party-mixed approval per draw and row
        p_cell = pDsl[None, :] * p_D + pIsl[None, :] * p_I + pRsl[None, :] * p_R  # [S, rows]
        contrib = p_cell * nsl[None, :]  # approval "counts" per draw

        # aggregate to BG (state, county, tract, block_group)
        block = psj.iloc[sl][["state", "county", "tract", "block_group"]].copy()
        block["idx"] = np.arange(block.shape[0])
        grp = block.groupby(["state", "county", "tract", "block_group"])["idx"].apply(lambda s: s.values).to_dict()

        out_rows = []
        for geok, idxs in grp.items():
            wsum = nsl[idxs].sum()
            if wsum <= 0:
                continue
            appr_draw = contrib[:, idxs].sum(axis=1) / (wsum + 1e-12)  # [S]
            out_rows.append([*geok, wsum,
                             float(appr_draw.mean()),
                             float(np.quantile(appr_draw, 0.10)),
                             float(np.quantile(appr_draw, 0.90))])

        if out_rows:
            df_chunk = pd.DataFrame(out_rows,
                                    columns=["state", "county", "tract", "block_group",
                                             "n_pop", "mean", "lo", "hi"])
            tmpf = Path(tmpdir) / f"chunk_{start}.parquet"
            df_chunk.to_parquet(tmpf, index=False)
            tmp_files.append(tmpf)
            print(f"Wrote {tmpf} ({len(df_chunk)} rows)")

    # --- concatenate all chunks ---
    if not tmp_files:
        raise RuntimeError("No chunks produced; check inputs and chunk size.")
    dfs = [pd.read_parquet(f) for f in tmp_files]
    final = pd.concat(dfs, ignore_index=True)

    # --- Auto-flip orientation if closer to (1 - target) than to target ---
    cons_path = Path(f"outputs/waves/{wave_tag}/constraints.json")
    if cons_path.exists():
        cons = json.loads(cons_path.read_text())
        t = cons.get("national", {}).get("approve_pct")
        if t is not None and "mean" in final.columns and "n_pop" in final.columns:
            target = float(t) / 100.0 if float(t) > 1 else float(t)
            cur = float((final["mean"] * final["n_pop"]).sum() / (final["n_pop"].sum() + 1e-12))
            if abs(cur - (1.0 - target)) + 1e-9 < abs(cur - target):
                print(f"Orientation flip: national {cur:.3f} closer to 1 - target ({1 - target:.3f}). "
                      f"Flipping approve ← 1 - approve.")
                lo_old = final["lo"].to_numpy()
                hi_old = final["hi"].to_numpy()
                final["mean"] = 1.0 - final["mean"]
                final["lo"] = 1.0 - hi_old
                final["hi"] = 1.0 - lo_old
                cur2 = float((final["mean"] * final["n_pop"]).sum() / (final["n_pop"].sum() + 1e-12))
                print("National after flip:", f"{cur2:.3f}")

    # --- Re-center to Ipsos target (logit shift) ---
    cons_path = Path(f"outputs/waves/{wave_tag}/constraints.json")
    if cons_path.exists():
        cons = json.loads(cons_path.read_text())
        t = cons.get("national", {}).get("approve_pct")
        if t is not None and "mean" in final.columns and "n_pop" in final.columns:
            target = float(t)/100.0 if float(t) > 1 else float(t)
            p = np.clip(final["mean"].to_numpy(), 1e-6, 1-1e-6)
            w = final["n_pop"].to_numpy().astype(float)
            def logit(x): x = np.clip(x, 1e-6, 1-1e-6); return np.log(x/(1-x))
            def inv(z):   return 1/(1+np.exp(-z))
            def f(d): q = inv(logit(p)+d); return float((q*w).sum()/(w.sum()+1e-12))
            a,b = -8,8
            for _ in range(40):
                m = 0.5*(a+b); (a,b) = (m,b) if f(m) < target else (a,m)
            d = 0.5*(a+b)
            final["mean"] = inv(logit(p)+d)
            nat = float((final["mean"]*final["n_pop"]).sum()/(final["n_pop"].sum()+1e-12))
            print("Calibrated national to", round(nat,4))

    # diagnostics
    nat = float((final["mean"] * final["n_pop"]).sum() / (final["n_pop"].sum() + 1e-12))
    area_share = float((final["mean"] < 0.42).mean())
    pop_share = float(final.loc[final["mean"] < 0.42, "n_pop"].sum() / (final["n_pop"].sum() + 1e-12))
    print("BG pop-weighted national:", f"{nat:.3f}",
          "| area share < 0.42:", f"{area_share:.3%}",
          "| pop share < 0.42:", f"{pop_share:.3%}")

    # write final
    out_path = OUT / f"{wave_tag}_bg_approval.parquet"
    final.to_parquet(out_path, index=False)
    print("Final written to", out_path)

    # cleanup
    for f in tmp_files:
        try:
            os.remove(f)
        except Exception:
            pass
    try:
        os.rmdir(tmpdir)
    except Exception:
        pass


if __name__ == "__main__":
    poststrat_approval()
