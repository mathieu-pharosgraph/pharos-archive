#!/usr/bin/env python3
import pandas as pd, numpy as np
from pathlib import Path

# Inputs you already have/produce elsewhere
MICROCELLS = Path("outputs/mrp/microcells_lattice.parquet")
# columns expected: cbg_id, age_bin, sex, race_eth, edu_bin, income_bin, married, owner
# If your lattice is state-templated, create one copy per CBG (cartesian join) before raking.

CBG_MARG = Path("outputs/mrp/cbg_marginals.parquet")
# expected columns (margins per cbg_id): 
#   cbg_id
#   m_age_18_29, m_age_30_44, m_age_45_64, m_age_65p
#   m_sex_Female, m_sex_Male
#   m_race_Asian, m_race_Black, m_race_Latino, m_race_Other, m_race_White
#   m_edu_BAplus, m_edu_HS_or_less, m_edu_SomeCollege
#   m_inc_high, m_inc_low, m_inc_mid
#   m_mar_married, m_mar_other
#   m_own_owner, m_own_renter
# (fill with ACS 5yr counts; zero-safe to small eps, e.g. 1e-6)

OUT = Path("outputs/mrp/cbg_raked_cells.parquet")
OUT.parent.mkdir(parents=True, exist_ok=True)

def ipf(weights, dims, margins, maxit=80, tol=1e-6):
    """Simple IPF on a rectangular lattice represented as a DataFrame.
       weights: array of shape (N,)
       dims: list of arrays (each is the level index for that dim, len N)
       margins: list of target sums per level for matching dims
    """
    w = weights.copy()
    for _ in range(maxit):
        w_prev = w.copy()
        for dim_idx, (levels, target) in enumerate(zip(dims, margins)):
            # current sums per level
            cur = np.bincount(levels, weights=w, minlength=len(target))
            scale = np.divide(target, np.maximum(cur, 1e-12))
            w *= scale[levels]
        if np.max(np.abs(w - w_prev) / np.maximum(w_prev, 1e-12)) < tol:
            break
    return w

def main():
    mc = pd.read_parquet(MICROCELLS)
    mg = pd.read_parquet(CBG_MARG)

    # ensure categorical codes aligned
    L = {
      "age_bin":  ["18-29","30-44","45-64","65+"],
      "sex":      ["Female","Male"],
      "race_eth": ["Asian","Black","Latino","Other","White"],
      "edu_bin":  ["BAplus","HS_or_less","SomeCollege"],
      "income_bin":["high","low","mid"],
      "married":  ["married","other"],
      "owner":    ["owner","renter"]
    }
    for c, lv in L.items():
        mc[c] = pd.Categorical(mc[c].astype(str), categories=lv)

    out_chunks = []
    # process per CBG (vectorized enough for ~3–5M rows; otherwise do by state batches)
    for cbg, g in mc.groupby("cbg_id", sort=False):
        mrow = mg.loc[mg.cbg_id==cbg]
        if mrow.empty:
            continue
        # start from uniform (or your old state-raked weights as prior)
        w0 = np.ones(len(g), dtype=float)

        # map each factor to level index
        dims = [
          g["age_bin"].cat.codes.to_numpy(),
          g["sex"].cat.codes.to_numpy(),
          g["race_eth"].cat.codes.to_numpy(),
          g["edu_bin"].cat.codes.to_numpy(),
          g["income_bin"].cat.codes.to_numpy(),
          g["married"].cat.codes.to_numpy(),
          g["owner"].cat.codes.to_numpy()
        ]
        margins = [
          mrow[["m_age_18_29","m_age_30_44","m_age_45_64","m_age_65p"]].to_numpy().ravel(),
          mrow[["m_sex_Female","m_sex_Male"]].to_numpy().ravel(),
          mrow[["m_race_Asian","m_race_Black","m_race_Latino","m_race_Other","m_race_White"]].to_numpy().ravel(),
          mrow[["m_edu_BAplus","m_edu_HS_or_less","m_edu_SomeCollege"]].to_numpy().ravel(),
          mrow[["m_inc_high","m_inc_low","m_inc_mid"]].to_numpy().ravel(),
          mrow[["m_mar_married","m_mar_other"]].to_numpy().ravel(),
          mrow[["m_own_owner","m_own_renter"]].to_numpy().ravel()
        ].copy()

        # safety: replace 0 margins with tiny mass so the lattice stays connected
        for a in margins:
            a[:] = np.where(a<=0, 1e-6, a)

        w = ipf(w0, dims, margins)
        gg = g.copy()
        gg["w_raked"] = w
        out_chunks.append(gg)

    out = pd.concat(out_chunks, ignore_index=True)
    out.to_parquet(OUT, index=False)
    print("✓ wrote", OUT, "rows=", len(out))

if __name__ == "__main__":
    main()
