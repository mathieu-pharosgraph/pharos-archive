# -*- coding: utf-8 -*-
"""
10_build_priors_once.py
Builds simple priors from CCES-like microdata:
  - p(approve | party_3) using optional weights

Outputs:
  data/priors/priors_party.csv
  data/priors/priors_party.json

Usage:
  PYTHONPATH=. python src/Poll_mvp/src/10_build_priors_once.py \
    --in_csv "data/priors/CES24_Common.csv" \
    --outdir data/priors \
    --col-approval presjob \            # optional override if auto-detect fails
    --col-pid3 pid3 \                   # optional
    --col-weight commonweight_vv_post   # optional
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np
import pandas as pd

# Heuristics for column names (case-insensitive)
CANDIDATES = {
    "approval": [
        "approval", "approve", "presjob", "pres_approve", "pres_approval",
        "approve_president", "approve_pres", "approval_pres", "presapp",
        "biden_approve", "trump_approve"
    ],
    "pid3": ["pid3", "partyid3", "party3", "pid_3", "pp_party", "partisanship3"],
    "weight": ["commonweight_vv_post", "commonweight_post", "commonweight",
               "weight_vv_post", "weight_post", "weight", "wt"],
    "state": ["state", "inputstate", "state_abbr", "st", "state_postal"]
}

def _resolve_col(df: pd.DataFrame, name: str, override: str | None) -> str | None:
    if override:
        if override in df.columns:
            return override
        raise KeyError(f"--col-{name} '{override}' not found in CSV columns.")
    lower = {c.lower(): c for c in df.columns}
    for cand in CANDIDATES.get(name, []):
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None

def _to_binary_approval(x):
    """Map a variety of encodings to {1=approve, 0=disapprove, NA=unknown}.
       Handles CC24_433a (4-point: 1–2 approve, 3–4 disapprove) and 5-point items.
    """
    if pd.isna(x): 
        return pd.NA
    s = str(x).strip().lower()

    # explicit strings
    if "approve" in s and "dis" not in s:
        return 1
    if "disapprove" in s:
        return 0

    # 4-point scale (e.g., CC24_433a): 1–2 approve, 3–4 disapprove
    if re.fullmatch(r"[1-4]", s):
        v = int(s)
        return 1 if v <= 2 else 0

    # 5-point scale: 4–5 approve, 1–2 disapprove, 3 neutral
    if re.fullmatch(r"[1-5]", s):
        v = int(s)
        if v >= 4: return 1
        if v <= 2: return 0
        return pd.NA

    # numeric fallback: proportions or percents
    try:
        f = float(s)
        if 0 <= f <= 1:   return 1 if f >= 0.5 else 0
        if 0 <= f <= 100: return 1 if f >= 50  else 0
    except Exception:
        pass
    return pd.NA


def _norm_pid3(x):
    """Map to {'Democrats','Republicans','Independents'} or NA."""
    if pd.isna(x): return pd.NA
    s = str(x).strip().lower()
    # string variants
    if s.startswith("dem"): return "Democrats"
    if s.startswith("rep"): return "Republicans"
    if s.startswith("ind"): return "Independents"
    # numeric (common encodings: 1=Dem, 2=Rep, 3=Ind OR 1=Rep,2=Dem,3=Ind)
    if re.fullmatch(r"[1-3]", s):
        i = int(s)
        # Try common CCES: 1=Dem,2=Rep,3=Ind  (fallback below if distribution looks off)
        return {1:"Democrats", 2:"Republicans", 3:"Independents"}.get(i, pd.NA)
    return pd.NA

def _wmean(x, w):
    x = x.astype(float)
    w = w.astype(float)
    m = np.isfinite(x) & np.isfinite(w)
    if m.sum() == 0: return np.nan
    return (x[m] * w[m]).sum() / w[m].sum()

def build_priors(csv_path: Path, outdir: Path,
                 col_approval: str | None, col_pid3: str | None,
                 col_weight: str | None, col_state: str | None):

    df = pd.read_csv(csv_path)

    a_col = _resolve_col(df, "approval", col_approval)
    p_col = _resolve_col(df, "pid3", col_pid3)
    w_col = _resolve_col(df, "weight", col_weight)  # may be None
    s_col = _resolve_col(df, "state", col_state)    # optional

    if a_col is None or p_col is None:
        raise RuntimeError(
            f"Could not find required columns. "
            f"approval={a_col} pid3={p_col}. "
            f"Use --col-approval and --col-pid3 to specify names explicitly."
        )

    # Recode
    df["_approve_bin"] = df[a_col].map(_to_binary_approval)
    df["_party3"]      = df[p_col].map(_norm_pid3)
    df["_w"]           = df[w_col] if (w_col and w_col in df.columns) else 1.0

    # Drop rows missing either dimension
    df = df[df["_approve_bin"].notna() & df["_party3"].notna()].copy()
    if df.empty:
        raise RuntimeError("After recoding, no rows remain with valid approval & pid3.")

    # Priors: p(approve | party)
    priors = (
        df.groupby("_party3", as_index=False)
          .apply(lambda g: pd.Series({
              "n": float(g["_w"].sum()),
              "p_approve": float(_wmean((g["_approve_bin"]==1).astype(float), g["_w"]))
          }))
          .rename(columns={"_party3":"party"})
          .sort_values("party")
          .reset_index(drop=True)
    )

    outdir.mkdir(parents=True, exist_ok=True)
    csv_out  = outdir / "priors_party.csv"
    json_out = outdir / "priors_party.json"
    priors.to_csv(csv_out, index=False)
    json_out.write_text(priors.to_json(orient="records", indent=2))

    # Also print the resolved mapping so you can see what was used
    mapping = {
        "resolved_columns": {
            "approval": a_col,
            "pid3": p_col,
            "weight": w_col,
            "state": s_col
        },
        "rows_used": int(len(df))
    }
    (outdir / "priors_party.meta.json").write_text(json.dumps(mapping, indent=2))
    print("Wrote:", csv_out, "|", json_out)
    print("Column mapping:", json.dumps(mapping, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--outdir", default="data/priors")

    # Optional explicit overrides (case-sensitive, must match CSV)
    ap.add_argument("--col-approval")
    ap.add_argument("--col-pid3")
    ap.add_argument("--col-weight")
    ap.add_argument("--col-state")

    args = ap.parse_args()
    build_priors(
        csv_path=Path(args.in_csv),
        outdir=Path(args.outdir),
        col_approval=args.col_approval,
        col_pid3=args.col_pid3,
        col_weight=args.col_weight,
        col_state=args.col_state
    )
