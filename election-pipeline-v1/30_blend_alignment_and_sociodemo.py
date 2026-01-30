#!/usr/bin/env python3
"""
Step 30: Blend all candidate-level precinct scores into a final composite.

Inputs (per race_id + stamp):
  - precinct_candidate_scores_from_alignment_softmax.csv
      (softmax scores from alignment scoring step)
  - precinct_candidate_scores_sociodemo.csv
      (scaled socio-demo alignment scores from Step 27)
  - google_visibility_scores.csv
  - poll_priors.json
  - candidate_moral_salience_by_group.csv (optional, Step 16)
  - data/markets/polymarket_daily_prices.parquet (global)
  - data/markets/kalshi_daily_prices.parquet (global)

Outputs:
  - precinct_candidate_scores_composite.csv

This step works for ANY race: national, state, CD, or city.
"""

import argparse
import json
from pathlib import Path
from datetime import timedelta

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# ======================================================================
# Default weights
# ======================================================================
WEIGHTS = {
    "softmax_score": 0.45,
    "sociodemo_score": 0.35,
    "poll_prior": 0.05,          # now a blended market + poll prior
    "visibility_score": 0.05,
    "moral_salience": 0.10,
}


# ======================================================================
# Utility helpers
# ======================================================================

def zscore(df, col):
    """Return z-scored version of df[col] as a new column col+'_z'."""
    arr = df[[col]].fillna(0.0).to_numpy()
    scaler = StandardScaler()
    df[col + "_z"] = scaler.fit_transform(arr)
    return df


def last_3day_mean(group: pd.DataFrame) -> float:
    """
    Given a candidate-level history dataframe with a 'date' and 'implied_prob'
    column, compute the mean implied_prob over the last up-to-3 distinct dates.
    """
    g = group.sort_values("date")
    last_dates = g["date"].dropna().unique()
    if len(last_dates) == 0:
        return np.nan
    last_3 = last_dates[-3:]
    g3 = g[g["date"].isin(last_3)]
    return float(g3["implied_prob"].mean())


# ======================================================================
# Main
# ======================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="src/new_race_pipes/configs/races")
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    args = ap.parse_args()

    run_dir = Path(args.out_root) / args.race_id / args.stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Load required inputs
    # ------------------------------------------------------------------
    align_path = run_dir / "precinct_candidate_scores_from_alignment_softmax.csv"
    socio_path = run_dir / "precinct_candidate_scores_sociodemo.csv"
    visibility_path = run_dir / "google_visibility_scores.csv"
    poll_path = run_dir / "poll_priors.json"
    moral_csv_path = run_dir / "candidate_moral_salience_by_group.csv"   # from Step 16

    if not align_path.exists():
        raise FileNotFoundError(f"Missing alignment softmax scores at {align_path}")
    if not socio_path.exists():
        raise FileNotFoundError(f"Missing socio-demo scores at {socio_path}")
    if not visibility_path.exists():
        raise FileNotFoundError(f"Missing google_visibility_scores.csv at {visibility_path}")

    df_align = pd.read_csv(align_path)
    df_socio = pd.read_csv(socio_path)
    df_vis = pd.read_csv(visibility_path)

    # Poll priors: optional
    if poll_path.exists():
        poll_priors = json.loads(Path(poll_path).read_text())
    else:
        print(f"⚠️ No poll_priors.json found at {poll_path}; defaulting poll_prior=0 for all candidates.")
        poll_priors = {}

    # ------------------------------------------------------------------
    # Load Polymarket & Kalshi 3-day mean probabilities for this race
    # ------------------------------------------------------------------
    poly_prior = {}
    kalshi_prior = {}

    poly_path = Path("data/markets/polymarket_daily_prices.parquet")
    kalshi_path = Path("data/markets/kalshi_daily_prices.parquet")

    # --- Polymarket 3-day mean per candidate ---
    market_race_ids = [
        args.race_id,
        f"{args.race_id}_dem_primary",
        f"{args.race_id}_gop_primary",
    ]
    if poly_path.exists():
        df_poly = pd.read_parquet(poly_path)
        df_poly = df_poly[df_poly["race_id"].isin(market_race_ids)].copy()
        if not df_poly.empty:
            df_poly["candidate"] = (
                df_poly["candidate"].astype(str).str.strip().str.lower()
            )
            poly_means = (
                df_poly.groupby("candidate")
                       .apply(last_3day_mean)
                       .reset_index(name="implied_prob_3d")
            )
            poly_prior = dict(
                zip(poly_means["candidate"], poly_means["implied_prob_3d"])
            )
        else:
            print(f"ℹ️ No Polymarket rows for race_id={args.race_id}")
    else:
        print(f"ℹ️ Polymarket parquet not found at {poly_path}")

    # --- Kalshi 3-day mean per candidate ---
    if kalshi_path.exists():
        df_kal = pd.read_parquet(kalshi_path)
        df_kal = df_kal[df_kal["race_id"].isin(market_race_ids)].copy()
        if not df_kal.empty:
            df_kal["candidate"] = (
                df_kal["candidate"].astype(str).str.strip().str.lower()
            )
            kal_means = (
                df_kal.groupby("candidate")
                      .apply(last_3day_mean)
                      .reset_index(name="implied_prob_3d")
            )
            kalshi_prior = dict(
                zip(kal_means["candidate"], kal_means["implied_prob_3d"])
            )
        else:
            print(f"ℹ️ No Kalshi rows for race_id={args.race_id}")
    else:
        print(f"ℹ️ Kalshi parquet not found at {kalshi_path}")

    # Normalize poll_priors keys to lower-case for consistent matching
    poll_priors = {
        str(k).strip().lower(): v for k, v in poll_priors.items()
    }

    # Moral salience: candidate-level aggregate from group-level CSV
    if moral_csv_path.exists():
        moral_df = pd.read_csv(moral_csv_path)
        # Expect columns: race_id, candidate, group, moral_salience, norm_salience
        moral_df["candidate"] = (
            moral_df["candidate"].astype(str).str.strip().str.lower()
        )
        cand_moral = (
            moral_df.groupby("candidate")["norm_salience"]
            .mean()
            .reset_index()
            .rename(columns={"norm_salience": "moral_salience"})
        )
    else:
        print(
            f"⚠️ No candidate_moral_salience_by_group.csv found at {moral_csv_path}; "
            "defaulting moral_salience=0."
        )
        cand_moral = pd.DataFrame(columns=["candidate", "moral_salience"])

    # ------------------------------------------------------------------
    # Normalize candidate names + precinct IDs
    # ------------------------------------------------------------------
    for df in (df_align, df_socio, df_vis):
        df["candidate"] = df["candidate"].astype(str).str.strip().str.lower()

    df_align["precinct"] = df_align["precinct"].astype(str)
    df_socio["precinct"] = df_socio["precinct"].astype(str)

    # ------------------------------------------------------------------
    # Merge: alignment + socio-demo
    # ------------------------------------------------------------------
    # From alignment: keep explicit softmax_score
    # From socio-demo: keep score (we'll rename to sociodemo_score) + confidence
    merged = df_align[["precinct", "candidate", "softmax_score"]].merge(
        df_socio[["precinct", "candidate", "score", "confidence"]],
        on=["precinct", "candidate"],
        how="inner",
    )

    merged = merged.rename(columns={"score": "sociodemo_score"})

    # ------------------------------------------------------------------
    # Add blended prior: markets (Polymarket/Kalshi) + polls
    # ------------------------------------------------------------------

    def compute_prior_for_candidate(cand: str) -> float:
        # cand is already normalized to lowercase above
        p_poll = poll_priors.get(cand)
        p_poly = poly_prior.get(cand)
        p_kal = kalshi_prior.get(cand)

        # Combine market sources first (simple mean of available ones)
        market_vals = [v for v in (p_poly, p_kal) if v is not None]
        market_prior = None
        if market_vals:
            market_prior = float(np.mean(market_vals))

        # Blend market + polls
        # You can tune these weights; this is a reasonable starting point.
        w_market, w_poll = 0.7, 0.3

        if (market_prior is not None) and (p_poll is not None):
            return w_market * market_prior + w_poll * p_poll
        elif market_prior is not None:
            return market_prior
        elif p_poll is not None:
            return p_poll
        else:
            return 0.0

    merged["poll_prior"] = merged["candidate"].apply(compute_prior_for_candidate)

    # ------------------------------------------------------------------
    # Add visibility scores
    # ------------------------------------------------------------------
    merged = merged.merge(df_vis, on="candidate", how="left")
    merged["visibility_score"] = merged["visibility_score"].fillna(0.0)

    # ------------------------------------------------------------------
    # Add moral salience
    # ------------------------------------------------------------------
    if not cand_moral.empty:
        merged = merged.merge(cand_moral, on="candidate", how="left")
        merged["moral_salience"] = merged["moral_salience"].fillna(0.0)
    else:
        merged["moral_salience"] = 0.0

    # ------------------------------------------------------------------
    # Standardize components (z-scores)
    # ------------------------------------------------------------------
    for col in [
        "softmax_score",
        "sociodemo_score",
        "poll_prior",
        "visibility_score",
        "moral_salience",
    ]:
        merged = zscore(merged, col)

    # ------------------------------------------------------------------
    # Compute composite score
    # ------------------------------------------------------------------
    merged["composite_score"] = (
        WEIGHTS["softmax_score"] * merged["softmax_score_z"]
        + WEIGHTS["sociodemo_score"] * merged["sociodemo_score_z"]
        + WEIGHTS["poll_prior"] * merged["poll_prior_z"]
        + WEIGHTS["visibility_score"] * merged["visibility_score_z"]
        + WEIGHTS["moral_salience"] * merged["moral_salience_z"]
    )

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    out_path = run_dir / "precinct_candidate_scores_composite.csv"
    merged.to_csv(out_path, index=False)

    print(f"✅ Saved composite precinct candidate scores → {out_path}")
    print(f"Rows: {len(merged)}")


if __name__ == "__main__":
    main()
