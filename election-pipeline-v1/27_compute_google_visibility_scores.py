#!/usr/bin/env python3
"""
Step 27: Compute news-based visibility scores for each candidate.

This step now uses NewsAPI (https://newsapi.org) instead of Google Trends by default.

It does:

  1) Build a daily time series for each candidate:
       date, candidateA, candidateB, ...

     where values are the daily number of news articles mentioning that candidate
     (NewsAPI totalResults for that day, language='en').

  2) Apply the same smoothing/scoring logic as the original Google Trends step:
       - 7-day rolling mean per candidate
       - Sustained visibility  (mean over entire window)
       - Peak visibility       (max over window)
       - log1p transform
       - Min–max normalization
       - Final visibility score = 0.8*sustained + 0.2*peak

  3) Write google_visibility_scores.csv in the race run directory

By default, we:

  - Use NewsAPI if NEWSAPI_KEY is set and we *don't* have a usable CSV.
  - If cbg_data.google_trends_csv is defined in the race config AND that file exists,
    we load it as a precomputed "visibility CSV" instead (for backwards compatibility).

Environment:

  - Requires NEWSAPI_KEY in the environment to use NewsAPI.
"""

import argparse
import json
import os
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

ROLLING_WINDOW = 7
VISIBILITY_DAYS = 180  # how many days back to query NewsAPI
NEWSAPI_BASE_URL = "https://newsapi.org/v2/everything"


def find_header_line(path: Path):
    """
    Google Trends CSV files often contain metadata rows before the header.
    We look for the first line that starts with "day" or "date".
    """
    with path.open("r", encoding="utf-8") as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        if line.lower().strip().startswith("day") or line.lower().strip().startswith("date"):
            return i
    raise ValueError(f"Could not find header line in {path}")


def load_trends_csv(path: Path):
    """
    Load an existing trends/visibility CSV that looks like:

        date, candidateA, candidateB, ...

    This is kept for backwards compatibility: if a CSV exists, we can still use it.
    """
    header_index = find_header_line(path)
    df = pd.read_csv(path, skiprows=header_index)

    # Clean column names
    df.columns = [col.split(":")[0].strip() for col in df.columns]

    # Normalize date column
    if "day" in df.columns:
        df = df.rename(columns={"day": "date"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Clean numeric columns
    for col in df.columns:
        if col == "date":
            continue
        df[col] = (
            df[col]
            .astype(str)
            .str.replace("<1", "1", regex=False)
            .replace("None", "0")
        )
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(float)

    return df


def fetch_news_visibility(candidates, days_back: int, state: str | None, api_key: str) -> pd.DataFrame:
    """
    Build a daily time series of article counts for each candidate using NewsAPI.

    For each day in the last `days_back` days, and for each candidate:
      - Query NewsAPI /v2/everything with q="\"Candidate Name\""
      - Restrict to language='en'
      - Use from=YYYY-MM-DD, to=YYYY-MM-DD
      - Use pageSize=1 and rely on totalResults for the daily count

    Returns:
      DataFrame with columns: date, <candidate1>, <candidate2>, ...
    """
    end = date.today()
    start = end - timedelta(days=days_back)
    dates = [start + timedelta(days=i) for i in range((end - start).days + 1)]

    # Prepare storage
    counts = {cand: [] for cand in candidates}

    for d in dates:
        day_str = d.isoformat()
        print(f"   [NewsAPI] Date={day_str}")
        for cand in candidates:
            # Basic query: exact phrase match on name
            q = f"\"{cand}\""
            # Optionally bias toward relevant state (soft signal)
            # We *could* append state name or code, but keep it simple for now.

            params = {
                "q": q,
                "language": "en",
                "from": day_str,
                "to": day_str,
                "pageSize": 1,  # we only need totalResults
                "sortBy": "publishedAt",
                "apiKey": api_key,
            }

            try:
                resp = requests.get(NEWSAPI_BASE_URL, params=params, timeout=10)
            except Exception as e:
                print(f"      ⚠️ Request error for {cand} on {day_str}: {e}", file=sys.stderr)
                counts[cand].append(0)
                continue

            if resp.status_code != 200:
                print(
                    f"      ⚠️ NewsAPI HTTP {resp.status_code} for {cand} on {day_str}: "
                    f"{resp.text[:200]}",
                    file=sys.stderr,
                )
                counts[cand].append(0)
                # small pause on non-200 to avoid hammering
                time.sleep(0.5)
                continue

            data = resp.json()
            if data.get("status") != "ok":
                print(
                    f"      ⚠️ NewsAPI error for {cand} on {day_str}: "
                    f"{json.dumps(data)[:200]}",
                    file=sys.stderr,
                )
                counts[cand].append(0)
                time.sleep(0.5)
                continue

            total = data.get("totalResults", 0)
            # NewsAPI may cap totalResults internally; we accept that as a truncated count
            counts[cand].append(total)

            # polite pause between candidates
            time.sleep(0.2)

        # Slightly longer pause per day to be gentle with the API
        time.sleep(0.5)

    df = pd.DataFrame({"date": dates})
    for cand in candidates:
        df[cand] = counts[cand]

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def compute_visibility_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    df: DataFrame with date + candidate columns
    """
    df = df.sort_values("date").set_index("date")

    # 7-day rolling mean
    rolling = df.rolling(window=ROLLING_WINDOW, min_periods=1).mean()

    # Sustained = mean over whole period
    sustained = rolling.mean()

    # Peak = max
    peak = rolling.max()

    # log-scale
    log_sustained = np.log1p(sustained)
    log_peak = np.log1p(peak)

    # Normalize 0–1
    sustained_scaled = (log_sustained - log_sustained.min()) / (log_sustained.max() - log_sustained.min() + 1e-6)
    peak_scaled = (log_peak - log_peak.min()) / (log_peak.max() - log_peak.min() + 1e-6)

    # hybrid score
    visibility = 0.8 * sustained_scaled + 0.2 * peak_scaled

    out_df = pd.DataFrame({
        "candidate": visibility.index.str.strip(),
        "visibility_score": visibility.values
    })

    return out_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="src/new_race_pipes/configs/races")
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    # Optional: force using news or CSV
    ap.add_argument("--source", choices=["auto", "newsapi", "csv"], default="auto",
                    help="auto = use CSV if present, otherwise NewsAPI; "
                         "newsapi = force NewsAPI; csv = force CSV (if exists).")
    args = ap.parse_args()

    config_dir = Path(args.config)
    race_cfg_path = config_dir / f"{args.race_id}.yaml"
    if not race_cfg_path.exists():
        raise FileNotFoundError(f"Race config not found: {race_cfg_path}")

    race = yaml.safe_load(race_cfg_path.read_text(encoding="utf-8")) or {}

    candidates = race.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Race {args.race_id} has no 'candidates' list in its config.")

    state = race.get("state")
    state = state.upper() if state and isinstance(state, str) else None

    # Optional, legacy CSV from cbg_data.google_trends_csv
    google_csv = (
        race.get("cbg_data", {})
            .get("google_trends_csv")
    )
    google_csv_path = Path(google_csv) if google_csv else None

    # Decide data source
    newsapi_key = os.environ.get("NEWSAPI_KEY")

    use_csv = False
    use_news = False

    if args.source == "csv":
        if not google_csv_path or not google_csv_path.exists():
            raise FileNotFoundError(
                f"--source=csv but cbg_data.google_trends_csv is not defined or file "
                f"does not exist for race {args.race_id}."
            )
        use_csv = True
    elif args.source == "newsapi":
        if not newsapi_key:
            raise RuntimeError("NEWSAPI_KEY is not set in the environment, cannot use NewsAPI.")
        use_news = True
    else:  # auto
        if google_csv_path and google_csv_path.exists():
            print(f"[Step 27] Using existing CSV for {args.race_id}: {google_csv_path}")
            use_csv = True
        else:
            if not newsapi_key:
                raise RuntimeError(
                    f"[Step 27] No CSV found and NEWSAPI_KEY not set. "
                    f"Cannot compute visibility for race {args.race_id}."
                )
            use_news = True

    # Prepare run directory
    run_dir = Path(args.out_root) / args.race_id / args.stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    # Load or fetch raw time series
    if use_csv:
        df_raw = load_trends_csv(google_csv_path)
    else:
        print(f"[Step 27] Using NewsAPI for visibility: race={args.race_id}, days_back={VISIBILITY_DAYS}")
        df_raw = fetch_news_visibility(candidates, VISIBILITY_DAYS, state, newsapi_key)

    # Keep only date + candidate columns
    keep_cols = ["date"] + candidates
    for c in candidates:
        if c not in df_raw.columns:
            print(f"⚠️ Candidate '{c}' not found as column in raw visibility data; filling zeros.")
            df_raw[c] = 0.0
    df = df_raw[keep_cols].copy()

    # Compute scores
    out_df = compute_visibility_scores(df)

    # Output
    out_path = run_dir / "google_visibility_scores.csv"
    out_df.to_csv(out_path, index=False)

    print(f"✅ Saved visibility scores → {out_path}")
    print(out_df)


if __name__ == "__main__":
    main()
