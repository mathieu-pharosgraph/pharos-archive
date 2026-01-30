#!/usr/bin/env python3
"""
Fetch Google Trends data for a race's candidates and prepare a CSV suitable for
27_compute_google_visibility_scores.py.

This script can be run independently from the main pipeline.
"""

import argparse
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
from pytrends.request import TrendReq
from pytrends.exceptions import TooManyRequestsError

# Set up path BEFORE importing _common
HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]  # src/new_race_pipes
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from _common import load_yaml


def chunked(iterable, n):
    """Yield successive n-sized chunks from a list."""
    for i in range(0, len(iterable), n):
        yield iterable[i:i+n]


def interest_over_time_with_retry(pytrends, max_retries=5, base_sleep=60):
    """
    Call pytrends.interest_over_time() with retry/backoff on 429.

    Sleep schedule: base_sleep, 2*base_sleep, 3*base_sleep, ...
    Example: 60s, 120s, 180s, 240s, 300s.
    """
    last_exc = None
    for attempt in range(max_retries):
        try:
            return pytrends.interest_over_time()
        except TooManyRequestsError as e:
            last_exc = e
            if attempt == max_retries - 1:
                print(f"❌ Google Trends 429 even after {max_retries} attempts. Giving up.")
                raise

            sleep_sec = base_sleep * (attempt + 1)
            print(f"⚠️ Google Trends 429 (attempt {attempt+1}/{max_retries}). "
                  f"Sleeping {sleep_sec} seconds before retry...")
            time.sleep(sleep_sec)

    raise last_exc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="src/new_race_pipes/configs/races")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--start-date", default=None)
    ap.add_argument("--end-date", default=None)
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--tz", default="US/Eastern")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    yaml_path = (
        cfg_path / f"{args.race_id}.yaml"
        if cfg_path.is_dir() else cfg_path
    )

    if not yaml_path.exists():
        print(f"❌ Config YAML not found at {yaml_path}", file=sys.stderr)
        sys.exit(2)

    cfg = load_yaml(yaml_path)
    candidates = cfg.get("candidates") or []
    if not candidates:
        print(f"❌ No 'candidates' in {yaml_path}", file=sys.stderr)
        sys.exit(2)

    # Determine geo
    state = cfg.get("state")
    geo = f"US-{state.upper()}" if state and len(state) == 2 else "US"

    end_str = args.end_date or date.today().isoformat()
    end_dt = datetime.strptime(end_str, "%Y-%m-%d")

    # Output path
    if args.out_csv:
        out_path = Path(args.out_csv)
    else:
        out_path = Path("data/trends") / f"{args.race_id}_google_trends.csv"

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Determine start date
    if args.start_date:
        start_dt = datetime.strptime(args.start_date, "%Y-%m-%d")
    else:
        if out_path.exists():
            existing = pd.read_csv(out_path, parse_dates=["date"])
            last_date = existing["date"].max()
            if pd.isna(last_date):
                start_dt = end_dt - timedelta(days=180)
            else:
                start_dt = last_date + timedelta(days=1)
                if start_dt > end_dt:
                    print(f"✅ Trends file {out_path} already up-to-date.")
                    return
        else:
            start_dt = end_dt - timedelta(days=180)

    start_str = start_dt.strftime("%Y-%m-%d")
    timeframe = f"{start_str} {end_str}"

    print(f"▶️ Fetching Google Trends for race={args.race_id}")
    print(f"   Candidates: {candidates}")
    print(f"   Geo: {geo}  Timeframe: {timeframe}")

    # Initialize pytrends
    pytrends = TrendReq(hl="en-US", tz=0)

    ANCHOR = "election"
    all_frames = []
    anchor_peaks = []

    for chunk in chunked(candidates, 4):
        query_terms = chunk + [ANCHOR]
        print(f"   fetching chunk (with anchor): {query_terms}")
        pytrends.build_payload(query_terms, timeframe=timeframe, geo=geo)
        df = interest_over_time_with_retry(pytrends, max_retries=5, base_sleep=60)
        if df.empty:
            print(f"   ⚠️ Empty trends result for {query_terms}")
            continue

        df = df.drop(columns=[c for c in ["isPartial"] if c in df.columns])

        if ANCHOR not in df.columns:
            print(f"   ⚠️ Missing anchor '{ANCHOR}' in result for {query_terms}")
            continue

        chunk_peak = df[ANCHOR].max()
        if pd.isna(chunk_peak) or chunk_peak <= 0:
            print(f"   ⚠️ Non-positive anchor peak for {query_terms}")
            continue

        df = df.rename(columns={ANCHOR: "ANCHOR_TERM"})
        all_frames.append(df)
        anchor_peaks.append(chunk_peak)

        time.sleep(30)  # polite pause

    if not all_frames:
        print("❌ No trends data returned.", file=sys.stderr)
        sys.exit(3)

    # Normalize anchor across chunks
    global_anchor_max = max(anchor_peaks)
    print(f"   Global anchor peak: {global_anchor_max}")

    scaled_frames = []
    for df, chunk_peak in zip(all_frames, anchor_peaks):
        scale = global_anchor_max / chunk_peak if chunk_peak > 0 else 1.0
        df_scaled = df.copy()
        for col in df_scaled.columns:
            df_scaled[col] = df_scaled[col] * scale
        scaled_frames.append(df_scaled)

    # Merge
    merged = scaled_frames[0].copy()
    for df in scaled_frames[1:]:
        merged = merged.join(df.drop(columns=["ANCHOR_TERM"]), how="outer")

    merged = merged.reset_index().rename(columns={"date": "date"})
    merged["date"] = merged["date"].dt.strftime("%Y-%m-%d")
    keep_cols = ["date"] + [c for c in candidates if c in merged.columns]
    merged = merged[keep_cols].fillna(0)

    # Write CSV
    if out_path.exists():
        old = pd.read_csv(out_path)
        combined = pd.concat([old, merged]).drop_duplicates("date").sort_values("date")
        combined.to_csv(out_path, index=False)
        print(f"✅ Updated existing Google Trends CSV → {out_path}")
    else:
        merged.to_csv(out_path, index=False)
        print(f"✅ Saved new Google Trends CSV → {out_path}")

    print(f"   Rows: {len(merged)}")
    print("   Done.")
    

if __name__ == "__main__":
    main()
