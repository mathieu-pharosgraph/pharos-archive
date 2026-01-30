#!/usr/bin/env python3
"""
Backfill + incremental update of daily Kalshi prices for all mapped markets.

We use Kalshi's public GET /markets/trades endpoint:
https://api.elections.kalshi.com/trade-api/v2/markets/trades

and aggregate trades into daily last-price series.

Usage:
  PYTHONPATH=src \\
  python src/new_race_pipes/markets/kalshi_update_prices.py \\
    --mapping src/new_race_pipes/markets/configs/kalshi_market_map.yml \\
    --out data/markets/kalshi_daily_prices.parquet
"""

import argparse
import datetime as dt
from pathlib import Path
from typing import Dict, Any, List

import pandas as pd
import requests
import yaml
from dotenv import load_dotenv

KALSHI_BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r") as f:
        return yaml.safe_load(f) or {}


def read_prices(path: Path) -> pd.DataFrame:
    if not path.exists():
        cols = [
            "race_id",
            "candidate",
            "market_ticker",
            "timestamp",
            "date",
            "implied_prob",
        ]
        return pd.DataFrame(columns=cols)
    return pd.read_parquet(path)


def fetch_trades_for_ticker(ticker: str, min_ts: int | None = None) -> List[Dict[str, Any]]:
    """
    Fetch trades for a given market ticker via GET /markets/trades.
    We use cursor-based pagination and optionally filter with min_ts.
    """
    trades: List[Dict[str, Any]] = []
    cursor: str | None = None

    while True:
        params: Dict[str, Any] = {
            "limit": 1000,
            "ticker": ticker,
        }
        if cursor:
            params["cursor"] = cursor
        if min_ts is not None:
            params["min_ts"] = min_ts

        resp = requests.get(
            f"{KALSHI_BASE_URL}/markets/trades", params=params, timeout=30
        )
        resp.raise_for_status()
        data = resp.json()
        batch = data.get("trades") or []
        trades.extend(batch)

        cursor = data.get("cursor")
        if not cursor:
            break

        # After the first page with min_ts, we can drop min_ts for subsequent pages
        min_ts = None

    return trades


def main():
    load_dotenv("secret.env", override=False)

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mapping",
        required=True,
        help="YAML with race_id → markets → ticker,candidate",
    )
    ap.add_argument(
        "--out",
        required=True,
        help="Parquet file for daily Kalshi prices (created/updated)",
    )
    args = ap.parse_args()

    mapping_path = Path(args.mapping)
    out_path = Path(args.out)

    mapping = load_yaml(mapping_path)
    prices = read_prices(out_path)

    new_rows: List[Dict[str, Any]] = []

    for race_id, cfg in mapping.items():
        markets = cfg.get("markets") or []
        for m in markets:
            ticker = m["ticker"]
            cand = m.get("candidate") or "UNKNOWN"

            # Determine incremental min_ts based on existing data for this ticker
            mask = (prices["market_ticker"] == ticker) & (prices["race_id"] == race_id)
            if mask.any():
                last_ts = prices.loc[mask, "timestamp"].max()
                min_ts = int(last_ts.timestamp()) + 1
                print(
                    f"[update] {race_id} / {cand} ({ticker}): from {last_ts.date()}+1"
                )
            else:
                min_ts = None
                print(
                    f"[backfill] {race_id} / {cand} ({ticker}): full history (no existing rows)"
                )

            try:
                trades = fetch_trades_for_ticker(ticker, min_ts=min_ts)
            except Exception as e:
                print(
                    f"[warn] error fetching trades for {race_id} / {cand} "
                    f"(ticker={ticker}): {e}"
                )
                continue

            if not trades:
                continue

            df_tr = pd.DataFrame(trades)
            # created_time is ISO8601 string
            df_tr["timestamp"] = pd.to_datetime(df_tr["created_time"], utc=True)
            df_tr["date"] = df_tr["timestamp"].dt.date

            # yes_price_dollars is a string like "0.5600"
            df_tr["implied_prob"] = df_tr["yes_price_dollars"].astype(float)

            # Take last trade per day as daily close
            df_daily = (
                df_tr.sort_values("timestamp")
                .groupby("date")
                .tail(1)[["timestamp", "date", "implied_prob"]]
            )

            for _, row in df_daily.iterrows():
                new_rows.append(
                    {
                        "race_id": race_id,
                        "candidate": cand,
                        "market_ticker": ticker,
                        "timestamp": row["timestamp"].to_pydatetime(),
                        "date": row["date"],
                        "implied_prob": row["implied_prob"],
                    }
                )

    if not new_rows:
        print("[ok] no new Kalshi history; nothing to write")
        return

    df_new = pd.concat([prices, pd.DataFrame(new_rows)], ignore_index=True)
    df_new.drop_duplicates(
        subset=["race_id", "candidate", "market_ticker", "date"],
        keep="last",
        inplace=True,
    )
    df_new.sort_values(["race_id", "candidate", "date"], inplace=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_new.to_parquet(out_path, index=False)
    print(f"[ok] wrote {len(df_new)} rows to {out_path}")


if __name__ == "__main__":
    main()
