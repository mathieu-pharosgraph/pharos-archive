#!/usr/bin/env python3
"""
Backfill + incremental update of daily Polymarket prices for all mapped markets.

Usage:
  PYTHONPATH=src \
  python src/new_race_pipes/markets/polymarket_update_prices.py \
    --mapping src/new_race_pipes/markets/configs/polymarket_market_map.yml \
    --out data/markets/polymarket_daily_prices.parquet \
    --history-days 365   # currently unused, but kept for CLI compat
"""

import argparse
import datetime as dt
from functools import lru_cache
from pathlib import Path
from typing import Dict, Any, List
import json

import pandas as pd
import requests
import yaml

CLOB_BASE = "https://clob.polymarket.com"
GAMMA_BASE = "https://gamma-api.polymarket.com"


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r") as f:
        return yaml.safe_load(f) or {}


def read_prices(path: Path) -> pd.DataFrame:
    if not path.exists():
        cols = [
            "race_id",
            "candidate",
            "market_id",   # Gamma market id
            "token_id",    # CLOB token id (YES)
            "condition_id",
            "timestamp",
            "date",
            "implied_prob",
        ]
        return pd.DataFrame(columns=cols)
    return pd.read_parquet(path)


@lru_cache(maxsize=None)
def get_token_id_for_market(market_id: str) -> str | None:
    """
    Look up the CLOB token id(s) for a Gamma market id via Gamma /markets/{id},
    and return the first one (YES leg).
    Handles clobTokenIds as a JSON-encoded string or a list.
    """
    try:
        resp = requests.get(f"{GAMMA_BASE}/markets/{market_id}", timeout=20)
        resp.raise_for_status()
    except Exception as e:
        print(f"[warn] gamma lookup failed for market_id={market_id}: {e}")
        return None

    data = resp.json()
    clob_ids = data.get("clobTokenIds")

    if not clob_ids:
        return None

    parts: list[str] = []

    if isinstance(clob_ids, str):
        s = clob_ids.strip()
        # Case 1: looks like a JSON array, e.g. '["4515...","1234..."]'
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    parts = [str(p).strip() for p in parsed if str(p).strip()]
            except Exception:
                # Fallback: strip common brackets/quotes
                cleaned = s.strip("[]\"' ")
                if cleaned:
                    parts = [cleaned]
        else:
            # Case 2: simple string id
            parts = [s]
    elif isinstance(clob_ids, list):
        parts = [str(p).strip() for p in clob_ids if str(p).strip()]
    else:
        parts = []

    if not parts:
        return None

    # For binary "Will X...?" markets, take the first token id as YES
    token_id = parts[0]
    return token_id


def fetch_daily_history(token_id: str) -> List[Dict[str, Any]]:
    """
    Fetch full daily price history for a token via /prices-history.
    We use interval=1d and let the API handle the time window.
    """
    params = {
        "market": token_id,
        "interval": "max",
    }
    resp = requests.get(f"{CLOB_BASE}/prices-history", params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    history = data.get("history") or []
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mapping",
        required=True,
        help="YAML with race_id → markets → market_id,candidate,...",
    )
    ap.add_argument(
        "--out",
        required=True,
        help="Parquet file for daily prices (created/updated)",
    )
    ap.add_argument(
        "--history-days",
        type=int,
        default=365,
        help="Kept for CLI compat; currently unused",
    )
    args = ap.parse_args()

    mapping_path = Path(args.mapping)
    out_path = Path(args.out)

    mapping = load_yaml(mapping_path)
    prices = read_prices(out_path)

    new_rows: list[dict] = []

    for race_id, cfg in mapping.items():
        markets = cfg.get("markets") or []
        for m in markets:
            mid = str(m["market_id"])
            cand = m.get("candidate") or m.get("outcome") or "UNKNOWN"
            condition_id = m.get("condition_id")

            token_id = get_token_id_for_market(mid)
            if not token_id:
                print(
                    f"[warn] no CLOB token_id for {race_id} / {cand} "
                    f"(Gamma market_id={mid})"
                )
                continue

            print(f"[fetch] {race_id} / {cand} ({mid} -> token {token_id})")

            try:
                history = fetch_daily_history(token_id)
            except Exception as e:
                print(
                    f"[warn] error fetching history for {race_id} / {cand} "
                    f"(token {token_id}): {e}"
                )
                continue

            if not history:
                continue

            for h in history:
                # timeseries: t = unix ts, p = price
                ts = dt.datetime.utcfromtimestamp(h["t"])
                new_rows.append(
                    {
                        "race_id": race_id,
                        "candidate": cand,
                        "market_id": mid,
                        "token_id": token_id,
                        "condition_id": condition_id,
                        "timestamp": ts,
                        "date": ts.date(),
                        "implied_prob": h.get("p"),
                    }
                )

    if not new_rows:
        print("[ok] no new history; nothing to write")
        return

    df_new = pd.concat([prices, pd.DataFrame(new_rows)], ignore_index=True)
    df_new.drop_duplicates(
        subset=["market_id", "token_id", "date"], keep="last", inplace=True
    )
    df_new.sort_values(["race_id", "candidate", "date"], inplace=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_new.to_parquet(out_path, index=False)
    print(f"[ok] wrote {len(df_new)} rows to {out_path}")


if __name__ == "__main__":
    main()
