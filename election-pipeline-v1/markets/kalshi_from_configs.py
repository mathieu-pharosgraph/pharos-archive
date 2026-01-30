#!/usr/bin/env python3
"""
Build kalshi_market_map.yml from base race configs.

Expected in each *base* race config (no *_primary suffix):

kalshi:
  dem_primary_market_url: "https://kalshi.com/markets/..."
  gop_primary_market_url: "https://kalshi.com/markets/..."

We will:
- derive event_ticker from the URL (last path segment, uppercased),
- call GET /events/{event_ticker},
- inspect the returned markets,
- map markets to stage-specific candidates (DEM/GOP) or a single Field bucket,
- and write a mapping keyed by <base_id>_dem_primary / <base_id>_gop_primary.

Usage:
  PYTHONPATH=src \\
  python src/new_race_pipes/markets/kalshi_from_configs.py \\
    --races-dir src/new_race_pipes/configs/races \\
    --out-yaml src/new_race_pipes/markets/configs/kalshi_market_map.yml
"""

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, Any, List
import sys

# Make sure src/new_race_pipes is on sys.path so we can import _common
THIS_FILE = Path(__file__).resolve()
PKG_ROOT = THIS_FILE.parents[1]  # .../src/new_race_pipes
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
from _common import atomic_write_text
import tempfile, os

import requests
import yaml
from dotenv import load_dotenv

KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r") as f:
        return yaml.safe_load(f) or {}

def save_yaml(path: Path, obj: Dict[str, Any]) -> None:
    text = yaml.safe_dump(obj, sort_keys=True, allow_unicode=True)
    atomic_write_text(path, text)


def extract_event_ticker_from_url(url: str) -> str:
    """
    Given a Kalshi UI URL like:
      https://kalshi.com/markets/kxsenateohsr/ohio-republican-senate-nominee/kxsenateohsr-26
    return the event ticker string Kalshi's API uses, e.g. "KXSENATEOHSR-26".
    """
    m = re.search(r"/markets/[^/]+/[^/]+/([^/?#]+)", url)
    if not m:
        raise ValueError(f"Cannot extract event_ticker from URL: {url}")
    slug = m.group(1)
    return slug.upper()


def fetch_event_markets(event_ticker: str) -> List[Dict[str, Any]]:
    """
    Call Kalshi GET /events/{event_ticker} and return the 'markets' array.
    """
    resp = requests.get(f"{KALSHI_BASE}/events/{event_ticker}", timeout=30)
    resp.raise_for_status()
    data = resp.json()
    markets = data.get("markets") or data.get("event", {}).get("markets") or []
    return markets


def normalize_party(p: Any) -> str | None:
    if p is None:
        return None
    return str(p).strip().upper()


def stage_candidates(base_cfg: Dict[str, Any], stage: str) -> List[str]:
    """
    Return the list of candidates for a given stage ("DEM" or "GOP"),
    based on candidate_parties in the base config.
    """
    cands = base_cfg.get("candidates") or []
    parties = {k: normalize_party(v) for k, v in (base_cfg.get("candidate_parties") or {}).items()}
    want = stage.upper()
    return [c for c in cands if parties.get(c) == want]


def map_kalshi_markets_to_candidates(
    race_id: str,
    markets: List[Dict[str, Any]],
    candidates: List[str],
    party_label: str,
) -> List[Dict[str, Any]]:
    """
    Map Kalshi markets to:
      - specific candidates (if their name appears in title/subtitle/yes_sub_title),
      - one 'Field (other <party_label>)' bucket for generic 'other/any other person' markets.

    Returns a list of {ticker, candidate}.
    """
    cand_lowers = [(c, c.lower()) for c in candidates]
    field_label = f"Field (other {party_label})"

    mapped: List[Dict[str, Any]] = []
    field_seen = False

    for m in markets:
        ticker = m.get("ticker")
        if not ticker:
            continue

        title = (m.get("title") or "") + " " + (m.get("subtitle") or "") + " " + (m.get("yes_sub_title") or "")
        t_low = title.lower()

        # 1) Named candidate match
        best_cand: str | None = None
        for c, lc in cand_lowers:
            if lc and lc in t_low:
                best_cand = c
                break

        if best_cand:
            mapped.append({"ticker": ticker, "candidate": best_cand})
            continue

        # 2) Field-like contract?
        if any(kw in t_low for kw in ["any other", "all others", "other person", "other candidate"]):
            if not field_seen:
                mapped.append({"ticker": ticker, "candidate": field_label})
                field_seen = True
            continue

        # 3) Otherwise ignore (e.g. weird placeholders we don't know how to map)
        continue

    return mapped


def main():
    load_dotenv("secret.env", override=False)

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--races-dir",
        required=True,
        help="Directory containing base race YAML configs (no *_primary suffix)",
    )
    ap.add_argument(
        "--out-yaml",
        required=True,
        help="Path to kalshi_market_map.yml (created/overwritten)",
    )
    args = ap.parse_args()

    races_dir = Path(args.races_dir)
    out_path = Path(args.out_yaml)

    mapping: Dict[str, Any] = {}
    issues: List[Dict[str, str]] = []

    race_files = sorted(
        list(races_dir.glob("*.yml")) + list(races_dir.glob("*.yaml"))
    )

    if not race_files:
        print(f"[warn] no race configs found in {races_dir}")

    for path in race_files:
        base_cfg = load_yaml(path)
        base_id = base_cfg.get("id")
        if not base_id:
            issues.append(
                {
                    "race_id": "",
                    "file": str(path),
                    "status": "no_id",
                    "detail": "config has no id",
                }
            )
            continue

        # skip primary configs by convention
        if base_id.endswith(("_dem_primary", "_gop_primary")):
            continue

        kalshi_cfg = base_cfg.get("kalshi") or {}
        if not kalshi_cfg:
            issues.append(
                {
                    "race_id": base_id,
                    "file": str(path),
                    "status": "no_kalshi",
                    "detail": "no kalshi block in base config",
                }
            )
            continue

        for stage, url_key, party_label in [
            ("DEM", "dem_primary_market_url", "Democrats"),
            ("GOP", "gop_primary_market_url", "Republicans"),
        ]:
            url = kalshi_cfg.get(url_key)
            if not url:
                issues.append(
                    {
                        "race_id": f"{base_id}_{stage.lower()}_primary",
                        "file": str(path),
                        "status": "no_url",
                        "detail": f"kalshi.{url_key} not set",
                    }
                )
                continue

            primary_race_id = f"{base_id}_{stage.lower()}_primary"
            try:
                event_ticker = extract_event_ticker_from_url(url)
            except ValueError as e:
                print(f"[warn] {primary_race_id}: {e}")
                issues.append(
                    {
                        "race_id": primary_race_id,
                        "file": str(path),
                        "status": "bad_url",
                        "detail": str(e),
                    }
                )
                continue

            print(f"[info] {primary_race_id}: event_ticker = {event_ticker}")

            try:
                markets = fetch_event_markets(event_ticker)
            except Exception as e:
                print(
                    f"[warn] {primary_race_id}: error fetching event {event_ticker}: {e}"
                )
                issues.append(
                    {
                        "race_id": primary_race_id,
                        "file": str(path),
                        "status": "fetch_error",
                        "detail": str(e),
                    }
                )
                continue

            if not markets:
                print(f"[warn] {primary_race_id}: event has no markets")
                issues.append(
                    {
                        "race_id": primary_race_id,
                        "file": str(path),
                        "status": "no_markets",
                        "detail": f"event {event_ticker} returned no markets",
                    }
                )
                continue

            cands = stage_candidates(base_cfg, stage)
            if not cands:
                print(f"[warn] {primary_race_id}: no {stage} candidates in config")
                issues.append(
                    {
                        "race_id": primary_race_id,
                        "file": str(path),
                        "status": "no_stage_candidates",
                        "detail": f"no {stage} candidates in candidate_parties",
                    }
                )
                continue

            mapped_markets = map_kalshi_markets_to_candidates(
                primary_race_id, markets, cands, party_label
            )
            if not mapped_markets:
                print(
                    f"[warn] {primary_race_id}: markets found but could not map to candidates"
                )
                issues.append(
                    {
                        "race_id": primary_race_id,
                        "file": str(path),
                        "status": "no_match",
                        "detail": "markets found but no candidate/field matches",
                    }
                )
                continue

            mapping[primary_race_id] = {"markets": mapped_markets}
            print(
                f"[ok] {primary_race_id}: mapped {len(mapped_markets)} Kalshi markets "
                f"(example ticker={mapped_markets[0]['ticker']})"
            )
            issues.append(
                {
                    "race_id": primary_race_id,
                    "file": str(path),
                    "status": "ok",
                    "detail": f"mapped {len(mapped_markets)} markets",
                }
            )

    save_yaml(out_path, mapping)
    print(f"[ok] wrote mapping to {out_path}")

    # Issues CSV
    issues_path = out_path.with_name("kalshi_issues.csv")
    issues_path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp = tempfile.mkstemp(prefix="kalshi_issues_", suffix=".csv", dir=str(issues_path.parent))
    try:
        with os.fdopen(fd, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["race_id", "file", "status", "detail"])
            writer.writeheader()
            for row in issues:
                writer.writerow(row)
        os.replace(tmp, str(issues_path))
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass

    print(f"[ok] wrote issues report to {issues_path}")


if __name__ == "__main__":
    main()
