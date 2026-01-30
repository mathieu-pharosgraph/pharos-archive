#!/usr/bin/env python3
"""
Discover Polymarket market_ids for race configs and update a mapping YAML.

Usage:
  PYTHONPATH=src \
  python src/new_race_pipes/markets/polymarket_discover_markets.py \
    --races-dir src/new_race_pipes/configs/races \
    --out-yaml src/markets/configs/polymarket_market_map.yml

Optional:
  --race-ids al_2026_senate_gop_primary,tx_2026_senate_gop_primary
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Any, List

import requests
import yaml

GAMMA_BASE = "https://gamma-api.polymarket.com"


# --- Small helper: US state postal → full name (for matching) ----
STATE_NAMES = {
    "AL": "Alabama",
    "AK": "Alaska",
    "AZ": "Arizona",
    "AR": "Arkansas",
    "CA": "California",
    "CO": "Colorado",
    "CT": "Connecticut",
    "DE": "Delaware",
    "FL": "Florida",
    "GA": "Georgia",
    "HI": "Hawaii",
    "ID": "Idaho",
    "IL": "Illinois",
    "IN": "Indiana",
    "IA": "Iowa",
    "KS": "Kansas",
    "KY": "Kentucky",
    "LA": "Louisiana",
    "ME": "Maine",
    "MD": "Maryland",
    "MA": "Massachusetts",
    "MI": "Michigan",
    "MN": "Minnesota",
    "MS": "Mississippi",
    "MO": "Missouri",
    "MT": "Montana",
    "NE": "Nebraska",
    "NV": "Nevada",
    "NH": "New Hampshire",
    "NJ": "New Jersey",
    "NM": "New Mexico",
    "NY": "New York",
    "NC": "North Carolina",
    "ND": "North Dakota",
    "OH": "Ohio",
    "OK": "Oklahoma",
    "OR": "Oregon",
    "PA": "Pennsylvania",
    "RI": "Rhode Island",
    "SC": "South Carolina",
    "SD": "South Dakota",
    "TN": "Tennessee",
    "TX": "Texas",
    "UT": "Utah",
    "VT": "Vermont",
    "VA": "Virginia",
    "WA": "Washington",
    "WV": "West Virginia",
    "WI": "Wisconsin",
    "WY": "Wyoming",
}


def load_yaml(path: Path):
    if not path.exists():
        return {}
    with path.open("r") as f:
        return yaml.safe_load(f) or {}


def save_yaml(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        yaml.safe_dump(obj, f, sort_keys=True, allow_unicode=True)


# --------- Fetch all open Gamma markets once per run ---------


def fetch_all_open_markets(limit: int = 200, max_pages: int = 20) -> List[Dict[str, Any]]:
    """
    Fetch open markets from Gamma /markets with pagination.
    We fetch up to limit * max_pages markets max (sane upper bound).
    """
    markets: Dict[str, Dict[str, Any]] = {}
    offset = 0

    for page_idx in range(max_pages):
        params = {
            "closed": "false",
            "limit": str(limit),
            "offset": str(offset),
            "order": "id",
            "ascending": "false",
        }
        try:
            resp = requests.get(f"{GAMMA_BASE}/markets", params=params, timeout=20)
            resp.raise_for_status()
        except Exception as e:
            print(
                f"[warn] error fetching markets page {page_idx} (offset={offset}): {e}",
                file=sys.stderr,
            )
            break

        data = resp.json()
        if not data:
            break

        for m in data:
            mid = m.get("id")
            if not isinstance(m, dict) or not mid:
                continue
            markets[mid] = m

        if len(data) < limit:
            # last page
            break

        offset += limit
        time.sleep(0.2)  # be polite

    print(f"[info] fetched {len(markets)} open markets from Gamma")
    return list(markets.values())


# --------- Heuristics for matching markets to a race ---------


def build_search_terms(race_cfg: dict) -> List[str]:
    """
    Build some text tokens to look for in market questions/slugs.
    This is used only for scoring, not for API search.
    """
    terms = []
    label = race_cfg.get("label") or ""
    state = race_cfg.get("state") or ""
    rid = race_cfg.get("id") or ""

    terms.append(label)

    # approximate patterns for primaries
    if rid.endswith("_gop_primary"):
        terms.extend(
            [
                "republican primary",
                "gop primary",
                "republican nomination",
            ]
        )
    elif rid.endswith("_dem_primary"):
        terms.extend(
            [
                "democratic primary",
                "dem primary",
                "democratic nomination",
            ]
        )

    # Remove empties / dupes
    out = []
    seen = set()
    for t in terms:
        t = (t or "").strip()
        if not t:
            continue
        lt = t.lower()
        if lt in seen:
            continue
        seen.add(lt)
        out.append(t)
    return out


def pick_markets_for_race(
    race_cfg: dict, candidates: List[str], all_markets: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Given one race config and the global list of open markets,
    pick the markets that look like they belong to this race.
    """
    rid = race_cfg.get("id")
    state_abbr = (race_cfg.get("state") or "").upper()
    state_name = STATE_NAMES.get(state_abbr)
    is_gop = rid.endswith("_gop_primary") if rid else False
    is_dem = rid.endswith("_dem_primary") if rid else False

    search_terms = [t.lower() for t in build_search_terms(race_cfg)]
    candidate_lowers = [c.lower() for c in candidates]

    selected = []

    for m in all_markets:
        question = (m.get("question") or "").lower()
        slug = (m.get("slug") or "").lower()
        category = (m.get("category") or "").lower()
        desc = (m.get("description") or "").lower()

        # quick filter: we mostly care about politics
        if category and "politic" not in category:
            continue

        text = " ".join([question, slug, desc])

        score = 0

        # state signal
        if state_name and state_name.lower() in text:
            score += 3
        if state_abbr and f"{state_abbr.lower()} " in text:
            score += 1

        # office / race type
        if "senate" in text:
            score += 2
        if "governor" in text:
            score += 2
        if "house" in text or "congress" in text or "district" in text:
            score += 1

        # primary vs general
        if is_gop and ("republican" in text or "gop" in text):
            score += 2
        if is_dem and ("democrat" in text or "democratic" in text):
            score += 2
        if "primary" in text:
            score += 1
        if "general" in text:
            score += 1

        # match search_terms (mainly the label string)
        for term in search_terms:
            if term in text:
                score += 1

        # candidate name hits
        for c in candidate_lowers:
            if c and c in text:
                score += 3

        if score <= 0:
            continue

        m_copy = dict(m)
        m_copy["_match_score"] = score
        selected.append(m_copy)

    if not selected:
        return []

    # sort by score, keep top N to avoid mapping the whole world
    selected.sort(key=lambda x: x.get("_match_score", 0), reverse=True)
    top = selected[:20]

    out = []
    for m in top:
        mid = m["id"]
        question = m.get("question") or ""
        slug = m.get("slug") or ""
        condition_id = m.get("conditionId")
        desc = m.get("description") or ""

        # we don't have per-candidate outcomes here; treat each market as
        # one "bucket" that you can later inspect or refine manually.
        outcome_text = question or desc or slug

        # Try to associate with one candidate if name is present; else generic
        best_cand = None
        lower_outcome = outcome_text.lower()
        for c in candidates:
            if c.lower() in lower_outcome:
                best_cand = c
                break
        if best_cand is None:
            best_cand = outcome_text

        out.append(
            {
                "market_id": mid,
                "condition_id": condition_id,
                "question": question,
                "slug": slug,
                "outcome": outcome_text,
                "candidate": best_cand,
                "category": m.get("category"),
                "match_score": m.get("_match_score", 0),
            }
        )

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--races-dir",
        required=True,
        help="Directory with race YAML configs (we'll typically target *_primary.yml)",
    )
    ap.add_argument(
        "--out-yaml",
        required=True,
        help="Path to polymarket_market_map.yml (created or updated)",
    )
    ap.add_argument(
        "--race-ids",
        help="Comma-separated subset of race_ids to process (default: all *_primary)",
    )
    args = ap.parse_args()

    races_dir = Path(args.races_dir)
    out_yaml = Path(args.out_yaml)

    existing_map = load_yaml(out_yaml)
    if existing_map is None:
        existing_map = {}

    race_id_filter = None
    if args.race_ids:
        race_id_filter = {r.strip() for r in args.race_ids.split(",") if r.strip()}

    # Load all races
    race_files = sorted(
        list(races_dir.glob("*.yml")) + list(races_dir.glob("*.yaml"))
    )

    # Fetch all open markets once
    all_markets = fetch_all_open_markets()

    updated_map = dict(existing_map)

    for path in race_files:
        cfg = load_yaml(path)
        rid = cfg.get("id")
        if not rid:
            continue

        # default: only primaries
        if not rid.endswith(("_gop_primary", "_dem_primary")):
            continue

        if race_id_filter and rid not in race_id_filter:
            continue

        candidates = cfg.get("candidates") or []
        if not candidates:
            print(f"[skip] {rid}: no candidates list", file=sys.stderr)
            continue

        markets = pick_markets_for_race(cfg, candidates, all_markets)
        if not markets:
            print(f"[warn] {rid}: no matching markets discovered", file=sys.stderr)
            continue

        updated_map[rid] = {"markets": markets}
        print(
            f"[ok] {rid}: mapped {len(markets)} candidate markets "
            f"(top score={markets[0]['match_score']})"
        )

    save_yaml(out_yaml, updated_map)
    print(f"[ok] wrote mapping to {out_yaml}")


if __name__ == "__main__":
    main()
