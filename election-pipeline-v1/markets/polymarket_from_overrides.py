#!/usr/bin/env python3
"""
Build polymarket_market_map.yml from race primary configs.

Usage:
  PYTHONPATH=src \
  python src/new_race_pipes/markets/polymarket_from_overrides.py \
    --races-dir src/new_race_pipes/configs/races \
    --out-yaml src/new_race_pipes/markets/configs/polymarket_market_map.yml
"""

import argparse, re, requests, yaml
from pathlib import Path
from typing import Dict, Any, List
import sys

# Make sure src/new_race_pipes is on sys.path so we can import _common
THIS_FILE = Path(__file__).resolve()
PKG_ROOT = THIS_FILE.parents[1]  # .../src/new_race_pipes
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
from _common import atomic_write_text

GAMMA_BASE = "https://gamma-api.polymarket.com"


def load_yaml(path: Path) -> dict:
    with path.open("r") as f:
        return yaml.safe_load(f) or {}


def save_yaml(path: Path, obj: dict):
    text = yaml.safe_dump(obj, sort_keys=True, allow_unicode=True)
    atomic_write_text(path, text)


def extract_slug(event_url: str) -> str:
    m = re.search(r"/event/([^?]+)", event_url)
    if not m:
        raise ValueError(f"Could not parse slug from URL: {event_url}")
    return m.group(1)


def fetch_event(slug: str) -> Dict[str, Any]:
    resp = requests.get(f"{GAMMA_BASE}/events/slug/{slug}", timeout=20)
    resp.raise_for_status()
    return resp.json()


def map_markets_to_candidates(
    race_id: str,
    markets: List[Dict[str, Any]],
    candidates: List[str],
) -> List[Dict[str, Any]]:
    cand_lowers = [(c, c.lower()) for c in candidates]
    party_label = "Democrats" if race_id.endswith("_dem_primary") else "Republicans"
    field_label = f"Field (other {party_label})"

    named, field_market = [], None

    for m in markets:
        mid = str(m.get("id") or m.get("marketId") or "")
        if not mid:
            continue

        q = m.get("question") or ""
        desc = m.get("description") or ""
        text = f"{q} {desc}".lower()

        # 1) Named candidate?
        best_cand = None
        for c, lc in cand_lowers:
            if lc and lc in text:
                best_cand = c
                break

        if best_cand:
            named.append(
                {
                    "market_id": mid,
                    "condition_id": m.get("conditionId"),
                    "question": q,
                    "slug": m.get("slug"),
                    "outcome": q or desc or m.get("slug") or mid,
                    "candidate": best_cand,
                }
            )
            continue

        # 2) Field?
        if (
            "any other person" in text
            or "another person" in text
            or "any other candidate" in text
        ):
            if field_market is None:
                field_market = {
                    "market_id": mid,
                    "condition_id": m.get("conditionId"),
                    "question": q,
                    "slug": m.get("slug"),
                    "outcome": q or desc or m.get("slug") or mid,
                    "candidate": field_label,
                }
            continue

        # 3) Ignore Person/Player slots & others
        if text.startswith("will person ") or text.startswith("will player "):
            continue

        continue

    result = list(named)
    if field_market is not None:
        result.append(field_market)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--races-dir", required=True)
    ap.add_argument("--out-yaml", required=True)
    args = ap.parse_args()

    races_dir = Path(args.races_dir)
    out_path = Path(args.out_yaml)

    existing_map = load_yaml(out_path) if out_path.exists() else {}
    updated_map: Dict[str, Any] = dict(existing_map)

    issues = []

    # Scan *_primary.yml configs
    race_files = sorted(
        list(races_dir.glob("*_primary.yml")) + list(races_dir.glob("*_primary.yaml"))
    )

    for path in race_files:
        cfg = load_yaml(path)
        race_id = cfg.get("id")
        if not race_id:
            continue

        poly = cfg.get("polymarket") or {}
        event_url = poly.get("event_url")
        if not event_url:
            issues.append(
                {"race_id": race_id, "slug": "", "status": "no_url", "detail": "no event_url"}
            )
            continue

        candidates = cfg.get("candidates") or []
        if not candidates:
            issues.append(
                {"race_id": race_id, "slug": "", "status": "no_candidates", "detail": "no candidates in config"}
            )
            continue

        slug = extract_slug(event_url)
        print(f"[info] {race_id}: slug = {slug}")

        try:
            event = fetch_event(slug)
        except Exception as e:
            print(f"[warn] {race_id}: error fetching event for slug {slug}: {e}")
            issues.append(
                {"race_id": race_id, "slug": slug, "status": "error", "detail": str(e)}
            )
            continue

        markets = event.get("markets") or []
        if not markets:
            print(f"[warn] {race_id}: event has no markets")
            issues.append(
                {"race_id": race_id, "slug": slug, "status": "no_markets", "detail": "event has no markets"}
            )
            continue

        mapped = map_markets_to_candidates(race_id, markets, candidates)
        if not mapped:
            print(f"[warn] {race_id}: markets found but could not map to candidates")
            issues.append(
                {"race_id": race_id, "slug": slug, "status": "no_match", "detail": "no named/field mapping"}
            )
            continue

        updated_map[race_id] = {"markets": mapped}
        print(
            f"[ok] {race_id}: mapped {len(mapped)} markets from event_url "
            f"(example market_id={mapped[0]['market_id']})"
        )
        issues.append(
            {
                "race_id": race_id,
                "slug": slug,
                "status": "ok",
                "detail": f"mapped {len(mapped)} markets",
            }
        )

    save_yaml(out_path, updated_map)
    print(f"[ok] wrote mapping to {out_path}")

    # Optional issues report
    import csv
    issues_path = out_path.with_name("polymarket_issues.csv")
    with issues_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["race_id", "slug", "status", "detail"])
        writer.writeheader()
        for row in issues:
            writer.writerow(row)
    print(f"[ok] wrote issues report to {issues_path}")


if __name__ == "__main__":
    main()
