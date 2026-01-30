#!/usr/bin/env python3
"""
Generate GOP/DEM primary configs from base race configs.

Usage:
  PYTHONPATH=src \
  python src/new_race_pipes/tools/generate_primary_configs.py \
    --races-dir src/new_race_pipes/configs/races
"""

import argparse
from pathlib import Path
import yaml
import sys

# Make sure src/new_race_pipes is on sys.path so we can import _common
THIS_FILE = Path(__file__).resolve()
PKG_ROOT = THIS_FILE.parents[1]  # .../src/new_race_pipes
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
from _common import atomic_write_text

PRIMARY_SUFFIXES = ("_gop_primary", "_dem_primary")


def load_yaml(path: Path):
    raw = path.read_bytes()
    return yaml.safe_load(raw.decode("utf-8"))


def save_yaml(path: Path, obj):
    # atomic write to avoid partially-written YAML when parallel runs overlap
    text = yaml.safe_dump(obj, sort_keys=False, allow_unicode=True)
    atomic_write_text(path, text)


def normalize_party_map(candidate_parties: dict) -> dict:
    """
    Normalize party labels: strip whitespace and uppercase.
    e.g. 'GOP ' -> 'GOP', 'dem' -> 'DEM'
    """
    out = {}
    for k, v in (candidate_parties or {}).items():
        if v is None:
            out[k] = None
        else:
            out[k] = str(v).strip().upper()
    return out


def make_primary_config(base_cfg: dict, party: str) -> dict | None:
    raw_parties = base_cfg.get("candidate_parties") or {}
    candidate_parties = normalize_party_map(raw_parties)
    candidates = base_cfg.get("candidates") or []

    selected = [c for c in candidates if candidate_parties.get(c) == party]
    if not selected:
        return None

    cfg = dict(base_cfg)  # shallow copy

    base_id = base_cfg["id"]
    state = base_cfg.get("state", "")

    if party.upper() == "GOP":
        cfg["id"] = f"{base_id}_gop_primary"
        suffix_label = "GOP Senate Primary"
        context_suffix = " This is the Republican primary for this race."
        stage_key = "gop_primary_event_url"
    elif party.upper() == "DEM":
        cfg["id"] = f"{base_id}_dem_primary"
        suffix_label = "Democratic Senate Primary"
        context_suffix = " This is the Democratic primary for this race."
        stage_key = "dem_primary_event_url"
    else:
        raise ValueError(f"Unsupported party: {party}")

    cfg["label"] = f"{state} 2026 {suffix_label}".strip() or base_cfg.get("label", "")
    base_ctx = base_cfg.get("context") or ""
    if context_suffix.strip() not in base_ctx:
        cfg["context"] = (base_ctx + " " + context_suffix).strip()
    else:
        cfg["context"] = base_ctx

    # Restrict candidates + related mappings
    cfg["candidates"] = selected

    # default candidates: handle both "default candidates" and "default_candidates"
    default_candidates = (
        base_cfg.get("default candidates")
        or base_cfg.get("default_candidates")
        or []
    )
    filtered_defaults = [c for c in default_candidates if c in selected]
    if filtered_defaults:
        cfg["default candidates"] = filtered_defaults

    # candidate_parties
    cfg["candidate_parties"] = {
        c: candidate_parties.get(c) for c in selected if candidate_parties.get(c)
    }

    # candidate_photos
    if "candidate_photos" in base_cfg:
        cfg["candidate_photos"] = {
            c: url for c, url in base_cfg["candidate_photos"].items() if c in selected
        }

    # Mark where this came from
    cfg["base_race_id"] = base_id

    # NEW: propagate the right Polymarket event URL for this stage
    base_poly = base_cfg.get("polymarket") or {}
    event_url = base_poly.get(stage_key)
    if event_url:
        cfg["polymarket"] = {"event_url": event_url}
    else:
        # If no url for this stage, drop polymarket from child
        cfg.pop("polymarket", None)
    
    base_kalshi = base_cfg.get("kalshi") or {}
    if party.upper() == "GOP":
        k_url = base_kalshi.get("gop_primary_market_url")
        stage_key = "gop_primary_event_url"
    elif party.upper() == "DEM":
        k_url = base_kalshi.get("dem_primary_market_url")
        stage_key = "dem_primary_event_url"

    if k_url:
        cfg.setdefault("kalshi", {})["market_url"] = k_url
    else:
        cfg.pop("kalshi", None)


    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--races-dir",
        required=True,
        help="Directory containing base race YAML configs",
    )
    args = ap.parse_args()

    races_dir = Path(args.races_dir)
    if not races_dir.is_dir():
        raise SystemExit(f"{races_dir} is not a directory")

    # Support both .yml and .yaml
    race_files = sorted(list(races_dir.glob("*.yml")) + list(races_dir.glob("*.yaml")))
    if not race_files:
        print(f"[warn] no .yml or .yaml files found in {races_dir}")
        return

    for path in race_files:
        base_cfg = load_yaml(path)
        base_id = base_cfg.get("id")
        if not base_id:
            print(f"[skip] {path} has no id")
            continue

        if base_id.endswith(PRIMARY_SUFFIXES):
            # already a primary config
            continue

        raw_parties = base_cfg.get("candidate_parties") or {}
        candidate_parties = normalize_party_map(raw_parties)
        if not candidate_parties:
            print(f"[skip] {base_id}: no candidate_parties mapping")
            continue

        values = set(candidate_parties.values())
        print(f"[info] {base_id}: party values detected = {sorted(values)}")

        # Generate GOP primary config
        if "GOP" in values:
            gop_cfg = make_primary_config(base_cfg, "GOP")
            if gop_cfg:
                out_path = races_dir / f"{gop_cfg['id']}.yml"
                save_yaml(out_path, gop_cfg)
                print(f"[ok] wrote GOP primary config: {out_path}")

        # Generate DEM primary config
        if "DEM" in values:
            dem_cfg = make_primary_config(base_cfg, "DEM")
            if dem_cfg:
                out_path = races_dir / f"{dem_cfg['id']}.yml"
                save_yaml(out_path, dem_cfg)
                print(f"[ok] wrote DEM primary config: {out_path}")


if __name__ == "__main__":
    main()
