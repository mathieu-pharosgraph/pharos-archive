#!/usr/bin/env python3
"""
Run Google Trends updates for all races listed in scripts/races.txt.

- Uses fetch_google_trends.py with retry/backoff
- Updates CSV incrementally (append new dates only)
- Intended to run BEFORE the weekly pipeline (e.g., Monday morning)
"""

import subprocess, sys, os
from pathlib import Path
from _common import load_yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "src/new_race_pipes/configs/races"
RACES_TXT = REPO_ROOT / "scripts/races.txt"

FETCH_SCRIPT = REPO_ROOT / "src/new_race_pipes/tools/fetch_google_trends.py"


def run_trends_for_race(race_id: str):
    yaml_path = CONFIG_DIR / f"{race_id}.yaml"
    if not yaml_path.exists():
        print(f"❌ No YAML config for race {race_id} at {yaml_path}")
        return False

    cfg = load_yaml(yaml_path)
    cbg_data = cfg.get("cbg_data", {})
    trends_csv = cbg_data.get("google_trends_csv")

    if not trends_csv:
        print(f"⚠️ Race {race_id} has no google_trends_csv field; skipping.")
        return True

    trends_path = REPO_ROOT / trends_csv

    print("")
    print(f"=== Updating Google Trends for race_id={race_id} ===")
    print(f"CSV path: {trends_path}")
    print("")

    cmd = [
        sys.executable,
        str(FETCH_SCRIPT),
        "--config", str(CONFIG_DIR),
        "--race-id", race_id,
        "--out-csv", str(trends_path),
    ]

    try:
        subprocess.check_call(cmd)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Trends update failed for race {race_id}: {e}")
        return False


def main():
    if not RACES_TXT.exists():
        print(f"❌ races.txt not found at {RACES_TXT}", file=sys.stderr)
        sys.exit(2)

    race_ids = [
        line.strip()
        for line in RACES_TXT.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]

    print("Races to update:", race_ids)

    all_ok = True
    for rid in race_ids:
        ok = run_trends_for_race(rid)
        all_ok = all_ok and ok

    if not all_ok:
        print("\n❌ Some Trends updates failed. See messages above.")
        sys.exit(1)

    print("\n✅ All Google Trends updates completed successfully.")
    print("Now safe to run full weekly pipeline.")


if __name__ == "__main__":
    main()
