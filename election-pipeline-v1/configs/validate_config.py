#!/usr/bin/env python3
import sys, yaml, textwrap
from pathlib import Path

def iter_races(config_path: Path):
    if config_path.is_dir():
        # directory of per-race YAMLs
        for fp in sorted(config_path.glob("*.yaml")):
            with fp.open("r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            rid = cfg.get("id") or fp.stem
            yield rid, cfg
    else:
        with config_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        races = cfg.get("races")
        if isinstance(races, list):
            # old multi-race format
            for r in races:
                yield r["id"], r
        else:
            # single-race YAML
            rid = cfg.get("id") or "UNKNOWN"
            yield rid, cfg

def main():
    p = Path("src/new_race_pipes/configs/races/co_2026_senate.yaml")
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])

    ok = True
    for rid, r in iter_races(p):
        issues = r.get("issues_20", []) or []
        hints  = r.get("issue_hints", {}) or {}
        missing = [i for i in issues if i not in hints]
        if missing:
            ok = False
            print(f"[{rid}] missing issue_hints for: {missing}")
        for k, v in hints.items():
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                ok = False
                print(f"[{rid}] issue_hints[{k}] must be list[str]")

    print("OK" if ok else "Fix the errors above.")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
