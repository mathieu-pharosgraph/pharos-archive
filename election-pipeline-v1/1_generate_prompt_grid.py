#!/usr/bin/env python3
import json, argparse
from itertools import product
from pathlib import Path
from _common import load_race_config, ensure_dir, now_stamp, write_jsonl, PROMPT_TEMPLATES, CANDIDATE_ONLY_TEMPLATES

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="src/new_race_pipes/configs/races.yaml")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--stamp", default=None)
    args = ap.parse_args()

    race = load_race_config(args.config, args.race_id)


    stamp = args.stamp or now_stamp()
    outdir = Path(args.out_root)/race["id"]/stamp
    ensure_dir(outdir)

    # use Step 0 selection if present
    sel_path = outdir/"selected_issues.json"
    if sel_path.exists():
        selected_issues = json.loads(sel_path.read_text()).get("top_issues") or race["issues_20"]
    else:
        selected_issues = race["issues_20"]

    grid = []
    context_prefix = (race["context"].rstrip() + " ").strip()

    for cand, issue in product(race["candidates"], selected_issues):
        for ptype, tmpl in PROMPT_TEMPLATES:
            prompt_text = context_prefix + tmpl.format(candidate=cand, issue=issue)
            grid.append({"race_id": race["id"], "candidate": cand, "issue": issue,
                         "prompt_type": ptype, "prompt": prompt_text})

    for cand in race["candidates"]:
        for ptype, tmpl in CANDIDATE_ONLY_TEMPLATES:
            prompt_text = context_prefix + tmpl.format(candidate=cand)
            grid.append({"race_id": race["id"], "candidate": cand, "issue": None,
                         "prompt_type": ptype, "prompt": prompt_text})

    write_jsonl(outdir/"prompt_grid.jsonl", grid)
    print(f"✓ {race['id']} → {len(grid)} prompts")
    print(outdir)

if __name__ == "__main__":
    main()
