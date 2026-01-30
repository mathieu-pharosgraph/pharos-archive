#!/usr/bin/env python3
import json, argparse
from pathlib import Path
from collections import defaultdict

PRIORITY = ["framing","moral","voter_pov","contrastive","salience"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    args = ap.parse_args()

    base = Path(args.out_root)/args.race_id/args.stamp
    inp  = base/"responses.jsonl"
    outp = base/"candidate_issue_responses_by_topic.json"

    nested = defaultdict(lambda: defaultdict(dict))
    with inp.open("r") as f:
        for line in f:
            entry = json.loads(line)
            if entry.get("prompt_type") == "top_issues":
                continue
            cand = entry.get("candidate"); issue = entry.get("issue")
            ptype = entry.get("prompt_type"); resp = (entry.get("response") or "").strip()
            if cand and issue and resp:
                nested[cand][issue][ptype] = resp

    final = {}
    for cand, issues in nested.items():
        final[cand] = {}
        for issue, rs in issues.items():
            for p in PRIORITY:
                if p in rs:
                    final[cand][issue] = rs[p]; break

    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"✅ Saved → {outp}")

if __name__ == "__main__":
    main()
