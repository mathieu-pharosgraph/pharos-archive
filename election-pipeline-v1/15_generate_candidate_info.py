#!/usr/bin/env python3
import json, re, argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict

def clean_for_json(obj):
    if isinstance(obj, (set, tuple)): return list(obj)
    if isinstance(obj, dict): return {k: clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list): return [clean_for_json(x) for x in obj]
    return obj

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    args = ap.parse_args()

    base = Path(args.out_root)/args.race_id/args.stamp
    RESP_PATH       = base/"responses.jsonl"
    STRUCTURED_PATH = base/"structured_insights.jsonl"
    NARRATIVE_PATH  = base/"framing_narratives_enriched.jsonl"
    OUTPUT_PATH     = base/"candidate_profile_summaries.json"

    # Load top_issues (from responses.jsonl with prompt_type == "top_issues")
    top_issues = []
    with RESP_PATH.open() as f:
        for line in f:
            r = json.loads(line)
            if r.get("prompt_type") == "top_issues":
                top_issues.append(r)

    structured = [json.loads(l) for l in STRUCTURED_PATH.read_text().splitlines()]
    narrative  = []
    with NARRATIVE_PATH.open() as f:
        for line in f:
            try:
                rec = json.loads(line)
                if rec.get("prompt_type") == "framing":
                    narrative.append(rec)
            except Exception:
                pass

    # parse top issues
    top_issues_map = defaultdict(list)
    for r in top_issues:
        resp = r.get("response", "") or ""

        # 1) Old-style: numbered list
        matches = re.findall(r"\d+\.\s+(.*)", resp)
        cleaned = [m.strip() for m in matches if m.strip()]

        # 2) New-style: "- answer: ..."
        if not cleaned:
            m2 = re.search(r"answer:\s*(.*)", resp, re.IGNORECASE)
            if m2:
                ans = m2.group(1)
                pieces = [x.strip(" .") for x in re.split(r"[;,]", ans) if x.strip()]
                cleaned = pieces

        # Drop junk like 'NA' that shouldn't count as real issues
        cleaned = [
            m for m in cleaned
            if m and m.strip().lower() not in {"na", "n/a", "none", "unknown"}
        ]

        if cleaned:
            top_issues_map[r["candidate"]] = cleaned[:10]



    # parse structured JSON fields
    structured_map = defaultdict(lambda: defaultdict(list))
    for r in structured:
        candidate = r.get("candidate")
        ptype = r.get("prompt_type")
        payload = r.get("structured")
        try:
            parsed = payload if isinstance(payload, dict) else json.loads(str(payload).replace("```json","").replace("```","").strip())
            structured_map[candidate][ptype].append(parsed)
        except Exception:
            continue

    # narrative traits/themes/criticisms/archetypes/alignments
    narrative_map = defaultdict(lambda: defaultdict(list))
    for r in narrative:
        candidate = r.get("candidate")
        for field in ["traits","themes","criticisms","archetypes","alignments"]:
            if field in r and isinstance(r[field], list):
                narrative_map[candidate][field].extend(r[field])

    # build profiles
    profiles = []
    candidates = sorted(set(list(top_issues_map.keys()) + list(structured_map.keys()) + list(narrative_map.keys())))
    for cand in candidates:
        entry = {
            "race_id": args.race_id,
            "candidate": cand,
            "date": datetime.now().strftime("%Y-%m-%d"),
            "top_issues": top_issues_map.get(cand, []),
            "traits": narrative_map[cand].get("traits", []),
            "themes": narrative_map[cand].get("themes", []),
            "criticisms": narrative_map[cand].get("criticisms", []),
            "archetypes": narrative_map[cand].get("archetypes", []),
            "alignments": narrative_map[cand].get("alignments", []),
        }
        for ptype in ["voter_pov","moral","contrastive","salience"]:
            entry[ptype] = [clean_for_json(x) for x in structured_map[cand].get(ptype, [])]
        profiles.append(entry)

    OUTPUT_PATH.write_text(json.dumps(profiles, indent=2, ensure_ascii=False))
    print(f"✅ Saved {len(profiles)} candidate profiles → {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
