#!/usr/bin/env python3
import json, csv, os, argparse
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    args = ap.parse_args()

    base = Path(args.out_root)/args.race_id/args.stamp
    inp_main = base/"analyzed_with_roles.jsonl"
    aff_dir  = base/"issue_topic_affinities"
    out_csv  = base/"looker_export.csv"

    fields = [
        "race_id","candidate","issue","prompt_type","model","provider",
        "matched_frames_lexical","matched_moral_foundations_lexical",
        "matched_frames_lexical_scores","matched_moral_foundations_lexical_scores",
        "matched_frames_semantic_scores","matched_moral_foundations_semantic_scores",
        "refined_role_label","refined_role_justification","response"
    ]

    # Load main
    records = []
    with inp_main.open() as f:
        for line in f:
            rec = json.loads(line)
            rec.setdefault("race_id", args.race_id)
            records.append(rec)

    # Load affinities
    affinity_map = {}
    if aff_dir.exists():
        for fname in os.listdir(aff_dir):
            if not fname.endswith("_affinities.jsonl"): 
                continue
            with (aff_dir/fname).open() as f:
                for line in f:
                    r = json.loads(line)
                    key = (r.get("candidate"), r.get("issue"), r.get("prompt_type"))
                    affinity_map[key] = r.get("issue_topic_affinities", {})

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields+["issue_topic_affinities"])
        writer.writeheader()
        for rec in records:
            row = {k: rec.get(k, "") for k in fields}
            # flatten list fields actually present (note: no separate *_semantic list in earlier steps)
            if isinstance(row.get("matched_frames_lexical"), list):
                row["matched_frames_lexical"] = ", ".join(row["matched_frames_lexical"])
            if isinstance(row.get("matched_moral_foundations_lexical"), list):
                row["matched_moral_foundations_lexical"] = ", ".join(row["matched_moral_foundations_lexical"])
            # dict fields → JSON
            for k in [
                "matched_frames_lexical_scores","matched_moral_foundations_lexical_scores",
                "matched_frames_semantic_scores","matched_moral_foundations_semantic_scores"
            ]:
                val = rec.get(k, {})
                row[k] = json.dumps(val, ensure_ascii=False) if isinstance(val, dict) else "{}"
            key = (rec.get("candidate"), rec.get("issue"), rec.get("prompt_type"))
            row["issue_topic_affinities"] = json.dumps(affinity_map.get(key, {}), ensure_ascii=False)
            writer.writerow(row)

    print(f"✅ Exported {len(records)} rows → {out_csv}")

if __name__ == "__main__":
    main()
