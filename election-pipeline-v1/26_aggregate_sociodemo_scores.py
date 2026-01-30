#!/usr/bin/env python3
"""
Step 26: Aggregate socio-demographic scores by candidate and segment.

Inputs (per race_id + stamp):
  - sociodemo_scores_by_section.jsonl    (Step 25)
    Each line: {
      "race_id": ...,
      "candidate": ...,
      "section": ...,
      "date": ...,
      "weight": <float>,
      "scores": {
        "<variable>": {
          "<level>": {"score": 0-100, "justification": "..."},
          ...
        },
        ...
      }
    }

Output:
  - candidate_segment_scores_aggregated.json
    {
      "<candidate>": {
        "<variable>": {
          "<level>": <normalized_score>,
          ...
        },
        ...
      },
      ...
    }

Aggregation logic:
  1) Flatten all section-level scores into rows:
       (candidate, section, weight, variable, level, score)
  2) Apply section weight: weighted_score = score * weight
  3) For each (variable, level), normalize weighted_score across candidates:
       norm_score = (weighted_score - mean) / (std + 1e-6)
  4) Aggregate by (candidate, variable, level): mean(norm_score)
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    args = ap.parse_args()

    run_dir = Path(args.out_root) / args.race_id / args.stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    input_path = run_dir / "sociodemo_scores_by_section.jsonl"
    agg_output_path = run_dir / "candidate_segment_scores_aggregated.json"

    if not input_path.exists():
        raise FileNotFoundError(f"Missing sociodemo_scores_by_section.jsonl at {input_path}")

    # === Load raw section-level scores from JSONL ===
    section_scores = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                section_scores.append(json.loads(line))
            except Exception:
                continue

    flat_rows = []

    for entry in section_scores:
        candidate = entry.get("candidate")
        section = entry.get("section")
        weight = entry.get("weight", 1.0)
        scores = entry.get("scores")

        if not candidate or not section:
            continue
        if not isinstance(scores, dict):
            # e.g. "Insufficient information to score demographic perception."
            continue

        for variable, subgroups in scores.items():
            if not isinstance(subgroups, dict):
                continue
            for level, vals in subgroups.items():
                if isinstance(vals, dict) and "score" in vals:
                    try:
                        score_val = float(vals["score"])
                    except Exception:
                        continue
                    flat_rows.append({
                        "candidate": candidate,
                        "section": section,
                        "weight": float(weight),
                        "variable": variable,
                        "level": level,
                        "score": score_val,
                    })

    if not flat_rows:
        # nothing to aggregate; write empty JSON
        agg_output_path.parent.mkdir(parents=True, exist_ok=True)
        agg_output_path.write_text("{}", encoding="utf-8")
        print(f"⚠️ No valid sociodemo scores found; wrote empty dict to {agg_output_path}")
        return

    # === Convert to weighted long-form and normalize ===
    df = pd.DataFrame(flat_rows)

    # Apply section weight
    df["weighted_score"] = df["score"] * df["weight"]

    # Normalize within each (variable, level) across all candidates/sections
    df["norm_score"] = df.groupby(["variable", "level"])["weighted_score"].transform(
        lambda x: (x - x.mean()) / (x.std(ddof=0) + 1e-6)
    )

    # Compute final mean score per candidate/variable/level
    agg_df = (
        df.groupby(["candidate", "variable", "level"], as_index=False)["norm_score"]
          .mean()
    )

    # === Pivot to nested dict structure ===
    out = defaultdict(lambda: defaultdict(dict))
    for row in agg_df.to_dict("records"):
        cand = row["candidate"]
        var = row["variable"]
        lvl = row["level"]
        out[cand][var][lvl] = round(float(row["norm_score"]), 3)

    # === Save as JSON ===
    agg_output_path.parent.mkdir(parents=True, exist_ok=True)
    with agg_output_path.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"✅ Aggregated and normalized scores saved to {agg_output_path}")


if __name__ == "__main__":
    main()
