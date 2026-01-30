#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from _common import load_race_config  # not strictly needed but future-proof

def load_candidate_scores(run_dir: Path) -> pd.DataFrame:
    """
    Load candidate position scores from either:
      - candidate_position_scores_flat.parquet (preferred), or
      - candidate_position_scores.json (fallback).
    Returns a DataFrame with at least:
      candidate, issue, position_label, weighted_score (or position_score).
    """
    flat_pq = run_dir / "candidate_position_scores_flat.parquet"
    json_path = run_dir / "candidate_position_scores.json"

    if flat_pq.exists():
        df = pd.read_parquet(flat_pq)
    elif json_path.exists():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        # Step 14 saved {"race_id":..., "records":[...]} style payload
        records = payload.get("records") or payload
        df = pd.DataFrame(records)
    else:
        raise FileNotFoundError(
            f"Missing candidate position scores: expected {flat_pq} or {json_path}"
        )

    # Normalize columns
    if "position_label" not in df.columns:
        if "label" in df.columns:
            df = df.rename(columns={"label": "position_label"})
        else:
            raise ValueError("No 'position_label' (or 'label') column in candidate scores.")

    if "weighted_score" not in df.columns:
        if "position_score" in df.columns:
            df["weighted_score"] = df["position_score"]
        else:
            raise ValueError("No 'weighted_score' or 'position_score' in candidate scores.")

    # Make sure basic columns exist
    needed = {"candidate", "issue", "position_label", "weighted_score"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Candidate scores missing columns: {missing}")

    # Clean label strings
    df["position_label"] = df["position_label"].astype(str).str.strip()
    df["issue"] = df["issue"].astype(str).str.strip()
    df["candidate"] = df["candidate"].astype(str).str.strip()

    return df

def build_cluster_to_candidates(run_dir: Path) -> dict:
    """
    Build (issue, cluster_label) -> [(candidate, weight), ...]
    using candidate_position_scores_flat.parquet directly.

    We assume candidate_position_scores_flat.parquet has at least:
      - candidate
      - issue
      - cluster_label
      - weighted_score (or position_score)
    And for each (candidate, issue) we assign full weight to that candidate's
    top cluster_label (highest weighted_score).
    """
    # Prefer flat parquet; fall back to JSON if needed
    flat_pq = run_dir / "candidate_position_scores_flat.parquet"
    json_path = run_dir / "candidate_position_scores.json"

    if flat_pq.exists():
        df = pd.read_parquet(flat_pq)
    elif json_path.exists():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        df = pd.DataFrame(payload.get("records", payload))
    else:
        raise FileNotFoundError(
            f"Missing candidate position scores in {run_dir} "
            f"(expected candidate_position_scores_flat.parquet or candidate_position_scores.json)"
        )

    # Normalize columns
    if "cluster_label" not in df.columns:
        if "position_label" in df.columns:
            df = df.rename(columns={"position_label": "cluster_label"})
        else:
            raise ValueError("No 'cluster_label' or 'position_label' column in candidate position scores.")

    if "weighted_score" not in df.columns:
        if "position_score" in df.columns:
            df["weighted_score"] = df["position_score"]
        else:
            raise ValueError("No 'weighted_score' or 'position_score' column in candidate position scores.")

    df["candidate"] = df["candidate"].astype(str).str.strip()
    df["issue"] = df["issue"].astype(str).str.strip()
    df["cluster_label"] = df["cluster_label"].astype(str).str.strip()

    # Aggregate scores per candidate × issue × cluster_label
    grouped = (
        df.groupby(["candidate", "issue", "cluster_label"], as_index=False)["weighted_score"]
          .sum()
    )

    cluster_to_candidates = defaultdict(list)

    # For each (candidate, issue), pick the top cluster_label
    for (cand, issue), sub in grouped.groupby(["candidate", "issue"]):
        best = sub.sort_values("weighted_score", ascending=False).iloc[0]
        top_cluster = best["cluster_label"]
        top_score = float(best["weighted_score"])
        if top_score > 0:
            cluster_to_candidates[(issue, top_cluster)].append((cand, 1.0))

    if not cluster_to_candidates:
        print("⚠️ No candidate clusters found; check candidate_position_scores_flat.parquet.")
    return cluster_to_candidates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    ap.add_argument(
        "--config",
        default="src/new_race_pipes/configs/races",
        help="Race config file or directory (not strictly required for this step).",
    )
    args = ap.parse_args()

    run_dir = Path(args.out_root) / args.race_id / args.stamp
    alignment_path = run_dir / "block_issue_alignment.json"
    output_csv = run_dir / "candidate_issue_block_scores.csv"

    if not alignment_path.exists():
        raise FileNotFoundError(f"Missing block_issue_alignment.json at {alignment_path}")

    # Load alignment data (from Step 20)
    with alignment_path.open("r", encoding="utf-8") as f:
        block_data = json.load(f)

    # Build (issue, cluster_label) -> list of (candidate, weight)
    cluster_to_candidates = build_cluster_to_candidates(run_dir)

    records = []
    for row in block_data:
        precinct = row.get("precinct")
        county = row.get("county", "")

        salience_by_issue = row.get("issue_salience") or {}
        support_by_issue = row.get("issue_position_support") or {}

        for issue, salience in salience_by_issue.items():
            cluster_scores = support_by_issue.get(issue, {})

            for cluster_label, support in cluster_scores.items():
                key = (issue, cluster_label)
                if key not in cluster_to_candidates:
                    continue

                for candidate, weight in cluster_to_candidates[key]:
                    score = float(salience) * float(support) * float(weight)
                    records.append({
                        "precinct": precinct,
                        "county": county,
                        "issue": issue,
                        "candidate": candidate,
                        "score": round(score, 6),
                    })

    df_out = pd.DataFrame(records)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(output_csv, index=False)
    print(f"✅ Saved alignment-based scores (top cluster only) → {output_csv} (rows={len(df_out)})")

if __name__ == "__main__":
    main()
