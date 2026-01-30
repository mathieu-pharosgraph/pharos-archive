#!/usr/bin/env python3
"""
Step 31: Flatten key pipeline outputs into Parquet tables for Athena.

For each race_id + stamp, this script reads JSON / JSONL / CSV artifacts
from out/new_race_pipes/<race_id>/<stamp>/ and writes flat Parquet tables:

  - block_issue_alignment_flat.parquet
  - candidate_position_scores_flat.parquet (if not already there)
  - opposition_attack_lines_flat.parquet
  - candidate_moral_foundation_flat.parquet
  - candidate_moral_salience_by_group.parquet
  - structured_insights.parquet
  - framing_narratives_enriched.parquet
  - candidate_issue_responses_by_topic.parquet
  - candidate_profile_summaries.parquet
"""

import argparse
import ast
import json
from pathlib import Path

import pandas as pd


def flatten_block_issue_alignment(run_dir: Path):
    src = run_dir / "block_issue_alignment.json"
    out = run_dir / "block_issue_alignment_flat.parquet"
    if not src.exists():
        print(f"⚠️ block_issue_alignment.json not found at {src}")
        return

    with src.open("r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for row in data:
        county = row.get("county")
        precinct = str(row.get("precinct", "")).zfill(12)
        sal_dict = row.get("issue_salience", {}) or {}
        pos_dict = row.get("issue_position_support", {}) or {}

        # sort issues by salience descending
        sorted_issues = sorted(sal_dict.items(), key=lambda x: x[1], reverse=True)
        for rank, (issue, sal_score) in enumerate(sorted_issues, 1):
            positions = pos_dict.get(issue, {}) or {}
            if not positions:
                rows.append({
                    "county": county,
                    "precinct": precinct,
                    "issue": issue,
                    "salience": sal_score,
                    "salience_rank": rank,
                    "cluster_label": None,
                    "cluster_support": None,
                })
            else:
                for cluster_label, cluster_support in positions.items():
                    rows.append({
                        "county": county,
                        "precinct": precinct,
                        "issue": issue,
                        "salience": sal_score,
                        "salience_rank": rank,
                        "cluster_label": cluster_label,
                        "cluster_support": cluster_support,
                    })

    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    print(f"✅ block_issue_alignment_flat.parquet rows: {len(df)} → {out}")


def ensure_candidate_scores_flat(run_dir: Path):
    """
    If candidate_position_scores_flat.parquet already exists, do nothing.
    Otherwise, attempt to flatten candidate_position_scores.json.
    """
    out = run_dir / "candidate_position_scores_flat.parquet"
    if out.exists():
        print(f"ℹ️ candidate_position_scores_flat.parquet already exists → {out}")
        return

    src_json = run_dir / "candidate_position_scores.json"
    if not src_json.exists():
        print(f"⚠️ candidate_position_scores.json not found at {src_json}")
        return

    with src_json.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    # handle either {"records":[...]} or {candidate: {issue: {cluster:score}}}
    if isinstance(payload, dict) and "records" in payload:
        df = pd.DataFrame(payload["records"])
        df.to_parquet(out, index=False)
        print(f"✅ candidate_position_scores_flat.parquet (from records) → {out}")
        return

    rows = []
    for candidate, issue_map in payload.items():
        if not isinstance(issue_map, dict):
            continue
        for issue, cluster_scores in (issue_map or {}).items():
            if not cluster_scores:
                rows.append({
                    "candidate": candidate,
                    "issue": issue,
                    "cluster_label": "_empty",
                    "position_score": None,
                })
            else:
                for cluster_label, score in cluster_scores.items():
                    rows.append({
                        "candidate": candidate,
                        "issue": issue,
                        "cluster_label": cluster_label,
                        "position_score": score,
                    })

    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    print(f"✅ candidate_position_scores_flat.parquet rows: {len(df)} → {out}")


def flatten_opposition_attack_lines(run_dir: Path):
    src = run_dir / "opposition_attack_lines.json"
    out = run_dir / "opposition_attack_lines_flat.parquet"
    if not src.exists():
        print(f"⚠️ opposition_attack_lines.json not found at {src}")
        return

    with src.open("r", encoding="utf-8") as f:
        raw_attacks = json.load(f)

    rows = []
    for row in raw_attacks:
        attacker = (row.get("attacker") or "").strip().lower()
        target = (row.get("target") or "").strip().lower()
        issue = (row.get("issue") or "").strip()
        response = row.get("response", "")
        attack_line = ""
        justification = ""

        if isinstance(response, str):
            # response often is a JSON-like string; try to parse
            try:
                parsed = ast.literal_eval(response)
            except Exception:
                parsed = None
            if isinstance(parsed, dict):
                attack_line = parsed.get("attack_line", "") or ""
                justification = parsed.get("justification", "") or ""
            else:
                attack_line = response
        elif isinstance(response, dict):
            attack_line = response.get("attack_line", "") or ""
            justification = response.get("justification", "") or ""

        rows.append({
            "attacker": attacker,
            "target": target,
            "issue": issue,
            "attack_line": attack_line,
            "justification": justification,
        })

    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    print(f"✅ opposition_attack_lines_flat.parquet rows: {len(df)} → {out}")


def flatten_moral_foundation_matrix(run_dir: Path):
    src = run_dir / "candidate_moral_foundation_matrix_by_group.json"
    out = run_dir / "candidate_moral_foundation_flat.parquet"
    if not src.exists():
        print(f"⚠️ candidate_moral_foundation_matrix_by_group.json not found at {src}")
        return

    with src.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    records = []
    for entry in raw:
        cand = entry.get("candidate")
        group = entry.get("group")
        scores = entry.get("scores") or {}
        if isinstance(scores, dict):
            for foundation, fdata in scores.items():
                if isinstance(fdata, dict):
                    records.append({
                        "candidate": cand,
                        "group": group,
                        "foundation": foundation,
                        "score": fdata.get("score", 0),
                        "justification": fdata.get("justification", ""),
                    })

    df = pd.DataFrame(records)
    df.to_parquet(out, index=False)
    print(f"✅ candidate_moral_foundation_flat.parquet rows: {len(df)} → {out}")


def csv_to_parquet_if_exists(run_dir: Path, name: str, out_name: str | None = None):
    src = run_dir / name
    if not src.exists():
        print(f"⚠️ {name} not found at {src}")
        return
    out = run_dir / (out_name or name.replace(".csv", ".parquet"))
    df = pd.read_csv(src)
    df.to_parquet(out, index=False)
    print(f"✅ Converted {src.name} → {out.name}")


def jsonl_to_parquet_if_exists(run_dir: Path, name: str, out_name: str | None = None):
    src = run_dir / name
    if not src.exists():
        print(f"⚠️ {name} not found at {src}")
        return
    out = run_dir / (out_name or name.replace(".jsonl", ".parquet"))
    df = pd.read_json(src, lines=True)
    df.to_parquet(out, index=False)
    print(f"✅ Converted {src.name} → {out.name}")


def json_to_parquet_if_exists(run_dir: Path, name: str, out_name: str | None = None):
    src = run_dir / name
    if not src.exists():
        print(f"⚠️ {name} not found at {src}")
        return
    out = run_dir / (out_name or name.replace(".json", ".parquet"))
    with src.open("r", encoding="utf-8") as f:
        data = json.load(f)
    df = pd.DataFrame(data if isinstance(data, list) else [data])
    df.to_parquet(out, index=False)
    print(f"✅ Converted {src.name} → {out.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    args = ap.parse_args()

    run_dir = Path(args.out_root) / args.race_id / args.stamp
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")
    print(f"📂 Flattening outputs in: {run_dir}")

    # 1) Block-level alignment flattened
    flatten_block_issue_alignment(run_dir)

    # 2) Candidate position scores flattened (if needed)
    ensure_candidate_scores_flat(run_dir)

    # 3) Opposition attack lines flattened
    flatten_opposition_attack_lines(run_dir)

    # 4) Moral foundation matrix flattened
    flatten_moral_foundation_matrix(run_dir)

    # 5) Moral salience CSV → parquet
    csv_to_parquet_if_exists(run_dir, "candidate_moral_salience_by_group.csv")

    # 6) structured and framing JSONL → parquet
    jsonl_to_parquet_if_exists(run_dir, "structured_insights.jsonl")
    jsonl_to_parquet_if_exists(run_dir, "framing_narratives_enriched.jsonl")

    # 7) candidate_issue_responses_by_topic.json → parquet
    json_to_parquet_if_exists(run_dir, "candidate_issue_responses_by_topic.json")

    # 8) candidate_profile_summaries.json → parquet
    json_to_parquet_if_exists(run_dir, "candidate_profile_summaries.json")

    print("✅ Flattening/export to Parquet complete.")


if __name__ == "__main__":
    main()
