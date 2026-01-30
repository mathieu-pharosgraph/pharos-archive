#!/usr/bin/env python3
"""
Step 23: Opposition Research Analysis

This step performs:
  1) Contradiction analysis across issues for each candidate
  2) Moral inconsistency analysis (care/fairness/authority/loyalty/etc.)
  3) Cross-candidate attack line generation, based on cluster differences

Inputs (per race_id + stamp):
  - candidate_issue_responses_by_topic.json      (Step 11)
  - candidate_position_scores_flat.parquet/json  (Step 14)
  - issue_position_clusters.json                 (Step 13)

Outputs:
  - opposition_contradictions.json
  - opposition_moral_inconsistencies.json
  - opposition_attack_lines.json
"""

import argparse
import json
import os
import time
import random
from itertools import product
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv, find_dotenv
from openai import OpenAI, OpenAIError

from _common import load_race_config


# ========================== HELPERS ==========================

def llm_call(client, model, prompt: str, max_retries: int = 5) -> str:
    """
    Wrapper for DeepSeek (or OpenAI-like) chat completion with retries.
    """
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            return (response.choices[0].message.content or "").strip()

        except (OpenAIError, Exception) as e:
            wait = 2 ** attempt + random.uniform(0.5, 1.5)
            print(f"Retry {attempt+1} after error: {e}. Waiting {wait:.1f}s")
            time.sleep(wait)

    raise RuntimeError("Max retries exceeded for LLM call")


def has_valid_issues(issues_dict):
    combined = " ".join(str(v).strip().lower() for v in issues_dict.values())
    return not all(token in combined for token in ["na", "unknown", "", "none", "null"])


def load_candidate_position_scores(run_dir: Path) -> pd.DataFrame:
    """
    Loads either:
      - candidate_position_scores_flat.parquet (preferred),
      - or candidate_position_scores.json.
    """
    pq = run_dir / "candidate_position_scores_flat.parquet"
    js = run_dir / "candidate_position_scores.json"

    if pq.exists():
        df = pd.read_parquet(pq)
    elif js.exists():
        payload = json.loads(js.read_text())
        df = pd.DataFrame(payload.get("records", payload))
    else:
        raise FileNotFoundError(f"Missing candidate position scores in {run_dir}")

    if "position_label" not in df.columns and "label" in df.columns:
        df = df.rename(columns={"label": "position_label"})

    if "weighted_score" not in df.columns:
        if "position_score" in df.columns:
            df["weighted_score"] = df["position_score"]
        else:
            raise RuntimeError(
                "Candidate position scores missing both weighted_score and position_score."
            )

    return df


# ========================== MAIN ==========================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="src/new_race_pipes/configs/races")
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--env", default="src/secret.env",
                    help="Path to .env file holding DEEPSEEK_API_KEY")
    ap.add_argument("--model", default="deepseek-chat",
                    help="DeepSeek model name")
    ap.add_argument("--base-url", default="https://api.deepseek.com",
                    help="Base URL for DeepSeek-compatible endpoint")
    args = ap.parse_args()

    # Configure DeepSeek client
    _ = load_dotenv(args.env) or load_dotenv(find_dotenv(usecwd=True))
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY missing.")
    client = OpenAI(api_key=key, base_url=args.base_url)

    race = load_race_config(args.config, args.race_id)
    run_dir = Path(args.out_root) / args.race_id / args.stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    # Input files
    responses_path = run_dir / "candidate_issue_responses_by_topic.json"
    clusters_path = run_dir / "candidate_position_scores_flat.parquet"
    fallback_clusters_json = run_dir / "candidate_position_scores.json"
    issue_clusters_path = run_dir / "issue_position_clusters.json"

    # Output files
    out_contra = run_dir / "opposition_contradictions.json"
    out_morals = run_dir / "opposition_moral_inconsistencies.json"
    out_attacks = run_dir / "opposition_attack_lines.json"

    if not responses_path.exists():
        raise FileNotFoundError(f"Missing candidate_issue_responses_by_topic.json at {responses_path}")
    if not issue_clusters_path.exists():
        raise FileNotFoundError(f"Missing issue_position_clusters.json at {issue_clusters_path}")

    # Load candidate issue responses
    issue_responses = json.loads(responses_path.read_text(encoding="utf-8"))

    # Load candidate cluster scores
    if clusters_path.exists():
        cand_scores_df = pd.read_parquet(clusters_path)
    elif fallback_clusters_json.exists():
        payload = json.loads(fallback_clusters_json.read_text(encoding="utf-8"))
        cand_scores_df = pd.DataFrame(payload.get("records", payload))
    else:
        raise FileNotFoundError("Missing candidate position score data (Step 14).")
    # Ensure we have a cluster_label column
    if "cluster_label" not in cand_scores_df.columns:
        if "position_label" in cand_scores_df.columns:
            cand_scores_df = cand_scores_df.rename(columns={"position_label": "cluster_label"})
        else:
            raise RuntimeError(
                "Expected either 'cluster_label' or 'position_label' in candidate position scores."
            )

    # Load issue clusters
    issue_clusters = json.loads(issue_clusters_path.read_text(encoding="utf-8"))

    # ============================================
    # 1. CONTRADICTION ANALYSIS
    # ============================================

    contradictions = {}
    print("\n=== CONTRADICTION ANALYSIS ===")

    for candidate, issues in issue_responses.items():
        if not has_valid_issues(issues):
            continue

        prompt = (
            "You are an expert political analyst. "
            "Analyze the following candidate's stances across issues. "
            "Identify internal contradictions or tensions. "
            "Even with moderate or vague responses, infer plausible inconsistencies. "
            "Return a *list* of contradictions or an empty list if none.\n\n"
            "Responses:\n" +
            "\n\n".join(f"{k}: {v}" for k, v in issues.items())
        )

        contradictions[candidate] = llm_call(client, args.model, prompt)

    out_contra.write_text(json.dumps(contradictions, indent=2), encoding="utf-8")

    # ============================================
    # 2. MORAL INCONSISTENCY ANALYSIS
    # ============================================

    morals = {}
    print("\n=== MORAL INCONSISTENCIES ===")

    for candidate, issues in issue_responses.items():
        if not has_valid_issues(issues):
            continue

        prompt = (
            "Analyze the candidate's issue stances for inconsistencies in moral foundations "
            "(care/harm, fairness/cheating, loyalty/betrayal, authority/subversion, sanctity/degradation). "
            "Identify any conflicting value applications across issues. "
            "Return a list of inconsistencies or an empty list.\n\n"
            "Responses:\n" +
            "\n\n".join(f"{k}: {v}" for k, v in issues.items())
        )

        morals[candidate] = llm_call(client, args.model, prompt)

    out_morals.write_text(json.dumps(morals, indent=2), encoding="utf-8")

    # ============================================
    # 3. CROSS-CANDIDATE ATTACK LINES
    # ============================================

    print("\n=== CROSS-CANDIDATE ATTACK LINES ===")

    # Construct (issue, cluster_label) → summary lookup
    cluster_summaries = {}
    for issue, clusters in issue_clusters.items():
        for entry in clusters:
            lab = entry["cluster_label"]
            summary = entry.get("cluster_summary", "")
            cluster_summaries[(issue, lab)] = summary

    # Build candidate → issue → {cluster_label: score}
    cand_clusters = {}
    for c, g in cand_scores_df.groupby("candidate"):
        cg = {}
        for (issue, pos), sub in g.groupby(["issue", "cluster_label"], dropna=False):
            if pd.isna(pos):
                continue
            s = sub["weighted_score"].sum()
            cg.setdefault(issue, {})[pos] = float(s)
        cand_clusters[c] = cg

    # Generate A -> B attack lines
    attack_lines = []

    candidates = list(issue_responses.keys())

    for a, b in product(candidates, candidates):
        if a == b:
            continue

        a_map = cand_clusters.get(a, {})
        b_map = cand_clusters.get(b, {})

        shared_issues = set(a_map.keys()) & set(b_map.keys())

        for issue in shared_issues:
            a_clusters = a_map[issue]
            b_clusters = b_map[issue]

            if not a_clusters or not b_clusters:
                continue

            # Select top cluster
            top_a = max(a_clusters, key=a_clusters.get)
            top_b = max(b_clusters, key=b_clusters.get)

            if top_a == top_b:
                continue

            summary_a = cluster_summaries.get((issue, top_a), "")
            summary_b = cluster_summaries.get((issue, top_b), "")

            prompt = (
                f"Two candidates ({a} and {b}) are competing in the election.\n\n"
                f"Issue: {issue}\n\n"
                f"{a}'s stance: {top_a}\nSummary: {summary_a}\n\n"
                f"{b}'s stance: {top_b}\nSummary: {summary_b}\n\n"
                f"Write a short, punchy, effective attack line that {a} could use against {b}.\n"
                f"It must be accurate and must NOT contradict {a}'s own stance.\n\n"
                f"Return a JSON object:\n"
                f"{{ 'attack_line': '...', 'justification': '...' }}"
            )

            result = llm_call(client, args.model, prompt)
            attack_lines.append({
                "attacker": a,
                "target": b,
                "issue": issue,
                "attacker_cluster": top_a,
                "target_cluster": top_b,
                "response": result,
            })

    out_attacks.write_text(json.dumps(attack_lines, indent=2), encoding="utf-8")

    print("✅ Saved contradictions, moral inconsistencies, and attack lines.")


if __name__ == "__main__":
    main()
