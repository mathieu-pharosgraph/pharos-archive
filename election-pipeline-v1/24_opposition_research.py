#!/usr/bin/env python3
"""
Step 24: Issue-level opposition research with local voter risk context.

For each candidate pair (A, B) and each shared issue, we:
  - Compare their responses on that issue
  - Ask the LLM to highlight differences, contradictions, and moral hypocrisy
  - Ask LLM to generate an A→B attack line (if content is substantive)
  - Attach a simple "voter_block_risks" summary based on precinct alignment scores

Inputs (per race_id + stamp):
  - candidate_issue_responses_by_topic.json               (Step 11)
  - precinct_candidate_scores_from_alignment_softmax.csv  (Step 22)
      (must contain: precinct, candidate, softmax_score, county or county_name)

Outputs:
  - opposition_research_analysis.jsonl
"""

import argparse
import json
import os
import time
import random
from typing import Dict
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv, find_dotenv
from openai import OpenAI, OpenAIError

from _common import load_race_config

# ========================== SETUP ==========================

client = None
MODEL = None


# ========================== HELPERS ==========================

def normalize_issue_text(text: str) -> str:
    return (text or "").strip().lower()


def has_substantive_text(text: str) -> bool:
    t = normalize_issue_text(text)
    if not t:
        return False
    # crude filter: treat obvious garbage as non-substantive
    return not all(tok in t for tok in ["na", "unknown", "no clear"])


def format_prompt(race_label: str,
                  cand_a: str,
                  cand_b: str,
                  issue: str,
                  res_a: str,
                  res_b: str) -> str:
    return (
        f"You are an expert political strategist analyzing a race: {race_label}.\n\n"
        f"Compare the following positions on the issue of {issue} from two candidates.\n"
        f"Candidate A: {cand_a}\n"
        f"{res_a.strip() or '[No substantive response available]'}\n\n"
        f"Candidate B: {cand_b}\n"
        f"{res_b.strip() or '[No substantive response available]'}\n\n"
        "If either response is empty, vague, or lacks substantive content "
        "(for example, only 'unknown' or 'NA'-style content), respond with:\n"
        "{'attack_line': '', 'justification': 'Insufficient information to "
        "formulate a valid attack line.'}\n\n"
        "Otherwise, do the following:\n"
        "1. Briefly summarize the key differences between A and B on this issue.\n"
        "2. Identify any contradictions or inconsistencies that hurt A.\n"
        "3. Identify any moral hypocrisy or value conflicts that could be highlighted.\n"
        f"4. Write a short, punchy attack line that {cand_b} could use against {cand_a}. "
        "The attack must not contradict B's own stance.\n\n"
        "Return only a single JSON object of the form:\n"
        "{'attack_line': '...', 'justification': '...'}"
    )


def safe_chat_completion(client: OpenAI, model: str, prompt: str, max_retries: int = 6) -> str:
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            return (resp.choices[0].message.content or "").strip()
        except OpenAIError as e:
            wait = 2 ** attempt + random.uniform(0.5, 1.5)
            print(f"Retry {attempt+1}/{max_retries} after error: {e}. Waiting {wait:.1f}s…")
            time.sleep(wait)
    raise RuntimeError("Max retries exceeded for LLM call.")


def get_voter_block_risks(precinct_scores: pd.DataFrame, candidate: str) -> str:
    """
    Simple heuristic: find counties where this candidate's alignment is weakest
    (softmax_score < 0.4), and list top 3 counties by frequency.
    """
    subset = precinct_scores[precinct_scores["candidate"] == candidate]
    if subset.empty:
        return "No voter block alignment risks detected."

    low_blocks = subset[subset["softmax_score"] < 0.4]
    if low_blocks.empty:
        return "Strong alignment across key voter blocks."

    counties = low_blocks["county_name"].dropna().value_counts().head(3).index.tolist()
    if not counties:
        return "Weak alignment detected, but county-level pattern is unclear."
    return f"{candidate} shows weak alignment with voter priorities in counties: {', '.join(counties)}."


def run_opposition_research(race_label: str,
                            issue_data: dict,
                            precinct_scores: pd.DataFrame,
                            cand_a: str,
                            cand_b: str,
                            issue: str) -> Dict:
    """
    Generate an attack line B → A on a shared issue.
    """
    responses_a = issue_data.get(cand_a, {}) or {}
    responses_b = issue_data.get(cand_b, {}) or {}

    res_a = responses_a.get(issue, "") or ""
    res_b = responses_b.get(issue, "") or ""

    if not has_substantive_text(res_a) or not has_substantive_text(res_b):
        return {
            "candidate_1": cand_a,
            "candidate_2": cand_b,
            "issue": issue,
            "analysis": "{'attack_line': '', 'justification': 'Insufficient information to formulate a valid attack line.'}",
            "voter_block_risks": get_voter_block_risks(precinct_scores, cand_a),
        }

    prompt = format_prompt(race_label, cand_a, cand_b, issue, res_a, res_b)
    output = safe_chat_completion(client, MODEL, prompt)
    voter_risk = get_voter_block_risks(precinct_scores, cand_a)

    return {
        "candidate_1": cand_a,
        "candidate_2": cand_b,
        "issue": issue,
        "analysis": output,
        "voter_block_risks": voter_risk,
    }


# ========================== MAIN ==========================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="src/new_race_pipes/configs/races")
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--env", default="src/secret.env",
                    help="Path to .env containing DEEPSEEK_API_KEY")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--base-url", default="https://api.deepseek.com")
    args = ap.parse_args()

    global client, MODEL
    load_dotenv(args.env) or load_dotenv(find_dotenv(usecwd=True))
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY missing.")
    client = OpenAI(api_key=key, base_url=args.base_url)
    MODEL = args.model


    race = load_race_config(args.config, args.race_id)
    race_label = race.get("label", args.race_id)

    run_dir = Path(args.out_root) / args.race_id / args.stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    # Inputs
    issue_path = run_dir / "candidate_issue_responses_by_topic.json"
    precinct_score_path = run_dir / "precinct_candidate_scores_from_alignment_softmax.csv"

    # Output
    out_path = run_dir / "opposition_research_analysis.jsonl"

    if not issue_path.exists():
        raise FileNotFoundError(f"Missing candidate_issue_responses_by_topic.json at {issue_path}")
    if not precinct_score_path.exists():
        raise FileNotFoundError(f"Missing precinct scores at {precinct_score_path}")

    issue_data = json.loads(issue_path.read_text())
    precinct_scores = pd.read_csv(precinct_score_path)

    # Ensure county_name exists
    if "county_name" not in precinct_scores.columns:
        if "county" in precinct_scores.columns:
            precinct_scores["county_name"] = precinct_scores["county"]
        else:
            precinct_scores["county_name"] = None

    candidates = list(issue_data.keys())
    results = []

    # Loop over unordered candidate pairs (A, B), A != B
    for i, cand1 in enumerate(candidates):
        for cand2 in candidates[i+1:]:
            shared_issues = set(issue_data.get(cand1, {}).keys()) & set(issue_data.get(cand2, {}).keys())
            for issue in shared_issues:
                res = run_opposition_research(
                    race_label=race_label,
                    issue_data=issue_data,
                    precinct_scores=precinct_scores,
                    cand_a=cand1,
                    cand_b=cand2,
                    issue=issue,
                )
                results.append(res)
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(res, ensure_ascii=False) + "\n")

    print(f"✅ Saved opposition research analysis → {out_path} (rows={len(results)})")


if __name__ == "__main__":
    main()
