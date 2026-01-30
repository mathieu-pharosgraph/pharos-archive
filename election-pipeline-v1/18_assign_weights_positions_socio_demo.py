#!/usr/bin/env python3
"""
Step 18: Assign socio-demographic group weights and variable importance
for each clustered issue position in a given race.

Inputs (per race_id + stamp):
  - issue_position_clusters.json   (from step 13)

Outputs:
  - issue_position_group_scores.json
      {
        "<issue>": {
          "<cluster_label>": {
            "<dim>: <group>": score,
            ...
          },
          ...
        },
        ...
      }

  - issue_variable_importance_weights.json
      {
        "<issue>": {
          "perc_white": 0.12,
          "median_income": 0.18,
          ...
        },
        ...
      }
"""

import argparse
import json
import os
import random
import time
from pathlib import Path
import re

from dotenv import load_dotenv, find_dotenv
from openai import OpenAI
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type

# --- global socio-demo groups (same structure as in 16_moral_foundations.py) ---

SOCIODEMO_GROUPS = {
    "perc_white": ["Low % white","Average % white","High % white"],
    "perc_latino": ["Low % Latino","Average % Latino","High % Latino"],
    "perc_black": ["Low % Black","Average % Black","High % Black"],
    "median_age": ["Young population","Middle-aged","Older population"],
    "perc_65_plus": ["Low % age 65+","Average % age 65+","High % age 65+"],
    "perc_bachelor_plus": ["Low education","Moderate education","High education"],
    "median_income": ["Low income","Middle income","High income"],
    "perc_ssi": ["Low reliance on SSI","Moderate reliance on SSI","High reliance on SSI"],
    "perc_snap": ["Low SNAP usage","Moderate SNAP usage","High SNAP usage"],
    "perc_married": ["Low % married","Average % married","High % married"],
    "perc_veteran": ["Few veterans","Moderate veteran presence","Many veterans"],
    "perc_employed": ["Low employment","Moderate employment","High employment"],
    "perc_owner_occupied": ["Low ownership","Moderate ownership","High ownership"],
    "household_size": ["Small households","Average households","Large households"],
    "perc_broadband": ["Low broadband access","Moderate access","High broadband access"],
    "rent_as_perc_income": ["Low rent burden","Moderate rent burden","High rent burden"],
    "perc_vote_dem": ["Low Dem support","Moderate Dem support","High Dem support"],
    "urban_index": ["Rural","Mixed","Urban"],
    "perc_voter_turnout": ["Low turnout","Moderate turnout","High turnout"],
}

# --- JSON parsing helper ---

def _force_json_obj(text: str) -> dict | None:
    """Try to parse a single JSON object from text."""
    if not text:
        return None
    s = text.strip()
    if s.startswith("{") and s.endswith("}"):
        try:
            return json.loads(s)
        except Exception:
            pass
    # fallback: first {...} block
    import re
    m = re.search(r"\{[\s\S]*\}", s)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None

# --- DeepSeek error classes & retry wrapper ---

class RateLimited(Exception): ...
class TransientLLMError(Exception): ...

def _classify_exc(e: Exception):
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    try:
        code = int(status) if status is not None else None
    except Exception:
        code = None
    if code == 429:
        raise RateLimited(str(e))
    if code is not None and 500 <= code < 600:
        raise TransientLLMError(str(e))
    # non-retryable → re-raise
    raise e

@retry(
    wait=wait_exponential(min=1, max=10),
    stop=stop_after_attempt(5),
    retry=retry_if_exception_type((RateLimited, TransientLLMError)),
    reraise=True,
)

def llm_call(client, model, prompt):
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    raw = (resp.choices[0].message.content or "").strip()

    # 1) Strip code fences if present
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?", "", raw.strip(), flags=re.IGNORECASE)
        raw = re.sub(r"```$", "", raw.strip())

    # 2) Try direct JSON parse
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # 3) Try to extract the first {...} block
    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    # 4) If we get here, the output is malformed; log and return empty dict
    print("⚠️ Could not parse JSON object from LLM output; skipping. Raw snippet:\n", raw[:200])
    return {}


# --- Prompt builders ---

def build_group_scoring_prompt(issue: str, cluster_label: str, cluster_summary: str) -> str:
    group_lines = [f"- {dim}: {', '.join(groups)}" for dim, groups in SOCIODEMO_GROUPS.items()]
    group_text = "\n".join(group_lines)
    return (
        "You are an expert political analyst scoring how likely voters in each socio-demographic group "
        "are to support a particular issue position.\n\n"
        f"Issue: {issue}\n"
        f"Stance cluster: {cluster_label}\n"
        f"Summary: {cluster_summary}\n\n"
        "For each of the following 19 dimensions, there are 3 groups.\n"
        "Assign a support score to each group such that the 3 scores for each dimension sum to 1.0.\n\n"
        "Return a single flat JSON object using double quotes only for all keys and values.\n"
        "The format should look like:\n"
        "{\n"
        '  "perc_white: Low % white": 0.33,\n'
        '  "perc_white: Average % white": 0.33,\n'
        '  "perc_white: High % white": 0.34,\n'
        "  ...\n"
        "}\n\n"
        "Only return the JSON object — no explanation or formatting.\n\n"
        f"Groups:\n{group_text}"
    )

def build_variable_importance_prompt(issue: str) -> str:
    return (
        f"For the issue '{issue}', assign an importance score between 0 and 1 to each "
        "of the following 19 socio-demographic or political variables.\n"
        "The score should reflect how influential that variable is in shaping a voter's stance on this issue.\n\n"
        "Return a single JSON object using double quotes around all keys and values.\n"
        "The format should look like:\n"
        "{\n"
        '  "perc_white": 0.12,\n'
        '  "median_income": 0.18,\n'
        "  ...\n"
        "}\n\n"
        "Only return the JSON object — no explanation or extra text.\n\n"
        "Variables:\n" + "\n".join(f"- {v}" for v in SOCIODEMO_GROUPS.keys())
    )

# --- main ---

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--env", default="src/secret.env")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument(
        "--base-url",
        default="https://api.deepseek.com",
        help="DeepSeek-compatible base URL.",
    )
    args = ap.parse_args()

    # env + DeepSeek client
    _ = load_dotenv(args.env) or load_dotenv(find_dotenv(usecwd=True))
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY missing (check src/secret.env or your environment).")
    client = OpenAI(api_key=key, base_url=args.base_url)

    run_dir = Path(args.out_root) / args.race_id / args.stamp
    clusters_path = run_dir / "issue_position_clusters.json"
    group_scores_path = run_dir / "issue_position_group_scores.json"
    weight_path = run_dir / "issue_variable_importance_weights.json"

    if not clusters_path.exists():
        raise FileNotFoundError(f"Missing clusters file: {clusters_path} (run step 13 first).")

    with clusters_path.open("r", encoding="utf-8") as f:
        issue_clusters = json.load(f)

    results: dict[str, dict] = {}
    variable_weights: dict[str, dict] = {}

    for issue, clusters in (issue_clusters or {}).items():
        if not clusters:
            continue

        print(f"\n🔍 Getting variable importance for: {issue}")
        importance_prompt = build_variable_importance_prompt(issue)
        var_obj = llm_call(client, args.model, importance_prompt)
        variable_weights[issue] = var_obj

        results[issue] = {}
        for cluster in clusters:
            label = cluster.get("cluster_label") or ""
            summary = cluster.get("cluster_summary") or ""
            if not label:
                continue
            print(f"  → Scoring: {issue} / {label}")
            prompt = build_group_scoring_prompt(issue, label, summary)
            score_obj = llm_call(client, args.model, prompt)
            if not score_obj:
                # skip this issue/cluster rather than crashing
                continue
            results[issue][label] = score_obj
            time.sleep(0.2 + random.random() * 0.3)

    run_dir.mkdir(parents=True, exist_ok=True)
    group_scores_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    weight_path.write_text(json.dumps(variable_weights, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n✅ Saved group scores → {group_scores_path}")
    print(f"✅ Saved variable importance weights → {weight_path}")

if __name__ == "__main__":
    main()
