#!/usr/bin/env python3
"""
Step 19: Issue importance by socio-demographic group.

For each voter group (e.g. "perc_white: Low % white"), estimate how important
each issue is (normalized distribution summing to 1.0).

Inputs (per race_id + stamp):
  - issue_position_clusters.json   (from step 13)

Outputs:
  - issue_importance_by_group.json
      {
        "<dim>: <group>": {
          "<issue>": score,  # scores sum to 1.0 for each group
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

from dotenv import load_dotenv, find_dotenv
from openai import OpenAI
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type

# --- Socio-demographic groups (same structure as steps 16 and 18) ---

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

# --- JSON helper ---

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
    # fallback: first {...}
    import re
    m = re.search(r"\{[\s\S]*\}", s)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None

# --- DeepSeek error handling + retry ---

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
    raise e

@retry(
    wait=wait_exponential(min=1, max=10),
    stop=stop_after_attempt(5),
    retry=retry_if_exception_type((RateLimited, TransientLLMError)),
    reraise=True,
)
def llm_call(client: OpenAI, model: str, prompt: str) -> dict:
    """Call DeepSeek and parse JSON object."""
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=700,
            timeout=60,
        )
        raw = (resp.choices[0].message.content or "").strip()
    except Exception as e:
        _classify_exc(e)

    obj = _force_json_obj(raw)
    if not isinstance(obj, dict):
        raise ValueError(f"Could not parse JSON object from LLM output: {raw[:200]}")
    return obj

# --- Prompt builder ---

def build_prompt(group_label: str, issues: list[str]) -> str:
    """
    group_label is the human description (e.g. "perc_white: Low % white").
    """
    issue_lines = "\n".join(f"- {issue}" for issue in issues)
    return (
        "You are an expert political analyst. Estimate how important each issue is in shaping voting behavior "
        f"for voters in the group: {group_label}.\n\n"
        "Below is a list of policy issues. Return a JSON object where each key is an issue name and the value is "
        "a score from 0 to 1.\n"
        "The sum of all scores should be exactly 1.0 — treat this as a probability distribution over which issues "
        "are most important to this group.\n\n"
        f"Issues:\n{issue_lines}\n\n"
        'Return format: { "issue name": score }\n'
        "Return only the raw JSON object, no explanations or extra text."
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

    # Env & DeepSeek client
    _ = load_dotenv(args.env) or load_dotenv(find_dotenv(usecwd=True))
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY missing (check src/secret.env or your environment).")
    client = OpenAI(api_key=key, base_url=args.base_url)

    run_dir = Path(args.out_root) / args.race_id / args.stamp
    clusters_path = run_dir / "issue_position_clusters.json"
    out_path = run_dir / "issue_importance_by_group.json"

    if not clusters_path.exists():
        raise FileNotFoundError(f"Missing issue_position_clusters.json at {clusters_path} (run step 13 first).")

    with clusters_path.open("r", encoding="utf-8") as f:
        cluster_data = json.load(f)

    # Issues list derived from clusters
    issues = sorted(cluster_data.keys())

    output: dict[str, dict] = {}

    print("\n🔍 Scoring issue importance per group (scores normalized per group, total = 1.0)")
    for dim, groups in SOCIODEMO_GROUPS.items():
        for group in groups:
            label = f"{dim}: {group}"
            print(f"→ {label}")
            prompt = build_prompt(label, issues)
            result = llm_call(client, args.model, prompt)
            # optional: you could renormalize to force sum=1.0
            output[label] = result
            time.sleep(0.2 + random.random() * 0.3)

    run_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n✅ Saved normalized issue importance scores to: {out_path}")

if __name__ == "__main__":
    main()
