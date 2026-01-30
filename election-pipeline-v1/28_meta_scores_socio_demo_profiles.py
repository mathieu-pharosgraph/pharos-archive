#!/usr/bin/env python3
"""
Step 27: Meta-scoring socio-demographic variables (importance weights).

This step takes the aggregated candidate × segment scores from Step 26:

  candidate_segment_scores_aggregated.json

and asks the LLM to assign an importance weight to each socio-demographic variable
for each candidate, based on how much variation and signal there is across its subgroups.

Inputs (per race_id + stamp):
  - candidate_segment_scores_aggregated.json
      {
        "Candidate A": {
          "median_income": {
            "Low income": -0.23,
            "Middle income": 0.05,
            "High income": 0.45,
            ...
          },
          "perc_latino": { ... },
          ...
        },
        "Candidate B": { ... },
        ...
      }

Output:
  - sociodemo_variable_weights.json
      [
        {
          "race_id": "...",
          "candidate": "...",
          "date": "YYYY-MM-DD",
          "weights": {
            "median_income": {"weight": 0.25, "justification": "..."},
            "perc_latino":  {"weight": 0.15, "justification": "..."},
            ...
          }
        },
        ...
      ]
"""

import argparse
import json
import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv, find_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential
from openai import OpenAI, OpenAIError


# ============================================================
# Setup
# ============================================================

client = None
MODEL = None



# ============================================================
# Helper: normalize weights to sum to 1.0
# ============================================================

def normalize_weights(raw_weights: dict) -> dict:
    """
    raw_weights is expected to be:
      {
        "median_income": {"weight": <float>, "justification": "..."},
        "perc_latino":   {"weight": <float>, "justification": "..."},
        ...
      }

    Returns a new dict with weights normalized to sum to 1.0.
    """
    weights = {}
    total = 0.0
    for v in raw_weights.values():
        try:
            total += float(v.get("weight", 0.0))
        except Exception:
            continue

    if total <= 0:
        # fallback: equal weights
        n = len(raw_weights)
        if n == 0:
            return {}
        eq = 1.0 / n
        for key, value in raw_weights.items():
            weights[key] = {
                "weight": round(eq, 6),
                "justification": value.get("justification", ""),
            }
        return weights

    if abs(total - 1.0) > 1e-3:
        print(f"⚠️  Normalizing variable weights (original sum = {total:.6f})")

    for key, value in raw_weights.items():
        try:
            w = float(value.get("weight", 0.0)) / total
        except Exception:
            w = 0.0
        weights[key] = {
            "weight": round(w, 6),
            "justification": value.get("justification", ""),
        }

    return weights


# ============================================================
# LLM call to assign variable importance for one candidate
# ============================================================

@retry(wait=wait_exponential(min=2, max=60), stop=stop_after_attempt(4), reraise=True)
def get_importance_weights(race_label: str, candidate: str, score_dict: dict):
    """
    score_dict: {variable -> {level -> score}}

    Returns:
      - dict of the form {var: {"weight": float, "justification": str}}, or
      - "SKIP" if insufficient data.
    """
    subgrouped_json = json.dumps(score_dict, indent=2)
    allowed_variables = sorted(score_dict.keys())
    if not allowed_variables:
        return "SKIP"

    allowed_list = "\n- " + "\n- ".join(allowed_variables)

    prompt = f"""
You are a senior political consultant working on the race: {race_label}.

Your task is to identify **which socio-demographic variables are most important**
in determining voter response to {candidate}'s campaign messaging and profile.

If the subgroup-level data is missing, flat (e.g., identical scores across all subgroups),
or insufficient to make distinctions, respond with:
"Insufficient data to assign meaningful variable weights."

Otherwise, proceed as follows:

For each variable, you are given normalized support estimates for its subgroups
(e.g., low / average / high). Variables with more variation between subgroups
and clear strategic targeting value should receive higher weights.

Variables available:
{allowed_list}

Here are the subgroup-level scores for {candidate}:
```json
{subgrouped_json}
```
Based on the variation across subgroups and their strategic value in campaign targeting,
assign an importance weight (0.0 to 1.0) to each variable.

Constraints:

Only use the variables listed above.

Weights must sum to exactly 1.0.

Provide a short justification (1–2 sentences) for each variable weight.

Return your answer as a raw JSON object (no markdown), e.g.:

{{
"median_income": {{ "weight": 0.25, "justification": "..." }},
"perc_latino": {{ "weight": 0.15, "justification": "..." }},
...
}}
"""
    
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            temperature=0.4,
            messages=[
                {"role": "system", "content": "Return only a JSON object or an insufficient-info string."},
                {"role": "user", "content": prompt},
            ],
        )
        content = (resp.choices[0].message.content or "").strip()
    except OpenAIError as e:
        raise RuntimeError(f"LLM call failed: {e}")

    # Short-circuit on insufficient data
    if content.lower().startswith("insufficient data"):
        return "SKIP"

    # Strip potential code fences
    if content.startswith("```json"):
        content = content.replace("```json", "").replace("```", "").strip()
    elif content.startswith("```"):
        content = content.replace("```", "").strip()

    # Try JSON parse directly
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    # Fallback: try to extract an object substring
    import re
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    if "insufficient" in content.lower():
        return "SKIP"

    # Last resort
    return "SKIP"

# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    ap.add_argument(
        "--config",
        default="src/new_race_pipes/configs/races",
        help="Race config file or directory (optional, for label).",
    )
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


    run_dir = Path(args.out_root) / args.race_id / args.stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    input_path = run_dir / "candidate_segment_scores_aggregated.json"
    output_path = run_dir / "sociodemo_variable_weights.json"

    if not input_path.exists():
        raise FileNotFoundError(f"Missing candidate_segment_scores_aggregated.json at {input_path}")

    # Try to get race label from config (nice to have)
    race_label = args.race_id
    try:
        cfg_path = Path(args.config)
        if cfg_path.is_dir():
            import yaml
            race_cfg = yaml.safe_load((cfg_path / f"{args.race_id}.yaml").read_text())
            race_label = race_cfg.get("label", args.race_id)
    except Exception:
        pass

    with input_path.open("r", encoding="utf-8") as f:
        candidate_scores = json.load(f)

    results = []
    today = str(date.today())

    for candidate, data in candidate_scores.items():
        print(f"\n🔍 Scoring variable importance for {candidate}")
        try:
            raw_weights = get_importance_weights(race_label, candidate, data)
            if raw_weights == "SKIP":
                print(f"  ⚠️ Skipped {candidate}: insufficient data.")
                results.append({
                    "race_id": args.race_id,
                    "candidate": candidate,
                    "date": today,
                    "weights": {},
                })
                continue

            weights = normalize_weights(raw_weights)
            results.append({
                "race_id": args.race_id,
                "candidate": candidate,
                "date": today,
                "weights": weights,
            })
            print(f"  ✅ Done: {candidate}")

        except Exception as e:
            print(f"  ❌ Error for {candidate}: {e}")
            results.append({
                "race_id": args.race_id,
                "candidate": candidate,
                "date": today,
                "weights": {},
                "error": str(e),
            })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n✅ Saved socio-demo variable weights → {output_path}")

if __name__ == "__main__":
    main()