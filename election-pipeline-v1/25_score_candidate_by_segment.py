#!/usr/bin/env python3
"""
Step 25: Score each candidate by socio-demographic segment.

This step uses:
  - candidate_profile_summaries.json      (Step 15)
  - SOCIODEMO_GROUPS (national-tercile schema)

For each candidate and each profile section, it asks the LLM to estimate
how favorably each socio-demographic segment is likely to perceive the candidate.

Output:
  - sociodemo_scores_by_section.jsonl  (one JSON object per line)
"""

import argparse
import json
import os
import re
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
# Socio-demographic schema (national-tercile + RUCC)
# ============================================================

SOCIODEMO_GROUPS = {
    "perc_white": ["Low % white", "Average % white", "High % white"],
    "perc_latino": ["Low % Latino", "Average % Latino", "High % Latino"],
    "perc_black": ["Low % Black", "Average % Black", "High % Black"],
    "median_age": ["Young population", "Middle-aged", "Older population"],
    "perc_65_plus": ["Low % age 65+", "Average % age 65+", "High % age 65+"],
    "perc_bachelor_plus": ["Low education", "Moderate education", "High education"],
    "median_income": ["Low income", "Middle income", "High income"],
    "perc_ssi": ["Low reliance on SSI", "Moderate reliance on SSI", "High reliance on SSI"],
    "perc_snap": ["Low SNAP usage", "Moderate SNAP usage", "High SNAP usage"],
    "perc_married": ["Low % married", "Average % married", "High % married"],
    "perc_veteran": ["Few veterans", "Moderate veteran presence", "Many veterans"],
    "perc_employed": ["Low employment", "Moderate employment", "High employment"],
    "perc_owner_occupied": ["Low ownership", "Moderate ownership", "High ownership"],
    "household_size": ["Small households", "Average households", "Large households"],
    "perc_broadband": ["Low broadband access", "Moderate broadband access", "High broadband access"],
    "rent_as_perc_income": ["Low rent burden", "Moderate rent burden", "High rent burden"],
    "perc_vote_dem": ["Low Dem support", "Moderate Dem support", "High Dem support"],
    "urban_index": ["Rural", "Mixed", "Urban"],
    "perc_voter_turnout": ["Low turnout", "Moderate turnout", "High turnout"],
}

SECTION_WEIGHTS = {
    "themes": 0.3,        # downweight vague sections
    "traits": 0.3,
    "top_issues": 1.0,
    "criticisms": 1.0,
    "archetypes": 1.0,
    "alignments": 1.0,
    "voter_pov": 1.0,
    "moral": 1.0,
    "contrastive": 1.0,
    "salience": 1.0,
}

# ============================================================
# LLM wrapper
# ============================================================

@retry(
    wait=wait_exponential(multiplier=2, min=4, max=60),
    stop=stop_after_attempt(5),
    reraise=True,
)
def score_section_with_llm(candidate: str, section: str, section_data):
    """
    Request DeepSeek to score a candidate on this section across all sociodemo segments.

    Returns either:
      - dict of the expected schema, or
      - "Insufficient information to score demographic perception."
    """
    content = json.dumps(section_data, indent=2)
    demographics = json.dumps(SOCIODEMO_GROUPS, indent=2)

    prompt = f"""
    You are a senior political strategist evaluating how different socio-demographic groups
    are likely to perceive the candidate **{candidate}** on the dimension: **{section}**.

    Section content:
    ```json
    {content}
    ```
    If the content is empty, vague, unknown, or lacks meaningful detail, respond with:
    "Insufficient information to score demographic perception."

    Otherwise, estimate how favorably each socio-demographic group is likely to perceive
    the candidate based on this information.

    Use this demographic schema:
    {demographics}

    Rules:

    Scores are from 0 to 100.

    If a candidate has clear appeal to particular groups, reflect this with divergent scores,
    not flat scores everywhere.

    Justifications should be 1–2 concise sentences per group.

    Return ONLY a single JSON object of the form:
    {{
    "perc_white": {{
    "Low % white": {{"score": 65, "justification": "..."}},
    "Average % white": {{...}},
    "High % white": {{...}}
    }},
    "perc_latino": {{ ... }},
    ...
    }}
    """

    try:
        resp = client.chat.completions.create(
            model=MODEL,
            temperature=0.4,
            messages=[
                {"role": "system", "content": "Return only the JSON object or an insufficient-info string."},
                {"role": "user", "content": prompt},
            ],
        )
        raw = (resp.choices[0].message.content or "").strip()
    except OpenAIError as e:
        raise RuntimeError(f"LLM call failed: {e}")

    # If response is a plain string and clearly insufficient
    if isinstance(raw, str) and "insufficient" in raw.lower():
        return "Insufficient information to score demographic perception."

    # Try JSON parse directly
    try:
        parsed = json.loads(raw)
        # If it's actually a string inside JSON
        if isinstance(parsed, str) and "insufficient" in parsed.lower():
            return "Insufficient information to score demographic perception."
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Try to extract JSON object from messy wrapper
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    # Final fallback
    if "insufficient" in raw.lower():
        return "Insufficient information to score demographic perception."

    return "Insufficient information to score demographic perception."

# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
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



    run_dir = Path(args.out_root) / args.race_id / args.stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    profiles_path = run_dir / "candidate_profile_summaries.json"
    output_path   = run_dir / "sociodemo_scores_by_section.jsonl"

    if not profiles_path.exists():
        raise FileNotFoundError(f"Missing candidate_profile_summaries.json at {profiles_path}")

    profiles = json.loads(profiles_path.read_text(encoding="utf-8"))
    results = []

    for entry in profiles:
        candidate = entry["candidate"]
        today = entry.get("date") or str(date.today())
        print(f"\n🔍 Scoring socio-demographic perception for: {candidate}")

        for section in [
            "top_issues", "traits", "themes", "criticisms", "archetypes", "alignments",
            "voter_pov", "moral", "contrastive", "salience",
        ]:
            sec_data = entry.get(section)
            if not sec_data:
                print(f"  ⚠️ Skipping empty section: {section}")
                continue

            try:
                scores = score_section_with_llm(candidate, section, sec_data)

                if isinstance(scores, str) and "insufficient" in scores.lower():
                    print(f"  ⚠️ {section}: Insufficient information")
                else:
                    print(f"  ✅ {section} scored")

                results.append({
                    "race_id": args.race_id,
                    "candidate": candidate,
                    "section": section,
                    "date": today,
                    "weight": SECTION_WEIGHTS.get(section, 1.0),
                    "scores": scores,
                })

            except Exception as e:
                print(f"  ❌ Error in {section} for {candidate}: {e}")

    # Save as JSONL for easier downstream processing
    with output_path.open("w", encoding="utf-8") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\n✅ All done. Saved socio-demo section scores → {output_path}")

if __name__ == "__main__":
    main()