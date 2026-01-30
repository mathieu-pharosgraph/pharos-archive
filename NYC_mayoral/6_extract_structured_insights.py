import os
import json
import time
import re
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# === Setup ===
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

INPUT_PATH = "responses_gpt4_nyc.jsonl"
OUTPUT_PATH = "enriched_structured_insights_nyc.jsonl"

PROMPT_TEMPLATES = {
    "voter_pov": """
If the candidate's position is unclear or unknown, respond with:
{{
  "strengths": [],
  "concerns": [],
  "demographic_appeal": [],
  "issue_clarity": 0,
  "persuasiveness_score": 0.0
}}

Otherwise, analyze the following response from the perspective of how a swing voter might perceive the candidate. Return:
- strengths (bullet points)
- concerns (bullet points)
- demographic_appeal (groups likely to be receptive)
- issue_clarity (1–5 scale)
- persuasiveness_score (0–1)

Response:
{response}
""",
    "salience": """
If the response lacks meaningful content or is unknown, return:
{{
  "top_known_policies": [],
  "misconceptions": [],
  "media_visibility_score": 0.0
}}

Otherwise, analyze the following response to extract public awareness elements about the candidate's position. Return:
- top_known_policies (list)
- misconceptions (list)
- media_visibility_score (0–1)

Response:
{response}
""",
    "moral": """
If there are no moral or ethical cues in the response, return:
{{
  "moral_values": [],
  "moral_foundation_keywords": []
}}

Otherwise, extract moral and ethical cues from the following response. Return:
- moral_values (e.g., compassion, fairness, dignity, justice)
- moral_foundation_keywords (e.g., care, harm, fairness, cheating, loyalty, betrayal, authority, subversion, sanctity, degradation, liberty)

Response:
{response}
""",
    "contrastive": """
If the candidate’s stance is unknown or not discussed, return:
{{
  "aligned_with_party_on": [],
  "differs_from_party_on": [],
  "contrast_score": 0.0
}}

Otherwise, analyze the candidate's positioning within their party. Return:
- aligned_with_party_on (bullet points)
- differs_from_party_on (bullet points)
- contrast_score (0–1)

Response:
{response}
"""
}

def safe_parse_json(text):
    """Extract and parse a JSON object from LLM output."""
    try:
        # Strip markdown or preamble, extract first {...} block
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return None
        return json.loads(match.group(0))
    except Exception:
        return None

@retry(wait=wait_exponential(multiplier=1, min=4, max=60), stop=stop_after_attempt(5), retry=retry_if_exception_type(Exception), reraise=True)
def call_gpt(prompt):
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "Return only valid JSON. No markdown, no explanation."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3
    )
    return response.choices[0].message.content.strip()

# === Load input and completed ===
with open(INPUT_PATH) as f:
    prompts = [json.loads(line) for line in f]

done_keys = set()
if Path(OUTPUT_PATH).exists():
    with open(OUTPUT_PATH) as f:
        for line in f:
            parsed = json.loads(line)
            done_keys.add((parsed["candidate"], parsed.get("issue"), parsed["prompt_type"]))

# === Run enrichment ===
with open(OUTPUT_PATH, "a") as out_f:
    for r in prompts:
        key = (r["candidate"], r.get("issue"), r["prompt_type"])
        if r["prompt_type"] not in PROMPT_TEMPLATES or key in done_keys:
            continue

        try:
            prompt = PROMPT_TEMPLATES[r["prompt_type"]].format(response=r["response"])
            raw_output = call_gpt(prompt)
            parsed = safe_parse_json(raw_output)

            if not parsed:
                raise ValueError(f"Could not parse JSON for {r['prompt_type']}")

            r_out = {
                "candidate": r["candidate"],
                "issue": r.get("issue"),
                "prompt_type": r["prompt_type"],
                "structured": json.dumps(parsed),
                "response": r["response"],
                "timestamp": time.time()
            }
            out_f.write(json.dumps(r_out) + "\n")
            out_f.flush()
            print(f"✓ {r['candidate']} - {r['prompt_type']} - {r.get('issue')}")
            time.sleep(1.5)

        except Exception as e:
            print(f"⚠️ Final failure for {r['candidate']} on {r.get('issue')} ({r['prompt_type']}): {e}")
