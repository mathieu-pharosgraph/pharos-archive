import os
import json
import time
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

PROMPT_TEMPLATES = {
    "voter_pov": """
Analyze the following response from the perspective of how a swing voter might perceive the candidate. Return:
- strengths (bullet points)
- concerns (bullet points)
- demographic_appeal (groups likely to be receptive)
- issue_clarity (1–5 scale)
- persuasiveness_score (0–1)

Response:
{response}
""",
    "salience": """
Analyze the following response to extract public awareness elements about the candidate's position. Return:
- top_known_policies (list)
- misconceptions (list)
- media_visibility_score (0–1)

Response:
{response}
""",
    "moral": """
Extract moral and ethical cues from the following response. Return:
- moral_values (e.g., compassion, fairness, dignity, justice)
- moral_foundation_keywords (e.g., care, harm, fairness, cheating, loyalty, betrayal, authority, subversion, sanctity, degradation, liberty)

Response:
{response}
""",
    "contrastive": """
Analyze the candidate's positioning within their party. Return:
- aligned_with_party_on (bullet points)
- differs_from_party_on (bullet points)
- contrast_score (0–1)

Response:
{response}
"""
}

INPUT_PATH = "responses_gpt4_colorado.jsonl"
OUTPUT_PATH = "enriched_structured_insights.jsonl"

with open(INPUT_PATH) as f:
    prompts = [json.loads(line) for line in f]

# Track already-completed records
done_keys = set()
if Path(OUTPUT_PATH).exists():
    with open(OUTPUT_PATH) as f:
        for line in f:
            parsed = json.loads(line)
            done_keys.add((parsed["candidate"], parsed.get("issue"), parsed["prompt_type"]))

@retry(
    wait=wait_exponential(multiplier=1, min=4, max=60),
    stop=stop_after_attempt(5),
    retry=retry_if_exception_type(Exception),
    reraise=True
)
def call_gpt(prompt):
    completion = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "Return only structured JSON based on the response analysis."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3
    )
    return completion.choices[0].message.content.strip()

with open(OUTPUT_PATH, "a") as out_f:
    for r in prompts:
        key = (r["candidate"], r.get("issue"), r["prompt_type"])
        if r["prompt_type"] not in PROMPT_TEMPLATES or key in done_keys:
            continue

        try:
            prompt = PROMPT_TEMPLATES[r["prompt_type"]].format(response=r["response"])
            structured = call_gpt(prompt)

            r_out = {
                "candidate": r["candidate"],
                "issue": r.get("issue"),
                "prompt_type": r["prompt_type"],
                "structured": structured,
                "response": r["response"],
                "timestamp": time.time()
            }
            out_f.write(json.dumps(r_out) + "\n")
            out_f.flush()
            print(f"✓ {r['candidate']} - {r['prompt_type']} - {r.get('issue')}")
            time.sleep(1.5)  # add slight delay between calls to be safe
        except Exception as e:
            print(f"⚠️ Final failure for {r['candidate']} on {r.get('issue')} ({r['prompt_type']}): {e}")
