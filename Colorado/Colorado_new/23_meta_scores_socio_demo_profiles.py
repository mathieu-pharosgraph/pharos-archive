import json
import os
from datetime import date
from pathlib import Path
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# === Config ===
INPUT_PATH = "candidate_segment_scores_aggregated_co.json"
OUTPUT_PATH = "sociodemo_variable_weights_co.json"
MODEL = "gpt-4o"

def normalize_weights(raw_weights):
    weights = {}
    total = sum(v["weight"] for v in raw_weights.values())

    if abs(total - 1.0) > 0.001:
        print(f"⚠️  Normalizing weights (original sum = {total:.6f})")

    for key, value in raw_weights.items():
        normalized_weight = value["weight"] / total
        weights[key] = {
            "weight": round(normalized_weight, 6),
            "justification": value.get("justification", "")
        }
    return weights


@retry(wait=wait_exponential(min=2, max=60), stop=stop_after_attempt(4))
def get_importance_weights(candidate, score_dict):
    subgrouped_json = json.dumps(score_dict, indent=2)
    allowed_variables = sorted(score_dict.keys())
    allowed_list = "\n- " + "\n- ".join(allowed_variables)

    prompt = f"""
You are a senior political consultant working on the 2026 Colorado Gubernatorial election.

Your task is to identify **which socio-demographic variables are most important** in determining voter response to {candidate}'s campaign messaging and profile.

If the subgroup-level data is missing, flat (e.g., identical scores across all subgroups), or insufficient to make distinctions, respond with:
"Insufficient data to assign meaningful variable weights."

Otherwise, proceed as follows:

For each variable, you are given support estimates for three subgroups (e.g., low, average, high):

{allowed_list}

Here are the subgroup-level scores for {candidate}:
```json
{subgrouped_json}
Based on the variation across subgroups and their strategic value in campaign targeting, assign an importance weight (0 to 1) to each variable.

Only use the variables listed above. Weights must sum to exactly 1.0.

Return your answer as a raw JSON object (no markdown):
{{
"median_income": {{ "weight": ..., "justification": "..." }},
...
}}
"""
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0.4,
        messages=[
            {"role": "system", "content": "Return only the raw JSON object. No markdown."},
            {"role": "user", "content": prompt}
        ]
    )

    content = response.choices[0].message.content.strip()
    if content.lower().startswith("insufficient data"):
        return "SKIP"

    if content.startswith("```json"):
        content = content.replace("```json", "").replace("```", "").strip()

    return json.loads(content)

# === Load Input ===
with open(INPUT_PATH) as f:
    scores = json.load(f)

results = []
today = str(date.today())

# Group by candidate and take the first entry per candidate
from collections import defaultdict

from collections import defaultdict

# Build: {candidate: {sociodemo_variable: avg_score}}
candidate_scores = scores


for candidate, data in candidate_scores.items():
    print(f"\n🔍 Scoring importance for {candidate}")

    try:
        raw_weights = get_importance_weights(candidate, data)

        if raw_weights == "SKIP":
            print(f"  ⚠️ Skipped {candidate} due to insufficient data.")
            results.append({
                "candidate": candidate,
                "date": today,
                "weights": {}
            })
            continue  # skip normalization

        weights = normalize_weights(raw_weights)

        results.append({
            "candidate": candidate,
            "date": today,
            "weights": weights
        })
        print(f"  ✅ Done: {candidate}")
    except Exception as e:
        print(f"  ❌ Error for {candidate}: {e}")



# === Save Output ===
Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
with open(OUTPUT_PATH, "w") as f:
    json.dump(results, f, indent=2)

print(f"\n✅ Saved to {OUTPUT_PATH}")
