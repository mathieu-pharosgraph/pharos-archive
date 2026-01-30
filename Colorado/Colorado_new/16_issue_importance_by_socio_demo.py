import json
import time
import random
from pathlib import Path
from openai import OpenAI, OpenAIError
from dotenv import load_dotenv

# === Setup ===
load_dotenv()
client = OpenAI()

# === Paths ===
CLUSTERS_PATH = Path("outputs/issue_position_clusters_co.json")
OUTPUT_PATH = Path("outputs/issue_importance_by_group_co.json")

# === Socio-Demographic Groups ===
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
    "perc_broadband": ["Low broadband access", "Moderate access", "High broadband access"],
    "rent_as_perc_income": ["Low rent burden", "Moderate rent burden", "High rent burden"],
    "perc_vote_dem": ["Low Dem support", "Moderate Dem support", "High Dem support"],
    "urban_index": ["Rural", "Mixed", "Urban"],
    "perc_voter_turnout": ["Low turnout", "Moderate turnout", "High turnout"]
}

# === Load Issue List from Clusters ===
with Path("outputs/issue_position_clusters_co.json").open() as f:
    cluster_data = json.load(f)

ISSUES = list(cluster_data.keys())

# === Prompt ===
def build_prompt(group_label: str) -> str:
    return (
        f"You are an expert political analyst. Estimate how important each issue is in shaping voting behavior for voters described as: {group_label}.\n\n"
        f"Below is a list of policy issues. Return a JSON object where each key is an issue name and the value is a score from 0 to 1.\n"
        f"The sum of all scores should be exactly 1.0 — treat this as a probability distribution over which issues are most important to this group.\n\n"
        f"Issues:\n" + "\n".join(f"- {issue}" for issue in ISSUES) + "\n\n"
        f"Return format: {{ \"issue name\": score }}"
    )

# === Retryable GPT Call ===
def gpt_call(prompt: str, max_retries: int = 5):
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            return json.loads(response.choices[0].message.content.strip())
        except (OpenAIError, json.JSONDecodeError, KeyError) as e:
            wait = 2 ** attempt + random.uniform(0.5, 1.5)
            print(f"Retry {attempt+1} after error: {e}. Waiting {wait:.1f}s")
            time.sleep(wait)
    raise RuntimeError("Max retries exceeded for GPT call")

# === Main ===
output = {}

print("\n🔍 Scoring issue importance per group (normalized per group, total = 1.0)")
for dim, groups in SOCIODEMO_GROUPS.items():
    for group in groups:
        label = f"{dim}: {group}"
        print(f"→ {label}")
        prompt = build_prompt(group)
        result = gpt_call(prompt)
        output[label] = result

# === Save ===
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT_PATH.open("w") as f:
    json.dump(output, f, indent=2)

print(f"✅ Saved normalized issue importance scores to: {OUTPUT_PATH}")
