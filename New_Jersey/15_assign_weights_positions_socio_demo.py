import json
import pandas as pd
import time
import random
from pathlib import Path
from openai import OpenAI, OpenAIError
from dotenv import load_dotenv

# === Setup ===
load_dotenv()
client = OpenAI()

# === Paths ===
CLUSTERS_PATH = Path("outputs/issue_position_clusters_nj.json")
OUTPUT_PATH = Path("outputs/precinct_issue_position_scores_nj.json")
WEIGHT_PATH = Path("outputs/issue_variable_importance_weights_nj.json")

# === Issues and Groups ===
ISSUES = [
    "Immigration",
    "Inflation and Economy",
    "Property taxes",
    "Crime, policing and public safety",
    "Government transparency and accountability",
    "Climate and Energy",
    "Abortion and Reproductive Rights",
    "Education",
    "Foreign Policy",
    "Gun Rights and Gun Control",
    "Health Care",
    "AI and Technology Regulation",
    "Housing",
    "Affordability and cost of living",
    "Infrastructure",
    "Mental health",
    "Democracy",
    "Student debt"
]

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
    "perc_employed": ["Low employment", "Moderate employment", "High emplyoment"],
    "perc_owner_occupied": ["Low ownership", "Moderate ownership", "High ownership"],
    "household_size": ["Small households", "Average households", "Large households"],
    "perc_broadband": ["Low broadband access", "Moderate access", "High broadband access"],
    "rent_as_perc_income": ["Low rent burden", "Moderate rent burden", "High rent burden"],
    "perc_vote_dem": ["Low Dem support", "Moderate Dem support", "High Dem support"],
    "urban_index": ["Rural", "Mixed", "Urban"],
    "perc_voter_turnout": ["Low turnout", "Moderate turnout", "High turnout"]
}

# === Load Issue Clusters ===
with CLUSTERS_PATH.open() as f:
    issue_clusters = json.load(f)

# === LLM Prompts ===
def build_group_scoring_prompt(issue: str, cluster_label: str, cluster_summary: str) -> str:
    group_lines = [f"- {dim}: {', '.join(groups)}" for dim, groups in SOCIODEMO_GROUPS.items()]
    group_text = "\n".join(group_lines)
    return (
        f"You are an expert political analyst scoring how likely voters in each socio-demographic group "
        f"are to support a particular issue position.\n\n"
        f"Issue: {issue}\n"
        f"Stance cluster: {cluster_label}\n"
        f"Summary: {cluster_summary}\n\n"
        f"For each of the following 19 dimensions, there are 3 groups.\n"
        f"Assign a support score to each group such that the 3 scores for each dimension sum to 1.0.\n\n"
        f"Return a single flat JSON object using **double quotes only** for all keys and values.\n"
        f"The format should look like:\n"
        f'{{\n  "perc_white: Low % white": 0.33,\n  "perc_white: Average % white": 0.33,\n  "perc_white: High % white": 0.34,\n  ...\n}}\n\n'
        f"Only return the JSON object — no explanation or formatting.\n\n"
        f"Groups:\n{group_text}"
    )



def build_variable_importance_prompt(issue: str) -> str:
    return (
        f"For the issue '{issue}', assign an importance score between 0 and 1 to each of the following 19 socio-demographic or political variables.\n"
        f"The score should reflect how influential that variable is in shaping a voter's stance on this issue.\n\n"
        f"Return a single JSON object using **double quotes** around all keys and values.\n"
        f"The format should look like:\n"
        f'{{\n  "perc_white": 0.12,\n  "median_income": 0.18,\n  ...\n}}\n\n'
        f"Only return the JSON object — no explanation or extra text.\n\n"
        f"Variables:\n" + "\n".join(f"- {v}" for v in SOCIODEMO_GROUPS.keys())
    )


# === GPT-4 call with retry ===
def gpt_call(prompt: str, max_retries: int = 5):
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            return json.loads(response.choices[0].message.content.strip())
        except (OpenAIError, json.JSONDecodeError) as e:
            wait = 2 ** attempt + random.uniform(0.5, 1.5)
            print(f"Retry {attempt+1} after error: {e}. Waiting {wait:.1f}s")
            time.sleep(wait)
    raise RuntimeError("Max retries exceeded for GPT call")

# === Main Execution ===
results = {}
variable_weights = {}

for issue in ISSUES:
    if issue not in issue_clusters:
        continue
    print(f"\n🔍 Getting variable importance for: {issue}")
    importance_prompt = build_variable_importance_prompt(issue)
    variable_weights[issue] = gpt_call(importance_prompt)

    results[issue] = {}
    for cluster in issue_clusters[issue]:
        label = cluster["cluster_label"]
        summary = cluster["cluster_summary"]
        print(f"Scoring: {issue} / {label}")
        prompt = build_group_scoring_prompt(issue, label, summary)
        scores = gpt_call(prompt)
        results[issue][label] = scores

# === Save outputs ===
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT_PATH.open("w") as f:
    json.dump(results, f, indent=2)

with WEIGHT_PATH.open("w") as f:
    json.dump(variable_weights, f, indent=2)

print(f"✅ Saved group scores to {OUTPUT_PATH}")
print(f"✅ Saved variable importance weights to {WEIGHT_PATH}")
