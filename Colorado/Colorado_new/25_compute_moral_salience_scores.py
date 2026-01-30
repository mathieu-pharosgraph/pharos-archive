import os
import json
import time
import pandas as pd
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

# === Load API Key ===
load_dotenv()
client = OpenAI()

# === Config ===
PROFILE_PATH = "candidate_profile_summaries_co.json"
OUTPUT_PATH_JSON = "outputs/candidate_moral_foundation_matrix_by_group_co.json"
OUTPUT_PATH_CSV = "outputs/candidate_moral_salience_by_group_co.csv"
MODEL = "gpt-4o"

# === Moral Foundations ===
FOUNDATIONS = {
    "care": "Empathy, compassion, protecting the vulnerable, helping others",
    "harm": "Cruelty, neglect, indifference to suffering or vulnerable groups",
    "fairness": "Justice, equality, reciprocity, anti-corruption, proportionality",
    "cheating": "Dishonesty, corruption, violating fairness or rules",
    "loyalty": "Group belonging, allegiance to community or identity group",
    "betrayal": "Disloyalty, undermining one's group, self-interest over team",
    "authority": "Respect for institutions, tradition, rule of law, social order",
    "subversion": "Challenging or undermining authority, rebellion, disruption",
    "sanctity": "Purity, sacredness, moral elevation, moral boundaries",
    "degradation": "Desecration, immorality, moral decay, filthiness"
}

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

GROUP_VALUES = [v for values in SOCIODEMO_GROUPS.values() for v in values]

# === Retry logic ===
@retry(wait=wait_exponential(min=4, max=60), stop=stop_after_attempt(5))
def get_group_scores(candidate, profile, group_label):
    foundations_explained = "\n".join([f"- **{k}**: {v}" for k, v in FOUNDATIONS.items()])

    prompt = f"""
You are an expert in political communication and moral psychology.

Please analyze the public narrative of **{candidate}**, a candidate in the 2026 Colorado Gubernatorial race, from the perspective of **{group_label}** voters.

Use the following **10 moral foundations**:

{foundations_explained}

Rate how voters in this group are likely to **perceive** the candidate on each foundation:

- If the candidate is seen as **upholding or exemplifying** the value (e.g., praised for fairness, compassion, honesty), assign a **positive score**.
- If the candidate is seen as **violating or undermining** the value (e.g., blamed for causing harm, corruption, betrayal), assign a **negative score**.
- If the candidate is **not clearly associated** with the foundation, assign a score near **0**.

Use a scale of **–100 to +100**:
- `+100`: Strongly praised for this moral value  
- `–100`: Strongly criticized or blamed for violating it  
- `0`: No strong public association  

Return strictly JSON format like:
{{
  "care": {{"score": ..., "justification": "..."}},
  "harm": {{...}},
  ...
}}

Candidate narrative profile:
{json.dumps(profile, indent=2)}
    """

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a moral reasoning engine. Return only a raw JSON object."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3
    )

    import re
    raw = response.choices[0].message.content.strip()
    if raw.startswith("```json") or raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?", "", raw.strip(), flags=re.IGNORECASE).strip()
        raw = re.sub(r"```$", "", raw.strip()).strip()

    match = re.search(r"\{.*\}", raw, re.DOTALL)
    return json.loads(match.group()) if match else {}

# === Load profiles
with open(PROFILE_PATH) as f:
    profiles = json.load(f)

results = []
for profile in profiles:
    candidate = profile["candidate"]
    for group in GROUP_VALUES:
        print(f"🔍 Scoring {candidate} for {group}")
        try:
            scores = get_group_scores(candidate, profile, group)
            results.append({
                "candidate": candidate,
                "group": group,
                "scores": scores
            })
            print(f"✅ Done: {candidate} – {group}")
        except Exception as e:
            print(f"❌ Failed: {candidate} – {group}: {e}")

# === Save full output
Path(OUTPUT_PATH_JSON).parent.mkdir(parents=True, exist_ok=True)
with open(OUTPUT_PATH_JSON, "w") as f:
    json.dump(results, f, indent=2)
print(f"✅ Saved group-level foundation scores to {OUTPUT_PATH_JSON}")

# === Aggregate into salience scores (positive + negative total)
ALL_FOUNDATIONS = list(FOUNDATIONS.keys())
salience_rows = []

for r in results:
    candidate = r["candidate"]
    group = r["group"]
    score_block = r["scores"]
    net = sum(score_block.get(k, {}).get("score", 0) for k in ALL_FOUNDATIONS)
    salience_rows.append({
        "candidate": candidate,
        "group": group,
        "moral_salience": net
    })

df = pd.DataFrame(salience_rows)

# Normalize within each group
df["norm_salience"] = df.groupby("group")["moral_salience"].transform(
    lambda x: (x - x.min()) / (x.max() - x.min() + 1e-6)
)

df.to_csv(OUTPUT_PATH_CSV, index=False)
print(f"✅ Saved normalized group-level salience scores to {OUTPUT_PATH_CSV}")
