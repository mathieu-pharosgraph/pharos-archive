import json
import os
from datetime import date
from pathlib import Path
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential
from dotenv import load_dotenv
import re

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# === Config ===
PROFILE_PATH = "candidate_profile_summaries_co.json"
OUTPUT_PATH = "sociodemo_scores_by_section_co.json"
MODEL = "gpt-4o"

# Final socio-demo variables (18)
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

@retry(wait=wait_exponential(multiplier=2, min=4, max=60), stop=stop_after_attempt(5))
def score_section_with_llm(candidate, section, section_data):
    content = json.dumps(section_data, indent=2)
    demographics = json.dumps(SOCIODEMO_GROUPS, indent=2)

def score_section_with_llm(candidate, section, section_data):
    content = json.dumps(section_data, indent=2)
    demographics = json.dumps(SOCIODEMO_GROUPS, indent=2)

    prompt = f"""
You are a senior political consultant preparing for the 2026 Colorado Gubernatorial election. 
Analyze the following candidate information related to their **{section}**:

```json
{content}
If the content is empty, vague, unknown, or lacks meaningful detail, respond:
"Insufficient information to score demographic perception."

Otherwise, estimate how favorably each socio-demographic group is likely to perceive the candidate based on this information.

Please ensure that if a candidate has significant group-specific appeal, this is reflected in divergent scores across groups. A candidate cannot be equally appealing to all profiles.

Use this demographic schema:
{demographics}

Return a dictionary where each demographic group has:

a score from 0 to 100

a short justification (1–2 sentences)

Format:
{{
  "perc_white": {{
    "Low % white": {{"score": 65, "justification": "..."}},
    "Average % white": {{...}},
    "High % white": {{...}}
  }},
  ...
}}
"""
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0.4,
        messages=[
            {"role": "system", "content": "Return only the JSON object."},
            {"role": "user", "content": prompt}
        ]
    )

    raw = response.choices[0].message.content.strip()

    # ✅ If it's already a JSON string fallback
    if raw.startswith('"') and raw.endswith('"'):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, str) and "insufficient" in parsed.lower():
                return parsed
        except json.JSONDecodeError:
            pass  # fall through to regex check

    # ✅ Try extracting JSON object
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except Exception:
                return "Insufficient information to score demographic perception."
        # ✅ Final fallback
        if "insufficient" in raw.lower():
            return "Insufficient information to score demographic perception."
        return "Insufficient information to score demographic perception."




# === Load Data ===
with open(PROFILE_PATH) as f:
    candidates = json.load(f)

results = []
for entry in candidates:
    candidate = entry["candidate"]
    today = entry.get("date") or str(date.today())
    print(f"\n🔍 Scoring: {candidate}")

    for section in [
        "top_issues", "traits", "themes", "criticisms", "archetypes", "alignments",
        "voter_pov", "moral", "contrastive", "salience"
    ]:
        if section not in entry or not entry[section]:
            print(f"  ⚠️ Skipping empty section: {section}")
            continue

        try:
            scores = score_section_with_llm(candidate, section, entry[section])

            if isinstance(scores, str) and "insufficient" in scores.lower():
                print(f"  ⚠️ Skipped: {section} (Insufficient detail)")
            else:
                print(f"  ✅ Done: {section}")

            results.append({
                "candidate": candidate,
                "section": section,
                "date": today,
                "weight": SECTION_WEIGHTS.get(section, 1.0),
                "scores": scores
            })


        except Exception as e:
            print(f"  ❌ Error in {section}: {e}")


# === Save Output ===
Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
with open(OUTPUT_PATH, "w") as f:
    json.dump(results, f, indent=2)

print(f"\n✅ All done. Saved to {OUTPUT_PATH}")
