# src/Arkansas_2nd_district/10_moral_foundations_by_group_deepseek.py
import os
import re
import json
import time
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from openai import OpenAI  # DeepSeek is OpenAI-compatible

# === Env & client (DeepSeek) ===
ENV_PATH = os.getenv("SECRETS_PATH", "src/secret.env")
_ = load_dotenv(ENV_PATH) or load_dotenv(find_dotenv(usecwd=True))

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise RuntimeError("DEEPSEEK_API_KEY missing. Put it in src/secret.env or export it.")

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")
MODEL = "deepseek-chat"  # or "deepseek-reasoner"

# === Config ===
PROFILE_PATH     = "candidate_profile_summaries_ark_2nd.json"
OUTPUT_PATH_JSON = "outputs/candidate_moral_foundation_matrix_by_group_ark_2nd.json"
OUTPUT_PATH_CSV  = "outputs/candidate_moral_salience_by_group_ark_2nd.csv"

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
    "degradation": "Desecration, immorality, moral decay, filthiness",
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
    "perc_employed": ["Low employment", "Moderate employment", "High employment"],
    "perc_owner_occupied": ["Low ownership", "Moderate ownership", "High ownership"],
    "household_size": ["Small households", "Average households", "Large households"],
    "perc_broadband": ["Low broadband access", "Moderate access", "High broadband access"],
    "rent_as_perc_income": ["Low rent burden", "Moderate rent burden", "High rent burden"],
    "perc_vote_dem": ["Low Dem support", "Moderate Dem support", "High Dem support"],
    "urban_index": ["Rural", "Mixed", "Urban"],
    "perc_voter_turnout": ["Low turnout", "Moderate turnout", "High turnout"],
}
GROUP_VALUES = [v for values in SOCIODEMO_GROUPS.values() for v in values]

# === Retryable error classification ===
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

# === Robust JSON extractor ===
def _extract_json_object(text: str) -> dict:
    if not text:
        return {}
    s = text.strip()
    # strip code fences if present
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?", "", s, flags=re.IGNORECASE).strip()
        s = re.sub(r"```$", "", s).strip()
    # try direct
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass
    # fallback: first {...} block non-greedy
    m = re.search(r"\{[\s\S]*\}", s)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}

# === Prompt + call ===
FOUNDATIONS_EXPLAINED = "\n".join([f"- **{k}**: {v}" for k, v in FOUNDATIONS.items()])

@retry(
    wait=wait_exponential(min=4, max=60),
    stop=stop_after_attempt(5),
    retry=retry_if_exception_type((RateLimited, TransientLLMError)),
    reraise=True,
)
def get_group_scores(candidate: str, profile: dict, group_label: str) -> dict:
    prompt = f"""
You are an expert in political communication and moral psychology.

Analyze the public narrative of **{candidate}**, a candidate in the **2026 Arkansas 2nd congressional district** race, from the perspective of **{group_label}** voters.

Use these 10 moral foundations:
{FOUNDATIONS_EXPLAINED}

Scoring guidance:
- Positive score if the narrative *upholds* the value (e.g., praised for fairness, compassion, honesty).
- Negative score if the narrative *violates* the value (e.g., blamed for harm, corruption, betrayal).
- Near 0 if the candidate is not clearly associated.

Scale: **–100 to +100** (–100 strong violation, +100 strong praise, 0 none).

Return strictly a JSON object like:
{{
  "care":        {{"score": ..., "justification": "..."}},
  "harm":        {{"score": ..., "justification": "..."}},
  "fairness":    {{"score": ..., "justification": "..."}},
  "cheating":    {{"score": ..., "justification": "..."}},
  "loyalty":     {{"score": ..., "justification": "..."}},
  "betrayal":    {{"score": ..., "justification": "..."}},
  "authority":   {{"score": ..., "justification": "..."}},
  "subversion":  {{"score": ..., "justification": "..."}},
  "sanctity":    {{"score": ..., "justification": "..."}},
  "degradation": {{"score": ..., "justification": "..."}}
}}

Candidate narrative profile (context only; do not invent facts):
{json.dumps(profile, ensure_ascii=False, indent=2)}
""".strip()

    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are a moral reasoning engine. Return only a raw JSON object."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,      # keep it steady/analytic
            max_tokens=700,       # DeepSeek uses max_tokens
        )
        raw = (resp.choices[0].message.content or "").strip()
        return _extract_json_object(raw) or {}
    except Exception as e:
        _classify_exc(e)

# === Load profiles ===
with open(PROFILE_PATH, "r", encoding="utf-8") as f:
    profiles = json.load(f)

results = []
for profile in profiles:
    candidate = profile.get("candidate")
    for group in GROUP_VALUES:
        print(f"🔍 Scoring {candidate} for {group}")
        try:
            scores = get_group_scores(candidate, profile, group)
            results.append({
                "candidate": candidate,
                "group": group,
                "scores": scores,
            })
            print(f"✅ Done: {candidate} – {group}")
        except Exception as e:
            print(f"❌ Failed: {candidate} – {group}: {e}")
        # light pacing to be gentle on API & rate limits
        time.sleep(0.1)

# === Save full output (JSON) ===
Path(OUTPUT_PATH_JSON).parent.mkdir(parents=True, exist_ok=True)
with open(OUTPUT_PATH_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"✅ Saved group-level foundation scores to {OUTPUT_PATH_JSON}")

# === Aggregate to a salience metric (net sum across foundations) ===
ALL_FOUNDATIONS = list(FOUNDATIONS.keys())
rows = []
for r in results:
    candidate = r["candidate"]
    group = r["group"]
    block = r.get("scores") or {}
    net = 0
    for k in ALL_FOUNDATIONS:
        try:
            net += float(block.get(k, {}).get("score", 0))
        except Exception:
            pass
    rows.append({"candidate": candidate, "group": group, "moral_salience": net})

df = pd.DataFrame(rows)
if not df.empty:
    # Normalize within group to [0,1]
    df["norm_salience"] = df.groupby("group")["moral_salience"].transform(
        lambda x: (x - x.min()) / (x.max() - x.min() + 1e-6)
    )
else:
    df["norm_salience"] = []

Path(OUTPUT_PATH_CSV).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH_CSV, index=False)
print(f"✅ Saved normalized group-level salience scores to {OUTPUT_PATH_CSV}")
