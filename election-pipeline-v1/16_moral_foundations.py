#!/usr/bin/env python3
import os, re, json, time, argparse
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from openai import OpenAI  # DeepSeek-compatible

FOUNDATIONS = {
    "care":"Empathy, compassion, protecting the vulnerable, helping others",
    "harm":"Cruelty, neglect, indifference to suffering or vulnerable groups",
    "fairness":"Justice, equality, reciprocity, anti-corruption, proportionality",
    "cheating":"Dishonesty, corruption, violating fairness or rules",
    "loyalty":"Group belonging, allegiance to community or identity group",
    "betrayal":"Disloyalty, undermining one's group, self-interest over team",
    "authority":"Respect for institutions, tradition, rule of law, social order",
    "subversion":"Challenging or undermining authority, rebellion, disruption",
    "sanctity":"Purity, sacredness, moral elevation, moral boundaries",
    "degradation":"Desecration, immorality, moral decay, filthiness",
}
# same group set you’ve been using
SOCIODEMO_GROUPS = {
    "perc_white": ["Low % white","Average % white","High % white"],
    "perc_latino": ["Low % Latino","Average % Latino","High % Latino"],
    "perc_black": ["Low % Black","Average % Black","High % Black"],
    "median_age": ["Young population","Middle-aged","Older population"],
    "perc_65_plus": ["Low % age 65+","Average % age 65+","High % age 65+"],
    "perc_bachelor_plus": ["Low education","Moderate education","High education"],
    "median_income": ["Low income","Middle income","High income"],
    "perc_ssi": ["Low reliance on SSI","Moderate reliance on SSI","High reliance on SSI"],
    "perc_snap": ["Low SNAP usage","Moderate SNAP usage","High SNAP usage"],
    "perc_married": ["Low % married","Average % married","High % married"],
    "perc_veteran": ["Few veterans","Moderate veteran presence","Many veterans"],
    "perc_employed": ["Low employment","Moderate employment","High employment"],
    "perc_owner_occupied": ["Low ownership","Moderate ownership","High ownership"],
    "household_size": ["Small households","Average households","Large households"],
    "perc_broadband": ["Low broadband access","Moderate access","High broadband access"],
    "rent_as_perc_income": ["Low rent burden","Moderate rent burden","High rent burden"],
    "perc_vote_dem": ["Low Dem support","Moderate Dem support","High Dem support"],
    "urban_index": ["Rural","Mixed","Urban"],
    "perc_voter_turnout": ["Low turnout","Moderate turnout","High turnout"],
}
GROUP_VALUES = [v for vs in SOCIODEMO_GROUPS.values() for v in vs]
FOUNDATIONS_EXPLAINED = "\n".join([f"- **{k}**: {v}" for k,v in FOUNDATIONS.items()])

class RateLimited(Exception): ...
class TransientLLMError(Exception): ...
def _classify_exc(e: Exception):
    status = getattr(e,"status_code",None) or getattr(getattr(e,"response",None),"status_code",None)
    try: code = int(status) if status is not None else None
    except Exception: code = None
    if code == 429: raise RateLimited(str(e))
    if code is not None and 500 <= code < 600: raise TransientLLMError(str(e))
    raise e

def _extract_json_object(text: str) -> dict:
    if not text: return {}
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?", "", s, flags=re.IGNORECASE).strip()
        s = re.sub(r"```$", "", s).strip()
    try:
        obj = json.loads(s);  return obj if isinstance(obj, dict) else {}
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", s)
    if m:
        try: 
            obj = json.loads(m.group(0));  return obj if isinstance(obj, dict) else {}
        except Exception: 
            return {}
    return {}

@retry(wait=wait_exponential(min=4, max=60), stop=stop_after_attempt(5),
       retry=retry_if_exception_type((RateLimited, TransientLLMError)), reraise=True)
def get_group_scores(client, model, candidate: str, profile: dict, group_label: str) -> dict:
    prompt = f"""
You are an expert in political communication and moral psychology.

Analyze the public narrative of **{candidate}**, for the voter segment **{group_label}**.

Use these 10 moral foundations:
{FOUNDATIONS_EXPLAINED}

Scoring:
- Positive if the narrative upholds the value; negative if it violates; 0 if unclear.
Scale: –100..+100.

Return JSON:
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
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role":"system","content":"You are a moral reasoning engine. Return only a raw JSON object."},
            {"role":"user","content":prompt},
        ],
        temperature=0.2, max_tokens=700,
    )
    raw = (resp.choices[0].message.content or "").strip()
    return _extract_json_object(raw) or {}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--env", default="src/secret.env")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--base-url", default="https://api.deepseek.com")
    args = ap.parse_args()

    _ = load_dotenv(args.env) or load_dotenv(find_dotenv(usecwd=True))
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key: raise RuntimeError("DEEPSEEK_API_KEY missing.")
    client = OpenAI(api_key=key, base_url=args.base_url)

    base = Path(args.out_root)/args.race_id/args.stamp
    PROFILE_PATH     = base/"candidate_profile_summaries.json"
    OUTPUT_PATH_JSON = base/"candidate_moral_foundation_matrix_by_group.json"
    OUTPUT_PATH_CSV  = base/"candidate_moral_salience_by_group.csv"

    profiles = json.loads(PROFILE_PATH.read_text())

    results = []
    for profile in profiles:
        cand = profile.get("candidate")
        for group in GROUP_VALUES:
            print(f"🔍 Scoring {cand} for {group}")
            try:
                scores = get_group_scores(client, args.model, cand, profile, group)
                results.append({"race_id": args.race_id, "candidate": cand, "group": group, "scores": scores})
            except Exception as e:
                print(f"❌ Failed {cand} – {group}: {e}")
            time.sleep(0.1)

    Path(OUTPUT_PATH_JSON).write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"✅ JSON saved → {OUTPUT_PATH_JSON}")

    all_keys = list(FOUNDATIONS.keys())
    rows = []
    for r in results:
        net = 0
        for k in all_keys:
            try: net += float((r.get("scores") or {}).get(k, {}).get("score", 0))
            except Exception: pass
        rows.append({"race_id": args.race_id, "candidate": r["candidate"], "group": r["group"], "moral_salience": net})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["norm_salience"] = df.groupby("group")["moral_salience"].transform(
            lambda x: (x - x.min()) / (x.max() - x.min() + 1e-6)
        )
    df.to_csv(OUTPUT_PATH_CSV, index=False)
    print(f"✅ CSV saved → {OUTPUT_PATH_CSV}")

if __name__ == "__main__":
    main()
