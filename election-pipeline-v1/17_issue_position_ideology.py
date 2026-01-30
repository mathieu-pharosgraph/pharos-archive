#!/usr/bin/env python3
import os, json, re, argparse, time
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
from openai import OpenAI  # DeepSeek-compatible

# ----- helpers -----
def _extract_json_object(text: str) -> dict:
    if not text: return {}
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?", "", s, flags=re.IGNORECASE).strip()
        s = re.sub(r"```$", "", s).strip()
    try:
        obj = json.loads(s);  return obj if isinstance(obj, dict) else {}
    except Exception:
        m = re.search(r"\{[\s\S]*\}", s)
        if m:
            try:
                obj = json.loads(m.group(0));  return obj if isinstance(obj, dict) else {}
            except Exception:
                return {}
        return {}

class RateLimited(Exception): ...
class TransientLLMError(Exception): ...
def _classify_exc(e: Exception):
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    try: code = int(status) if status is not None else None
    except Exception: code = None
    if code == 429: raise RateLimited(str(e))
    if code is not None and 500 <= code < 600: raise TransientLLMError(str(e))
    raise e

@retry(wait=wait_exponential(min=1, max=12), stop=stop_after_attempt(4),
       retry=retry_if_exception_type((RateLimited, TransientLLMError)), reraise=True)
def score_position(client, model, issue: str, label: str, summary: str) -> dict:
    prompt = f"""
You are a political analyst. Assign an ideological score from -1 (far left/progressive) to +1 (far right/conservative)
for the position below. Be concise and neutral.

Issue: {issue}
Position Label: {label}
Position Summary: {summary}

Respond ONLY as JSON:
{{
  "score": <number between -1 and 1>,
  "justification": "<one sentence>"
}}
""".strip()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role":"user","content":prompt}],
        temperature=0.0, max_tokens=180, timeout=30,
    )
    raw = (resp.choices[0].message.content or "").strip()
    obj = _extract_json_object(raw)
    if "score" not in obj:
        obj["score"] = None
        obj["justification"] = obj.get("justification","No score returned.")
    return obj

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
    INPUT_JSON       = base/"issue_position_clusters.json"
    CANDIDATE_POS_PQ = base/"candidate_position_scores_flat.parquet"
    OUTPUT_JSON      = base/"position_ideology_scores.json"
    OUTPUT_PARQUET   = base/"candidate_ideology_positions.parquet"

    if not INPUT_JSON.exists():  raise FileNotFoundError(INPUT_JSON)
    if not CANDIDATE_POS_PQ.exists(): raise FileNotFoundError(CANDIDATE_POS_PQ)

    clusters = json.loads(INPUT_JSON.read_text())

    # unique (issue, label, summary)
    entries = []
    for issue, groups in (clusters or {}).items():
        if isinstance(groups, list):
            for d in groups:
                lab = d.get("cluster_label"); summ = d.get("cluster_summary","")
                if lab: entries.append((issue, lab, summ))
        elif isinstance(groups, dict):
            for lab, summ in groups.items():
                entries.append((issue, lab, summ))
    uniq = list({(i,l): (i,l,s) for i,l,s in entries}.values())

    results = []
    for issue, label, summary in uniq:
        obj = score_position(client, args.model, issue, label, summary)
        results.append({
            "issue": issue,
            "position_label": label,
            "summary": summary,
            "ideology_score": obj.get("score"),
            "justification": obj.get("justification"),
        })

    OUTPUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"✓ wrote {OUTPUT_JSON} rows={len(results)}")

    cand_df = pd.read_parquet(CANDIDATE_POS_PQ).copy()
    # normalize column names if needed
    if "label" in cand_df.columns and "position_label" not in cand_df.columns:
        cand_df = cand_df.rename(columns={"label":"position_label"})
    if "score" in cand_df.columns and "position_score" not in cand_df.columns:
        cand_df = cand_df.rename(columns={"score":"position_score"})

    score_df = pd.DataFrame(results)
    merged = cand_df.merge(
        score_df[["issue","position_label","ideology_score","justification"]],
        on=["issue","position_label"], how="left"
    )
    merged.to_parquet(OUTPUT_PARQUET, index=False)
    print(f"✓ wrote {OUTPUT_PARQUET} {merged.shape}")

if __name__ == "__main__":
    main()
