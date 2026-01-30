#!/usr/bin/env python3
import os, json, re, time
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
from openai import OpenAI  # DeepSeek-compatible

# ---------- env / client ----------
ENV_PATH = os.getenv("SECRETS_PATH", "src/secret.env")
_ = load_dotenv(ENV_PATH) or load_dotenv(find_dotenv(usecwd=True))

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise RuntimeError("DEEPSEEK_API_KEY missing. Put it in src/secret.env or export it.")

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")
MODEL = "deepseek-chat"

# ---------- I/O (Arkansas) ----------
INPUT_JSON       = Path("outputs/issue_position_clusters_ark_2nd.json")
CANDIDATE_POS_PQ = Path("candidate_position_scores_ark_2nd_flat.parquet")
OUTPUT_JSON      = Path("outputs/position_ideology_scores_ark_2nd.json")
OUTPUT_PARQUET   = Path("candidate_ideology_positions_ark_2nd.parquet")

# ---------- load clusters ----------
if not INPUT_JSON.exists():
    raise FileNotFoundError(f"Missing {INPUT_JSON}")
with INPUT_JSON.open("r", encoding="utf-8") as f:
    clusters = json.load(f)

# extract unique (issue, label, summary)
entries = []
for issue, values in (clusters or {}).items():
    if isinstance(values, list):
        for d in values:
            lab = d.get("cluster_label")
            summ = d.get("cluster_summary", "")
            if lab:
                entries.append((issue, lab, summ))
    elif isinstance(values, dict):
        for lab, summ in values.items():
            entries.append((issue, lab, summ))
# de-dup by (issue, label)
unique = list({(i, l): (i, l, s) for i, l, s in entries}.values())

# ---------- robust JSON extractor ----------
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

# ---------- classify transient errors ----------
class RateLimited(Exception): ...
class TransientLLMError(Exception): ...

def _classify_exc(e: Exception):
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    try:
        code = int(status) if status is not None else None
    except Exception:
        code = None
    if code == 429: raise RateLimited(str(e))
    if code is not None and 500 <= code < 600: raise TransientLLMError(str(e))
    raise e

# ---------- LLM call ----------
@retry(wait=wait_exponential(min=1, max=12),
       stop=stop_after_attempt(4),
       retry=retry_if_exception_type((RateLimited, TransientLLMError)),
       reraise=True)
def score_position(issue: str, label: str, summary: str) -> dict:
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
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role":"user", "content": prompt}],
            temperature=0.0,
            max_tokens=180,
            timeout=30,
        )
        raw = (resp.choices[0].message.content or "").strip()
        obj = _extract_json_object(raw)
        if "score" not in obj:
            obj["score"] = None
            obj["justification"] = obj.get("justification", "No score returned.")
        return obj
    except Exception as e:
        _classify_exc(e)

# ---------- score all ----------
results = []
for issue, label, summary in unique:
    obj = score_position(issue, label, summary)
    results.append({
        "issue": issue,
        "position_label": label,
        "summary": summary,
        "ideology_score": obj.get("score"),
        "justification": obj.get("justification"),
    })

# save score JSON
OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT_JSON.open("w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print("✓ wrote", OUTPUT_JSON, "rows=", len(results))

# merge with candidate-position table → candidate_ideology_positions_ark_2nd.parquet
if not CANDIDATE_POS_PQ.exists():
    raise FileNotFoundError(f"Missing {CANDIDATE_POS_PQ}")

cand_df = pd.read_parquet(CANDIDATE_POS_PQ).copy()
# unify expected naming (your flat has 'label'/'score')
if "label" in cand_df.columns and "position_label" not in cand_df.columns:
    cand_df = cand_df.rename(columns={"label":"position_label"})
if "score" in cand_df.columns and "position_score" not in cand_df.columns:
    cand_df = cand_df.rename(columns={"score":"position_score"})

score_df = pd.DataFrame(results)

merged = cand_df.merge(
    score_df[["issue","position_label","ideology_score","justification"]],
    on=["issue","position_label"],
    how="left"
)

OUTPUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
merged.to_parquet(OUTPUT_PARQUET, index=False)
print("✓ wrote", OUTPUT_PARQUET, merged.shape)
