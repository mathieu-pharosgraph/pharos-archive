# src/Arkansas_2nd_district/4_enrich_structured_insights_deepseek.py
import os, json, time, re
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from openai import OpenAI  # DeepSeek is OpenAI-compatible

# ---- env & client ----
ENV_PATH = os.getenv("SECRETS_PATH", "src/secret.env")
_ = load_dotenv(ENV_PATH) or load_dotenv(find_dotenv(usecwd=True))

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise RuntimeError("Missing DEEPSEEK_API_KEY (put it in src/secret.env or export it).")

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")
MODEL = "deepseek-chat"

INPUT_PATH  = "responses_deepseek_ark_2nd.jsonl"
OUTPUT_PATH = "enriched_structured_insights_ark_2nd.jsonl"

# ---- templates (escape JSON braces) ----
PROMPT_TEMPLATES = {
    "voter_pov": (
        "If the candidate's position is unclear or unknown, respond with:\n"
        "{{\n"
        '  "strengths": [],\n'
        '  "concerns": [],\n'
        '  "demographic_appeal": [],\n'
        '  "issue_clarity": 0,\n'
        '  "persuasiveness_score": 0.0\n'
        "}}\n\n"
        "Otherwise, analyze the following response from the perspective of how a swing voter might perceive the candidate. Return:\n"
        "- strengths (bullet points)\n"
        "- concerns (bullet points)\n"
        "- demographic_appeal (groups likely to be receptive)\n"
        "- issue_clarity (1–5 scale)\n"
        "- persuasiveness_score (0–1)\n\n"
        "Response:\n{response}\n"
    ),
    "salience": (
        "If the response lacks meaningful content or is unknown, return:\n"
        "{{\n"
        '  "top_known_policies": [],\n'
        '  "misconceptions": [],\n'
        '  "media_visibility_score": 0.0\n'
        "}}\n\n"
        "Otherwise, analyze the following response to extract public awareness elements about the candidate's position. Return:\n"
        "- top_known_policies (list)\n"
        "- misconceptions (list)\n"
        "- media_visibility_score (0–1)\n\n"
        "Response:\n{response}\n"
    ),
    "moral": (
        "If there are no moral or ethical cues in the response, return:\n"
        "{{\n"
        '  "moral_values": [],\n'
        '  "moral_foundation_keywords": []\n'
        "}}\n\n"
        "Otherwise, extract moral and ethical cues from the following response. Return:\n"
        "- moral_values (e.g., compassion, fairness, dignity, justice)\n"
        "- moral_foundation_keywords (e.g., care, harm, fairness, cheating, loyalty, betrayal, authority, subversion, sanctity, degradation, liberty)\n\n"
        "Response:\n{response}\n"
    ),
    "contrastive": (
        "If the candidate’s stance is unknown or not discussed, return:\n"
        "{{\n"
        '  "aligned_with_party_on": [],\n'
        '  "differs_from_party_on": [],\n'
        '  "contrast_score": 0.0\n'
        "}}\n\n"
        "Otherwise, analyze the candidate's positioning within their party. Return:\n"
        "- aligned_with_party_on (bullet points)\n"
        "- differs_from_party_on (bullet points)\n"
        "- contrast_score (0–1)\n\n"
        "Response:\n{response}\n"
    ),
}

def _force_json(text: str) -> dict | None:
    """Extract the first top-level {...} object and parse it."""
    if not text:
        return None
    i, j = text.find("{"), text.rfind("}")
    if i == -1 or j == -1 or j < i:
        return None
    try:
        return json.loads(text[i:j+1])
    except Exception:
        # try a non-greedy match as a fallback
        m = re.search(r"\{[\s\S]*?\}", text)
        return json.loads(m.group(0)) if m else None

# retry only on 429/5xx
class RateLimited(Exception): pass
class TransientLLMError(Exception): pass

def _classify_exc(e: Exception):
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    try:
        s = int(status) if status is not None else None
    except Exception:
        s = None
    if s == 429:
        raise RateLimited(str(e))
    if s is not None and 500 <= s < 600:
        raise TransientLLMError(str(e))
    raise e

@retry(wait=wait_exponential(min=1, max=10),
       stop=stop_after_attempt(5),
       retry=retry_if_exception_type((RateLimited, TransientLLMError)),
       reraise=True)
def call_llm(prompt: str) -> str:
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "Return only valid JSON. No markdown, no explanation."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=500,  # DeepSeek uses max_tokens
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        _classify_exc(e)

# ---- load input and already-done keys ----
with open(INPUT_PATH) as f:
    prompts = [json.loads(line) for line in f]

done_keys = set()
if Path(OUTPUT_PATH).exists():
    with open(OUTPUT_PATH) as f:
        for line in f:
            parsed = json.loads(line)
            done_keys.add((parsed["candidate"], parsed.get("issue"), parsed["prompt_type"]))

# ---- run enrichment ----
with open(OUTPUT_PATH, "a") as out_f:
    for r in prompts:
        key = (r["candidate"], r.get("issue"), r["prompt_type"])
        if r["prompt_type"] not in PROMPT_TEMPLATES or key in done_keys:
            continue

        try:
            prompt = PROMPT_TEMPLATES[r["prompt_type"]].format(response=r.get("response", "") or "NA")
            raw = call_llm(prompt)
            parsed = _force_json(raw)

            if not parsed:
                raise ValueError(f"Could not parse JSON for {r['prompt_type']}")

            r_out = {
                "candidate": r["candidate"],
                "issue": r.get("issue"),
                "prompt_type": r["prompt_type"],
                "structured": json.dumps(parsed, ensure_ascii=False),
                "response": r.get("response", ""),
                "timestamp": time.time(),
            }
            out_f.write(json.dumps(r_out) + "\n")
            out_f.flush()
            print(f"✓ {r['candidate']} - {r['prompt_type']} - {r.get('issue')}")
            time.sleep(1.0)

        except Exception as e:
            print(f"⚠️ Final failure for {r['candidate']} on {r.get('issue')} ({r['prompt_type']}): {e}")
