#!/usr/bin/env python3
# src/Arkansas_2nd_district/4_extract_framing_polarity.py

import os
import json
import re
import tempfile
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
from openai import OpenAI  # DeepSeek is OpenAI-compatible

# ========= Paths & Model =========
INPUT_PATH  = "analyzed_responses_ark_2nd.jsonl"
OUTPUT_PATH = "framing_contrast_ark_2nd.jsonl"  # same output your app/converter expects
MODEL       = "deepseek-chat"  # or "deepseek-reasoner"

# ========= Env / Client =========
ENV_PATH = os.getenv("SECRETS_PATH", "src/secret.env")
_ = load_dotenv(ENV_PATH) or load_dotenv(find_dotenv(usecwd=True))

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise RuntimeError("DEEPSEEK_API_KEY missing. Put it in src/secret.env or export it.")
client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")

# ========= Atomic writer (Drive-safe) =========
def write_atomic_jsonl(lines_iterable, final_path: str):
    os.makedirs(os.path.dirname(final_path) or ".", exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix="polarity_", suffix=".jsonl")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmpf:
            for line in lines_iterable:
                tmpf.write(line)
        os.replace(tmp_path, final_path)
    except Exception:
        try: os.remove(tmp_path)
        except Exception: pass
        raise

# ========= Retryable error classes =========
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

# ========= Prompt (brace-safe using a placeholder) =========
PROMPT = (
    "Analyze the following text and assign a framing polarity score.\n"
    "The score reflects how positively or negatively the candidate is portrayed:\n"
    "- +1: highly positive portrayal (praise, credit, alignment)\n"
    "-  0: neutral/mixed\n"
    "- -1: highly negative portrayal (blame, criticism, harm association)\n\n"
    "Return ONLY JSON with these fields:\n"
    "{{\n"
    '  "framing_polarity_score": <number between -1 and 1>,\n'
    '  "positive_cues": ["optional short phrases"],\n'
    '  "negative_cues": ["optional short phrases"]\n'
    "}}\n\n"
    "If the text is empty or has no framing signal, return:\n"
    "{{\"framing_polarity_score\": 0, \"positive_cues\": [], \"negative_cues\": []}}\n\n"
    "Text:\n<<BODY>>"
)

def _first_json_object(text: str) -> dict | None:
    if not text:
        return None
    # try direct
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    # fallback: first {...}
    m = re.search(r"\{[\s\S]*?\}", text)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None

@retry(wait=wait_exponential(min=1, max=10),
       stop=stop_after_attempt(4),
       retry=retry_if_exception_type((RateLimited, TransientLLMError)),
       reraise=True)
def extract_polarity(text: str) -> dict:
    prompt = PROMPT.replace("<<BODY>>", (text or "NA"))
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are a neutral framing analyst. Return JSON only."},
                {"role": "user",   "content": prompt},
            ],
            temperature=0.1,
            max_tokens=280,
            timeout=30,
        )
        raw = (resp.choices[0].message.content or "").strip()
        obj = _first_json_object(raw) or {}
        # normalize field presence
        if "framing_polarity_score" not in obj:
            obj["framing_polarity_score"] = 0
        if "positive_cues" not in obj or not isinstance(obj.get("positive_cues"), list):
            obj["positive_cues"] = []
        if "negative_cues" not in obj or not isinstance(obj.get("negative_cues"), list):
            obj["negative_cues"] = []
        # clamp score
        try:
            s = float(obj["framing_polarity_score"])
            obj["framing_polarity_score"] = max(-1.0, min(1.0, s))
        except Exception:
            obj["framing_polarity_score"] = 0.0
        return obj
    except Exception as e:
        _classify_exc(e)
        return {"framing_polarity_score": 0.0, "positive_cues": [], "negative_cues": [], "error": str(e)}

def main():
    p = Path(INPUT_PATH)
    if not p.exists():
        raise FileNotFoundError(f"Missing input file: {INPUT_PATH}")

    # keep only framing records with non-empty response
    with p.open("r", encoding="utf-8") as f:
        records = []
        for line in f:
            line = line.strip()
            if not line: 
                continue
            rec = json.loads(line)
            if rec.get("prompt_type") == "framing" and str(rec.get("response","")).strip():
                records.append(rec)

    out_lines = []
    ok = err = 0

    for rec in records:
        res = extract_polarity(rec.get("response", ""))
        rec.update(res)
        if "error" in res:
            err += 1
            print(f"⚠️ {rec.get('candidate')} on {rec.get('issue')}: error {res['error']}")
        else:
            ok += 1
            print(f"✓ {rec.get('candidate')} on {rec.get('issue')} → Polarity: {rec.get('framing_polarity_score')}")
        out_lines.append(json.dumps(rec, ensure_ascii=False) + "\n")

    write_atomic_jsonl(out_lines, OUTPUT_PATH)
    print(f"✅ Saved framing polarity to {OUTPUT_PATH} (ok={ok}, errors={err})")

if __name__ == "__main__":
    main()
