#!/usr/bin/env python3
import os, re, json, argparse
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
from openai import OpenAI

# --- retryable error types ---
class RateLimited(Exception): pass
class TransientLLMError(Exception): pass

def _classify_exc(e: Exception):
    """Map HTTP-like errors to retryable categories so Tenacity will retry; else re-raise."""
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

@retry(
    wait=wait_exponential(min=1, max=10),
    stop=stop_after_attempt(4),
    retry=retry_if_exception_type((RateLimited, TransientLLMError)),
    reraise=True,
)
def call_llm(client, model, text: str) -> str:
    sys_msg = "You are a neutral framing analyst. Return JSON only."
    prompt = f"""
Analyze the following text and assign a framing polarity score.

Scoring:
- Assign a real-valued polarity in the range [-1.00, +1.00] with two decimals.
- Examples: -0.75, -0.20, 0.00, +0.35, +0.90
- Do NOT snap to exactly -1/0/+1 unless the tone is truly extreme.

Return ONLY this JSON object (no prose, no code fences):
{{
  "framing_polarity_score": <a float between -1.00 and +1.00>,
  "positive_cues": ["..."],
  "negative_cues": ["..."]
}}

Text:
{text or 'NA'}
""".strip()

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=280,
            timeout=30,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        # Re-map HTTP errors so Tenacity will retry; otherwise re-raise
        _classify_exc(e)
        raise


def first_obj(s):
    if not s: return None
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"\{[\s\S]*\}", s)
        if m:
            try: return json.loads(m.group(0))
            except Exception: return None
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--base-url", default="https://api.deepseek.com")
    ap.add_argument("--env", default="src/secret.env")
    args = ap.parse_args()

    _ = load_dotenv(args.env) or load_dotenv(find_dotenv(usecwd=True))
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key: raise RuntimeError("DEEPSEEK_API_KEY missing")
    client = OpenAI(api_key=key, base_url=args.base_url)

    base = Path(args.out_root)/args.race_id/args.stamp
    inp  = base/"analyzed_responses.jsonl"
    outp = base/"framing_polarity.jsonl"
    errp = base/"framing_polarity_errors.jsonl"

    if not inp.exists():
        raise FileNotFoundError(f"Missing input: {inp} (run step 3 first).")

    base.mkdir(parents=True, exist_ok=True)

    lines_out, err_out = [], []
    ok = err = 0

    for rawline in inp.read_text().splitlines():
        rawline = rawline.strip()
        if not rawline: 
            continue
        try:
            rec = json.loads(rawline)
        except Exception as e:
            err += 1
            err_out.append(json.dumps({"error":"json_decode","detail":str(e),"line":rawline[:400]})+"\n")
            continue

        if rec.get("prompt_type") != "framing":
            continue
        text = (rec.get("response") or "").strip()
        if not text:
            continue

        try:
            raw = call_llm(client, args.model, text)
            obj = first_obj(raw) or {}
            try:
                s = max(-1.0, min(1.0, float(obj.get("framing_polarity_score", 0))))
            except Exception:
                s = 0.0
            rec.update({
                "framing_polarity_score": s,
                "positive_cues": obj.get("positive_cues", []),
                "negative_cues": obj.get("negative_cues", []),
                "polarity_raw": (raw or "")[:800]
            })
            lines_out.append(json.dumps(rec, ensure_ascii=False) + "\n")
            ok += 1
            print(f"✓ {rec.get('candidate')} / {rec.get('issue')} → {s}")
        except Exception as e:
            err += 1
            err_out.append(json.dumps({
                "error":"llm_call",
                "detail":str(e),
                "candidate":rec.get("candidate"),
                "issue":rec.get("issue")
            })+"\n")
            continue

    # If nothing written, fail loudly so the runner stops here (clear cause)
    if not lines_out:
        if err_out:
            with open(errp, "w", encoding="utf-8") as ef:
                ef.writelines(err_out)
        raise RuntimeError(f"No framing records processed. Check input {inp} and LLM logs at {errp if err_out else '<none>'}.")

    with open(outp, "w", encoding="utf-8") as f:
        f.writelines(lines_out)
    if err_out:
        with open(errp, "w", encoding="utf-8") as ef:
            ef.writelines(err_out)

    print(f"✅ Saved framing polarity → {outp} (ok={ok}, err={err})")

if __name__ == "__main__":
    main()
