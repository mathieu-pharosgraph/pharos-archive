#!/usr/bin/env python3
import os, json, time, re, argparse
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from openai import OpenAI  # DeepSeek-compatible

# ---- templates (DICT; escape JSON braces; each expects {response}) ----
PROMPT_TEMPLATES = {
    "voter_pov": (
        "If the candidate's position is unclear or unknown, return:\n"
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
        "- issue_clarity (1–5)\n"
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
        "Otherwise, analyze the response to extract public awareness signals. Return:\n"
        "- top_known_policies (list)\n"
        "- misconceptions (list)\n"
        "- media_visibility_score (0–1)\n\n"
        "Response:\n{response}\n"
    ),
    "moral": (
        "If there are no moral/ethical cues, return:\n"
        "{{\n"
        '  "moral_values": [],\n'
        '  "moral_foundation_keywords": []\n'
        "}}\n\n"
        "Otherwise, extract moral/ethical cues. Return:\n"
        "- moral_values (e.g., compassion, fairness, dignity, justice)\n"
        "- moral_foundation_keywords (care, harm, fairness, cheating, loyalty, betrayal, authority, subversion, sanctity, degradation, liberty)\n\n"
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
    # optional: you can include 'framing' if you want to structure it too,
    # but typically we leave 'framing' for polarity/narratives steps.
}

class RateLimited(Exception): pass
class TransientLLMError(Exception): pass

def _classify_exc(e: Exception):
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    try:
        s = int(status) if status is not None else None
    except Exception:
        s = None
    if s == 429: raise RateLimited(str(e))
    if s is not None and 500 <= s < 600: raise TransientLLMError(str(e))
    raise e

def _force_json(text: str) -> dict | None:
    if not text: return None
    i, j = text.find("{"), text.rfind("}")
    if i == -1 or j == -1 or j < i: return None
    try:
        return json.loads(text[i:j+1])
    except Exception:
        m = re.search(r"\{[\s\S]*?\}", text)
        if m:
            try: return json.loads(m.group(0))
            except Exception: return None
    return None

@retry(wait=wait_exponential(min=1, max=10), stop=stop_after_attempt(5),
       retry=retry_if_exception_type((RateLimited, TransientLLMError)), reraise=True)
def call_llm(client, model, prompt: str) -> str:
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "Return only valid JSON. No markdown, no explanation."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=500,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        _classify_exc(e)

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
    if not key: raise RuntimeError("Missing DEEPSEEK_API_KEY.")
    client = OpenAI(api_key=key, base_url=args.base_url)

    base = Path(args.out_root)/args.race_id/args.stamp
    inp  = base/"responses.jsonl"
    outp = base/"structured_insights.jsonl"
    assert inp.exists(), f"Missing {inp} (run step 2)."

    done = set()
    if outp.exists():
        for line in outp.read_text().splitlines():
            try:
                parsed = json.loads(line)
                done.add((parsed["candidate"], parsed.get("issue"), parsed["prompt_type"]))
            except Exception:
                pass

    # optional: counters to see what's happening
    total, used, skipped = 0, 0, 0

    with inp.open() as f, outp.open("a", encoding="utf-8") as out_f:
        for line in f:
            if not line.strip(): 
                continue
            r = json.loads(line)
            ptype = str(r.get("prompt_type","")).strip().lower()
            total += 1

            # only structure these four families (others are handled in other steps)
            if ptype not in PROMPT_TEMPLATES:
                skipped += 1
                continue

            key_t = (r.get("candidate"), r.get("issue"), ptype)
            if key_t in done:
                skipped += 1
                continue

            try:
                # Build a prompt that structures the existing free-text response
                prompt = PROMPT_TEMPLATES[ptype].format(response=r.get("response","") or "NA")
                raw = call_llm(client, args.model, prompt)
                parsed = _force_json(raw)
                if not parsed:
                    raise ValueError(f"Could not parse JSON for {ptype}")

                out_rec = {
                    "race_id": args.race_id,
                    "candidate": r.get("candidate"),
                    "issue": r.get("issue"),
                    "prompt_type": ptype,
                    "structured": parsed,
                    "response": r.get("response",""),
                    "ts": time.time(),
                }
                out_f.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                out_f.flush()
                done.add(key_t)
                used += 1
                print(f"✓ {r.get('candidate')} - {ptype} - {r.get('issue')}")
                time.sleep(0.2)
            except Exception as e:
                print(f"⚠️ Failure {r.get('candidate')} {ptype} {r.get('issue')}: {e}")

    print(f"✅ Saved → {outp}  (processed={used}, skipped={skipped}, total_seen={total})")

if __name__ == "__main__":
    main()
