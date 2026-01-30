#!/usr/bin/env python3
import os, json, time, re, tempfile, argparse
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
from openai import OpenAI

def write_atomic_jsonl(lines_iterable, final_path: Path):
    final_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix="roles_", suffix=".jsonl")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmpf:
            for line in lines_iterable:
                tmpf.write(line)
        os.replace(tmp_path, str(final_path))
    except Exception:
        try: os.remove(tmp_path)
        except Exception: pass
        raise

class RateLimited(Exception): pass
class TransientLLMError(Exception): pass
def _classify_exc(e: Exception):
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    s = int(status) if status is not None else None
    if s == 429: raise RateLimited(str(e))
    if s is not None and 500 <= s < 600: raise TransientLLMError(str(e))
    raise e

@retry(wait=wait_exponential(min=1, max=10), stop=stop_after_attempt(4),
       retry=retry_if_exception_type((RateLimited, TransientLLMError)), reraise=True)
def classify_role(client, model, text: str) -> tuple[str, str]:
    prompt = (
        "You are analyzing how a political candidate is portrayed.\n"
        "If the text lacks clear cues or the candidate's position is unknown, respond 'Neutral'.\n"
        "Classify as one of: Hero, Villain, Victim, Neutral. Then give a brief justification.\n\n"
        f"Text:\n{text}\n\n"
        "Format: <Role>: <Justification>"
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "Output one short line."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3, max_tokens=80,
        )
        reply = (resp.choices[0].message.content or "").strip()
    except Exception as e:
        _classify_exc(e)
        raise

    if not reply:
        return "Neutral", "No extractable framing (empty output)."
    m = re.match(r"\s*([A-Za-z]+)\s*:\s*(.*)", reply)
    raw = (m.group(1) if m else reply.split(":", 1)[0]).strip().lower()
    label = {"hero":"Hero","villain":"Villain","victim":"Victim","neutral":"Neutral"}.get(raw, "Neutral")
    just = (m.group(2).strip() if m else "").strip(" .")
    return label, just or "No justification provided."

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
    inp  = base/"analyzed_responses.jsonl"
    outp = base/"analyzed_with_roles.jsonl"
    assert inp.exists(), f"Missing {inp} (run step 3)."

    records = [json.loads(l) for l in inp.read_text().splitlines() if l.strip()]
    completed = set()
    if outp.exists():
        for l in outp.read_text().splitlines():
            try:
                r = json.loads(l)
                completed.add((r.get("candidate"), r.get("issue"), r.get("prompt_type"), r.get("response")))
            except Exception:
                pass

    out_lines = []
    for rec in records:
        key = (rec.get("candidate"), rec.get("issue"), rec.get("prompt_type"), rec.get("response"))
        if key in completed and "refined_role_label" in rec:
            out_lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
            continue

        if "refined_role_label" in rec and "refined_role_justification" in rec:
            out_lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
            continue

        text = (rec.get("response") or "").strip()
        if not text or text.upper() in {"NA","N/A","UNKNOWN"}:
            rec["refined_role_label"] = "Neutral"
            rec["refined_role_justification"] = "No extractable framing (empty/NA)."
            out_lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
            continue

        try:
            label, reason = classify_role(client, args.model, text)
            rec["refined_role_label"] = label
            rec["refined_role_justification"] = reason
            print(f"✓ Role: {rec.get('candidate')} / {rec.get('issue')} → {label}")
        except Exception as e:
            print(f"⚠️ LLM error {rec.get('candidate')} / {rec.get('issue')}: {e}")
            rec["refined_role_label"] = "Error"
            rec["refined_role_justification"] = str(e)

        out_lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
        time.sleep(0.6)

    write_atomic_jsonl(out_lines, outp)
    print(f"✅ Wrote {len(out_lines)} rows → {outp}")

if __name__ == "__main__":
    main()
