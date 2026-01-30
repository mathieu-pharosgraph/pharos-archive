# src/Arkansas_2nd_district/7_refine_roles_llm.py
#!/usr/bin/env python3
import os, json, time, re, tempfile
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
from openai import OpenAI  # DeepSeek is OpenAI-compatible

# ---------- env & client ----------
ENV_PATH = os.getenv("SECRETS_PATH", "src/secret.env")
_ = load_dotenv(ENV_PATH) or load_dotenv(find_dotenv(usecwd=True))

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise RuntimeError("DEEPSEEK_API_KEY missing. Put it in src/secret.env or export it.")

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")
MODEL = "deepseek-chat"

INPUT_PATH  = Path("analyzed_responses_ark_2nd.jsonl")
OUTPUT_PATH = Path("analyzed_with_roles_ark_2nd.jsonl")

# ---------- atomic writer ----------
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

# ---------- retry error classes ----------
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

# ---------- LLM call ----------
@retry(
    wait=wait_exponential(min=1, max=10),
    stop=stop_after_attempt(4),
    retry=retry_if_exception_type((RateLimited, TransientLLMError)),
    reraise=True,
)
def classify_role(text: str) -> tuple[str, str]:
    prompt = (
        "You are analyzing how a political candidate is portrayed in a piece of text.\n\n"
        "If the text lacks clear cues or the candidate's position is unknown, respond with 'Neutral'.\n"
        "Otherwise, classify the role using one of: Hero, Villain, Victim, Neutral.\n\n"
        "Then provide a brief justification.\n\n"
        f"Text:\n{text}\n\n"
        "Format: <Role>: <Justification>"
    )

    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are an expert in political framing analysis. Output one short line."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=80,   # DeepSeek expects max_tokens
        )
        reply = (resp.choices[0].message.content or "").strip()
    except Exception as e:
        _classify_exc(e)
        raise

    if not reply:
        return "Neutral", "No extractable framing (empty output)."

    m = re.match(r"\s*([A-Za-z]+)\s*:\s*(.*)", reply)
    label_raw = (m.group(1) if m else reply.split(":", 1)[0]).strip().lower()

    label_map = {
        "hero": "Hero",
        "villain": "Villain",
        "victim": "Victim",
        "neutral": "Neutral"
    }
    label = label_map.get(label_raw, "Neutral")
    justification = (m.group(2).strip() if m else "").strip(" .")

    return label, justification

def main():
    # --- read all input ---
    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)
    with INPUT_PATH.open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    # (optional) resume support: if OUTPUT exists, load prompts we already did
    completed_keys = set()
    if OUTPUT_PATH.exists():
        try:
            with OUTPUT_PATH.open("r", encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        completed_keys.add((r.get("candidate"), r.get("issue"), r.get("prompt_type"), r.get("response")))
                    except Exception:
                        pass
        except Exception:
            completed_keys = set()

    out_lines = []

    for rec in records:
        key = (rec.get("candidate"), rec.get("issue"), rec.get("prompt_type"), rec.get("response"))
        if key in completed_keys and "refined_role_label" in rec:
            # already done previously; keep as-is
            out_lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
            continue

        # skip if already labeled in input
        if "refined_role_label" in rec and "refined_role_justification" in rec:
            out_lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
            continue

        text = (rec.get("response") or "").strip()
        if not text or text.upper() in {"NA", "N/A", "UNKNOWN"}:
            # no signal → mark Neutral
            rec["refined_role_label"] = "Neutral"
            rec["refined_role_justification"] = "No extractable framing (empty/NA)."
            out_lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
            continue

        try:
            label, reason = classify_role(text)
            rec["refined_role_label"] = label
            rec["refined_role_justification"] = reason
            print(f"✓ Role: {rec.get('candidate')} on {rec.get('issue')} → {label}")
        except Exception as e:
            print(f"⚠️ LLM error for {rec.get('candidate')} on {rec.get('issue')}: {e}")
            rec["refined_role_label"] = "Error"
            rec["refined_role_justification"] = str(e)

        out_lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
        time.sleep(0.8)  # gentle throttle

    # atomic write once (prevents Google Drive timeout)
    write_atomic_jsonl(out_lines, OUTPUT_PATH)
    print(f"✓ Wrote {len(out_lines)} rows → {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
