#!/usr/bin/env python3
import os, json, re, argparse
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
from openai import OpenAI

class RateLimited(Exception): pass
class TransientLLMError(Exception): pass
def _classify_exc(e: Exception):
    status = getattr(e,"status_code",None) or getattr(getattr(e,"response",None),"status_code",None)
    s = int(status) if status is not None else None
    if s == 429: raise RateLimited(str(e))
    if s is not None and 500 <= s < 600: raise TransientLLMError(str(e))
    raise e

def parse_json_array(text: str) -> list:
    if not text: return []
    t = text.strip()
    if t.startswith("[") and t.endswith("]"):
        try: 
            obj = json.loads(t); return obj if isinstance(obj,list) else []
        except Exception: pass
    m = re.search(r"\[[\s\S]*?\]", t)
    if m:
        try:
            obj = json.loads(m.group(0)); return obj if isinstance(obj,list) else []
        except Exception: return []
    return []

@retry(wait=wait_exponential(min=1, max=10), stop=stop_after_attempt(4),
       retry=retry_if_exception_type((RateLimited, TransientLLMError)), reraise=True)
def call_llm(client, model, prompt: str) -> str:
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role":"system","content":"Return ONLY valid JSON (a list). No markdown, no explanation."},
                {"role":"user","content":prompt},
            ],
            temperature=0.3, max_tokens=700,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        _classify_exc(e)

def build_prompt(issue: str, positions: list[dict]) -> str:
    desc = "\n".join([f"- {p.get('label','').strip()}: {p.get('summary','').strip()}" for p in positions])
    return (
        f"You are given policy positions on '{issue}'. Group into 3–5 clusters by substantive similarity.\n\n"
        "For each cluster, return:\n"
        '- "cluster_label" (e.g., progressive, centrist, conservative)\n'
        '- "cluster_summary" (1–2 sentences)\n'
        '- "includes" (list of original position labels)\n\n'
        f"Positions:\n{desc}\n\n"
        "[{\"cluster_label\":\"...\",\"cluster_summary\":\"...\",\"includes\":[\"...\"]}]"
    )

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
    inp  = base/"issue_position_options.json"
    outp = base/"issue_position_clusters.json"

    issue_pos = json.loads(inp.read_text())
    clustered = {}
    for issue, positions in (issue_pos or {}).items():
        if not positions:
            clustered[issue] = []; continue
        prompt = build_prompt(issue, positions)
        try:
            raw = call_llm(client, args.model, prompt)
            parsed = parse_json_array(raw) or []
            norm = []
            for c in parsed:
                if isinstance(c, dict):
                    lab = str(c.get("cluster_label","")).strip()
                    summ= str(c.get("cluster_summary","")).strip()
                    inc = c.get("includes", [])
                    if isinstance(inc,list):
                        inc = [str(x).strip() for x in inc if str(x).strip()]
                    norm.append({"cluster_label": lab, "cluster_summary": summ, "includes": inc})
            clustered[issue] = norm
            print(f"✓ clustered '{issue}' → {len(norm)} groups")
        except Exception as e:
            print(f"⚠️ cluster fail '{issue}': {e}")
            clustered[issue] = []

    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(clustered, indent=2, ensure_ascii=False))
    print(f"✅ Saved → {outp}")

if __name__ == "__main__":
    main()
