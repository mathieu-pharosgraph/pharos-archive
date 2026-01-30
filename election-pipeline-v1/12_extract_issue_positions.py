#!/usr/bin/env python3
import os, json, re, argparse
from pathlib import Path
from collections import defaultdict
from dotenv import load_dotenv, find_dotenv
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
from openai import OpenAI
from _common import load_race_config


ISSUE_HINTS = {  # unchanged; keep your long dict here or load via YAML if you prefer
    "Inflation and Cost of Living": ["inflation","cost of living","prices","grocery prices","gas prices","household budgets","wage growth","supply chain","consumer prices","CPI"],
    "Economic Development and Jobs": ["jobs","job creation","small business","economic development","workforce","training","apprenticeships","manufacturing","investment","entrepreneurship"],
    # ... keep the rest from your original ...
}

class RateLimited(Exception): pass
class TransientLLMError(Exception): pass
def _classify_exc(e: Exception):
    status = getattr(e,"status_code",None) or getattr(getattr(e,"response",None),"status_code",None)
    s = int(status) if status is not None else None
    if s == 429: raise RateLimited(str(e))
    if s is not None and 500 <= s < 600: raise TransientLLMError(str(e))
    raise e

def _truncate(s: str, n: int) -> str: return s if len(s)<=n else s[:n]
def extract_json_array(text: str) -> list:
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
        r = client.chat.completions.create(
            model=model,
            messages=[
                {"role":"system","content":"Return ONLY valid JSON (a list). No markdown, no explanation."},
                {"role":"user","content":prompt},
            ],
            temperature=0.1, max_tokens=700,
        )
        return (r.choices[0].message.content or "").strip()
    except Exception as e:
        _classify_exc(e)

FEW_SHOT = (
    'Example (do not copy labels verbatim):\n'
    '[{"label":"Regulatory reform and infrastructure investment","summary":"Reduce regulatory delays and invest in transportation and energy infrastructure to accelerate growth."},'
    '{"label":"Targeted tax relief for small businesses","summary":"Lower taxes and provide incentives to support hiring and capital investment among small firms."}]'
)

def build_prompt(issue: str, responses: list[tuple[str,str]], hints: list[str], ctx_points: list[str]) -> str:
    joined = "\n\n".join([f"{c}: {t}" for c,t in responses])
    joined = _truncate(joined, 5000)
    ctx = ""
    if ctx_points:
        ctx = "CONTEXT (use if relevant):\n" + "\n".join(f"- {p}" for p in ctx_points[:8]) + "\n\n"
    return (
        f"You are analyzing how candidates describe their positions on '{issue}'.\n"
        "Extract the main policy positions across all responses.\n"
        "- If evidence is vague, return []\n- Do NOT mention candidate names\n"
        "- 'label' is 5–10 words; 'summary' is 1–2 neutral sentences\n"
        f"- Consider hints only if supported: {', '.join(hints)}\n\n"
        f"{ctx}Responses:\n{joined}\n\nReturn ONLY a JSON list with objects {{\"label\",\"summary\"}}.\n" + FEW_SHOT
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--env", default="src/secret.env")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--base-url", default="https://api.deepseek.com")
    ap.add_argument("--config", default="src/new_race_pipes/configs/races.yaml")
    args = ap.parse_args()

    race = load_race_config(args.config, args.race_id)
    ISSUE_HINTS = race.get("issue_hints", {}) or {}


    _ = load_dotenv(args.env) or load_dotenv(find_dotenv(usecwd=True))
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key: raise RuntimeError("DEEPSEEK_API_KEY missing.")
    client = OpenAI(api_key=key, base_url=args.base_url)

    base = Path(args.out_root)/args.race_id/args.stamp
    inp  = base/"candidate_issue_responses_by_topic.json"
    outp = base/"issue_position_options.json"
    ctx_index = {}

    # Best-effort context ingestion (optional)
    ctx_glob = list((Path("src")/args.race_id).glob("*.jsonl"))
    for fp in ctx_glob:
        for line in fp.read_text().splitlines():
            try:
                rec = json.loads(line)
                keyt = (rec.get("candidate"), rec.get("issue"))
                prior = ctx_index.get(keyt)
                if not prior or len(rec.get("context_points",[])) > len(prior.get("context_points",[])):
                    ctx_index[keyt] = rec
            except Exception:
                pass

    data = json.loads(inp.read_text())
    issue_to_resps = defaultdict(list)
    for cand, imap in (data or {}).items():
        for issue, text in (imap or {}).items():
            tx = (text or "").strip()
            if tx:
                issue_to_resps[issue].append((cand, tx))

    all_out = {}
    for issue, responses in issue_to_resps.items():
        hints = ISSUE_HINTS.get(issue, [])
        pool = []
        for cand, _ in responses:
            ctx = ctx_index.get((cand, issue)) or ctx_index.get((cand, None))
            if ctx:
                pts = ctx.get("context_points") or []
                pool.extend([p for p in pts if p and isinstance(p,str)])
        # dedupe stable
        seen=set(); ctx_points=[]
        for p in pool:
            if p not in seen:
                seen.add(p); ctx_points.append(p)

        prompt = build_prompt(issue, responses, hints, ctx_points)
        try:
            raw = call_llm(client, args.model, prompt)
            parsed = (lambda t: extract_json_array(t))(raw)
            if not parsed:
                # Strict retry: ask for 2–5 if any evidence
                prompt2 = prompt + "\n\nIf you find at least some evidence, return 2–5 distinct positions; otherwise []."
                raw2 = call_llm(client, args.model, prompt2)
                parsed = (lambda t: extract_json_array(t))(raw2)

            norm=[]
            for it in parsed or []:
                if isinstance(it, dict):
                    lab = str(it.get("label","")).strip()
                    summ= str(it.get("summary","")).strip()
                    if lab or summ:
                        norm.append({"label": lab, "summary": summ})
            all_out[issue] = norm
            print(f"✓ positions for '{issue}': {len(norm)}")
        except Exception as e:
            print(f"⚠️ issue '{issue}' failed: {e}")
            all_out[issue] = []

    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(all_out, indent=2, ensure_ascii=False))
    print(f"✅ Saved → {outp}")

if __name__ == "__main__":
    main()
