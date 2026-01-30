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
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    try: s = int(status) if status is not None else None
    except: s = None
    if s == 429: raise RateLimited(str(e))
    if s is not None and 500 <= s < 600: raise TransientLLMError(str(e))
    raise e

@retry(wait=wait_exponential(min=1, max=10), stop=stop_after_attempt(4),
       retry=retry_if_exception_type((RateLimited, TransientLLMError)), reraise=True)
def extract_narrative_tags(client, model, response_text: str) -> str:
    sys = (
        "You are a political narrative analyst. Return valid JSON only, no prose. "
        "Prefer precise, short phrases. If evidence is thin, return an empty JSON object {}."
    )
    prompt = (
        "From the following description of how a political candidate is portrayed, extract key narrative elements as JSON.\n"
        "Return a single JSON object with these fields (omit a field if no evidence):\n"
        '  - "traits": short descriptive labels/roles (e.g., "strong leader", "technocrat", "outsider reformer")\n'
        '  - "themes": core issue/value themes (e.g., "economic nationalism", "public safety", "anti-corruption")\n'
        '  - "criticisms": negative portrayals (e.g., "lacks experience", "ethics concerns", "soft on crime")\n'
        '  - "alignments": notable political/organizational/geopolitical alignments (e.g., "labor unions", "business groups", "NATO")\n'
        '  - "archetypes": compact narrative archetypes (e.g., "guardian", "reformer", "technocrat", "populist", "pragmatist")\n'
        "\nNormalization rules:\n"
        "  • Use short noun phrases; avoid full sentences.\n"
        "  • Avoid duplicating near-synonyms; pick the most canonical phrasing.\n"
        "  • Do not infer facts beyond the text; if unclear, omit.\n"
        "  • Prefer 2–6 items per list when present.\n"
        "\nExample (illustrative only—do not copy unsupported terms):\n"
        "{\n"
        '  "traits": ["problem-solver", "experienced administrator"],\n'
        '  "themes": ["budget discipline", "public safety"],\n'
        '  "criticisms": ["too close to developers"],\n'
        '  "alignments": ["police unions", "city business coalition"],\n'
        '  "archetypes": ["guardian", "technocrat"]\n'
        "}\n"
        "\nIf there is insufficient information, return: {}\n\n"
        f"Text:\n{response_text}"
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role":"system","content":sys},{"role":"user","content":prompt}],
        temperature=0.3, max_tokens=500,
    )
    return (resp.choices[0].message.content or "").strip()

def json_obj(s: str) -> dict:
    if not s: return {}
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"\{[\s\S]*\}", s)
        if m:
            try: return json.loads(m.group(0))
            except Exception: return {}
    return {}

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
    inp  = base/"framing_polarity.jsonl"
    outp = base/"framing_narratives_enriched.jsonl"

    # ✅ Guard: fail fast with clear message if Step 4 artifact is missing
    if not inp.exists():
        raise FileNotFoundError(
            f"Missing input file: {inp} — run step 4 (4_extract_framing_polarity.py) for this stamp first."
        )

    out_lines = []
    kept = 0
    for line in inp.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)

        # ✅ Only enrich framing records with non-empty response
        if rec.get("prompt_type") != "framing":
            continue
        if not str(rec.get("response","")).strip():
            continue

        raw = extract_narrative_tags(client, args.model, rec.get("response", ""))
        obj = json_obj(raw)
        # Only merge the known fields to avoid accidental overwrites
        for k in ["traits","themes","criticisms","alignments","archetypes"]:
            if k in obj and isinstance(obj[k], list):
                rec[k] = obj[k]
        out_lines.append(json.dumps(rec, ensure_ascii=False))
        kept += 1
        print(f"✓ {rec.get('candidate')} / {rec.get('issue')}")

    # ✅ Only write the file if we produced lines (makes debugging clearer)
    if not out_lines:
        raise RuntimeError(f"No framing records enriched. Check {inp} contents and prior steps.")
    outp.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"✅ Saved narrative enrichment → {outp} (records={kept})")

if __name__ == "__main__":
    main()
