# src/NYC/3_extract_narrative_tags_deepseek.py
import json
import os
import re
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from openai import OpenAI  # DeepSeek is OpenAI-compatible

# ---------- env ----------
ENV_PATH = os.getenv("SECRETS_PATH", "src/secret.env")
_ = load_dotenv(ENV_PATH) or load_dotenv(find_dotenv(usecwd=True))

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise RuntimeError("DEEPSEEK_API_KEY is missing. Put it in src/secret.env or export it.")

# ---------- client ----------
client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")

# ---------- config ----------
INPUT_PATH = "framing_contrast_ark_2nd.jsonl"
OUTPUT_PATH = "framing_narratives_enriched_ark_2nd.jsonl"
MODEL = "deepseek-chat"  # or "deepseek-reasoner"

# ---------- retryable error types ----------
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
def extract_narrative_tags(response_text: str) -> dict:
    prompt = (
        "From the following description of how a political candidate is portrayed, extract key narrative elements as JSON.\n"
        "Include five fields:\n"
        "- traits: descriptive labels or roles (e.g., 'strong leader', 'technocrat')\n"
        "- themes: core issues or values emphasized (e.g., 'human rights', 'economic nationalism')\n"
        "- criticisms: concerns or negative portrayals (e.g., 'lacks experience')\n"
        "- alignments: political/geopolitical alignments (e.g., 'NATO', 'labor unions')\n"
        "- archetypes: narrative roles (e.g., 'guardian', 'reformer', 'disruptor')\n"
        "Return valid JSON with double quotes and no explanation.\n"
        "If there is insufficient information, return an empty JSON object: {}.\n\n"
        f"Text:\n{response_text}"
    )

    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are a political narrative analyst. Return valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
            max_tokens=400,  # DeepSeek uses max_tokens
        )
        raw = (resp.choices[0].message.content or "").strip()
    except Exception as e:
        _classify_exc(e)
        return {"narrative_error": f"request_error: {e}", "narrative_raw": ""}

    # Try to extract a JSON object
    match = re.search(r"\{[\s\S]*?\}", raw)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError as e:
            return {"narrative_error": f"JSONDecodeError: {e}", "narrative_raw": raw}
    else:
        return {"narrative_error": "No valid JSON found", "narrative_raw": raw}

# ---------- main ----------
def main():
    if not Path(INPUT_PATH).exists():
        raise FileNotFoundError(f"Missing input file: {INPUT_PATH}")

    with open(INPUT_PATH) as f:
        records = [json.loads(line) for line in f]

    with open(OUTPUT_PATH, "w") as out_f:
        for rec in records:
            result = extract_narrative_tags(rec.get("response", ""))
            rec.update(result)
            out_f.write(json.dumps(rec) + "\n")
            print(f"✓ {rec.get('candidate')} on {rec.get('issue')}")

    print(f"\n✅ Narrative enrichment saved to: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
