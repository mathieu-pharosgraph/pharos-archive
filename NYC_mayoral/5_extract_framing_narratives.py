import json
import os
import re
from openai import OpenAI
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential
from pathlib import Path

# === Setup ===
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

INPUT_PATH = "framing_contrast_nyc.jsonl"
OUTPUT_PATH = "framing_narratives_enriched_nyc.jsonl"

# === Prompt Function ===
@retry(wait=wait_exponential(min=1, max=10), stop=stop_after_attempt(4))
def extract_narrative_tags(response_text):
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

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are a political narrative analyst. Return valid JSON only."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.4,
        max_tokens=400
    )

    raw = response.choices[0].message.content.strip()

    # Try to extract JSON block safely
    match = re.search(r"\{[\s\S]*?\}", raw)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError as e:
            return {
                "narrative_error": f"JSONDecodeError: {str(e)}",
                "narrative_raw": raw
            }
    else:
        return {
            "narrative_error": "No valid JSON found",
            "narrative_raw": raw
        }

# === Main Script ===
with open(INPUT_PATH) as f:
    records = [json.loads(line) for line in f]

with open(OUTPUT_PATH, "w") as out_f:
    for rec in records:
        result = extract_narrative_tags(rec["response"])
        rec.update(result)
        out_f.write(json.dumps(rec) + "\n")
        print(f"✓ {rec['candidate']} on {rec['issue']}")

print(f"\n✅ Narrative enrichment saved to: {OUTPUT_PATH}")
