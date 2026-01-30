import json
import os
from openai import OpenAI
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

INPUT_PATH = "framing_contrast.jsonl"
OUTPUT_PATH = "framing_narratives_enriched.jsonl"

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
        "Return valid JSON with double quotes, no explanation.\n\n"
        f"Text:\n{response_text}"
    )

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are a political narrative analyst."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.4,
        max_tokens=400
    )

    try:
        raw = response.choices[0].message.content.strip()
        json_start = raw.find("{")
        json_end = raw.rfind("}") + 1
        cleaned = raw[json_start:json_end]
        return json.loads(cleaned)
    except Exception as e:
        return {"narrative_error": str(e), "narrative_raw": raw}

# --- Process framing contrast responses ---
with open(INPUT_PATH) as f:
    records = [json.loads(line) for line in f]

with open(OUTPUT_PATH, "w") as out_f:
    for rec in records:
        result = extract_narrative_tags(rec["response"])
        rec.update(result)
        out_f.write(json.dumps(rec) + "\n")
        print(f"✓ {rec['candidate']} on {rec['issue']}")

print(f"✅ Narrative enrichment saved to: {OUTPUT_PATH}")
