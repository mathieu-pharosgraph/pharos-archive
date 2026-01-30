import json
import os
from openai import OpenAI
from tenacity import retry, wait_exponential, stop_after_attempt
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

#INPUT_PATH = "analyzed_with_roles.jsonl"
OUTPUT_PATH = "framing_contrast_colorado.jsonl"
INPUT_PATH = "analyzed_responses_colorado.jsonl"

@retry(wait=wait_exponential(min=1, max=10), stop=stop_after_attempt(4))
def extract_framing_contrast(text):
    prompt = (
        "Analyze the following text and extract the contrasting ways the candidate is framed.\n"
        "Return only a JSON object with the following fields:\n"
        "- positive_frame: short phrase summarizing the positive portrayal\n"
        "- negative_frame: short phrase summarizing the negative portrayal\n"
        "- framing_polarity_score: number between -1 and +1\n"
        "- framing_role_positive: short phrase with positive roles/traits\n"
        "- framing_role_negative: short phrase with negative roles/traits\n"
        "You MUST return valid JSON only. Do not include any explanation or markdown.\n"
        f"\nText:\n{text}\n"
    )



    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are an expert in political narrative analysis."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3,
        max_tokens=300
    )

    try:
        raw = response.choices[0].message.content.strip()
        try:
            # Attempt to extract JSON even if wrapped in extra text or markdown
            json_start = raw.find('{')
            json_end = raw.rfind('}') + 1
            cleaned = raw[json_start:json_end]
            return json.loads(cleaned)
        except Exception as e:
            return {"error": str(e), "raw": raw}
    except Exception as e:
        return {"error": str(e), "raw": response.choices[0].message.content.strip()}

    

# --- Filter for framing responses only ---
with open(INPUT_PATH) as f:
    records = [json.loads(line) for line in f if json.loads(line).get("prompt_type") == "framing"]

# --- Run framing contrast extraction ---
with open(OUTPUT_PATH, "w") as out_f:
    for rec in records:
        result = extract_framing_contrast(rec["response"])
        rec.update(result)

        if "error" in result:
            print(f"⚠️ Failed to parse for {rec['candidate']} on {rec['issue']}")
            print(result["raw"][:500])  # limit to first 500 chars for readability
        else:
            print(f"✓ {rec['candidate']} on {rec['issue']} → Polarity: {rec.get('framing_polarity_score')}")

        out_f.write(json.dumps(rec) + "\n")


print(f"✅ Saved contrastive framing results to {OUTPUT_PATH}")
