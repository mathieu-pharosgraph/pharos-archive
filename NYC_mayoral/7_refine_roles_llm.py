import json
import time
import os
from tenacity import retry, wait_exponential, stop_after_attempt
from openai import OpenAI
from dotenv import load_dotenv

# Load .env file and set API key
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

@retry(wait=wait_exponential(min=1, max=10), stop=stop_after_attempt(4))
def classify_role(text):
    prompt = (
        "You are analyzing how a political candidate is portrayed in a piece of text.\n\n"
        "If the text lacks clear cues or the candidate's position is unknown, respond with 'Neutral'.\n"
        "Otherwise, classify the role using one of: Hero, Villain, Victim, Neutral.\n\n"
        "Then provide a brief justification.\n\n"
        f"Text:\n{text}\n\n"
        "Format: <Role>: <Justification>"
    )

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are an expert in political framing analysis."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3,
        max_tokens=60
    )

    reply = response.choices[0].message.content.strip()
    label_raw = reply.split(":")[0].strip().lower()

    label_map = {
        "hero": "Hero",
        "villain": "Villain",
        "victim": "Victim",
        "neutral": "Neutral"
    }

    label = label_map.get(label_raw, "Neutral")  # fallback to neutral
    justification = reply[len(label_raw):].strip(":. ") if ":" in reply else ""

    return label, justification



# Input and Output
INPUT_PATH = "analyzed_responses_nyc.jsonl"
OUTPUT_PATH = "analyzed_with_roles_nyc.jsonl"

with open(INPUT_PATH) as f:
    records = [json.loads(line) for line in f]

with open(OUTPUT_PATH, "w") as out_f:
    for rec in records:
        if "refined_role_label" in rec:
            out_f.write(json.dumps(rec) + "\n")
            continue
        try:
            label, reason = classify_role(rec["response"])
            rec["refined_role_label"] = label
            rec["refined_role_justification"] = reason
            print(f"✓ Role: {rec['candidate']} on {rec['issue']} → {label}")
        except Exception as e:
            print(f"⚠️ LLM error for {rec['candidate']} on {rec['issue']}: {e}")
            rec["refined_role_label"] = "Error"
            rec["refined_role_justification"] = str(e)
        out_f.write(json.dumps(rec) + "\n")
        time.sleep(1.2)
