import json
import re
from pathlib import Path
from openai import OpenAI
from collections import defaultdict
from dotenv import load_dotenv

# === Setup ===
load_dotenv()
client = OpenAI()

# === Paths ===
INPUT_PATH = Path("candidate_issue_responses_by_topic_nyc.json")  # Format: {candidate: {issue: text}}
OUTPUT_PATH = Path("outputs/issue_position_options_nyc.json")

# === Load Data ===
with INPUT_PATH.open() as f:
    candidate_data = json.load(f)

# === Collect responses per issue ===
issue_to_responses = defaultdict(list)
for candidate, issues in candidate_data.items():
    for issue, response in issues.items():
        if response.strip():
            issue_to_responses[issue].append((candidate, response.strip()))

# === Prompt template ===
def build_prompt(issue: str, responses: list) -> str:
    joined = "\n\n".join([f"{cand}: {text}" for cand, text in responses])
    return (
        f"You are analyzing how candidates describe their positions on the issue of '{issue}'.\n"
        f"Your goal is to extract a list of the main policy positions that exist in this issue space, across all responses.\n\n"
        f"Instructions:\n"
        f"- If there is insufficient information or the responses are vague, empty, or speculative, return an empty list: []\n"
        f"- Do NOT mention candidate names.\n"
        f"- Write each position as a **neutral**, general stance.\n"
        f"- Use the 'label' to summarize the policy position in 5–10 words.\n"
        f"- Use the 'summary' to explain the stance in 1–2 sentences in a generic way, suitable for scoring alignment across demographic groups.\n\n"
        f"Responses:\n{joined}\n\n"
        f"Return ONLY valid JSON in the format:\n"
        f"[{{\"label\": \"...\", \"summary\": \"...\"}}, ...]"
    )


# === Safe JSON extractor ===
def extract_json_from_text(text: str) -> list:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"(\\[\\s*{.*?}\\s*\\])", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                return []
        return []

# === Run extraction ===
all_outputs = {}

for issue, responses in issue_to_responses.items():
    prompt = build_prompt(issue, responses)
    print(f"\n\n⏳ Extracting positions for issue: {issue}")
    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        content = response.choices[0].message.content.strip()
        print(f"🔎 Raw output for issue '{issue}':\n{content[:1000]}\n")
        parsed = extract_json_from_text(content)
        if not parsed:
            print(f"⚠️ Warning: Empty or invalid JSON returned for '{issue}'")
        all_outputs[issue] = parsed
    except Exception as e:
        print(f"❌ Failed on issue '{issue}': {e}")
        all_outputs[issue] = []

# === Save to file ===
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT_PATH.open("w") as f:
    json.dump(all_outputs, f, indent=2)

print(f"\n✅ Saved extracted issue position options to: {OUTPUT_PATH}")
