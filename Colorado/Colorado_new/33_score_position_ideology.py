import pandas as pd
import json
import os
import time
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

# === Load API key ===
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# === Config ===
MODEL = "gpt-4o"
INPUT_JSON = "src/Colorado/Colorado-Gubernatorial/data/co/issue_position_clusters_co.json"
CANDIDATE_POSITIONS = "src/Colorado/Colorado-Gubernatorial/data/co/candidate_position_scores_co_flat.parquet"
OUTPUT_JSON = "src/Colorado/Colorado-Gubernatorial/data/co/position_ideology_scores_co.json"
OUTPUT_PARQUET = "src/Colorado/Colorado-Gubernatorial/data/co/candidate_ideology_positions_co.parquet"

# === Load cluster summaries ===
with open(INPUT_JSON) as f:
    clusters = json.load(f)

# === Extract unique (issue, label, summary) pairs
entries = []
for issue, values in clusters.items():
    if isinstance(values, list):
        for d in values:
            label = d.get("cluster_label")
            summary = d.get("cluster_summary", "")
            if label:
                entries.append((issue, label, summary))
    elif isinstance(values, dict):
        for label, summary in values.items():
            entries.append((issue, label, summary))

unique_entries = list({(i, l): (i, l, s) for i, l, s in entries}.values())

# === Function with retries and exponential backoff
def score_position(issue, label, summary, max_retries=5):
    prompt = f"""You are a political analyst. Based on the issue and position summary, assign an ideological score from -1 (far left/progressive) to +1 (far right/conservative).

Issue: {issue}
Position Label: {label}
Position Summary: {summary}

Respond in JSON format:
{{
  "score": number between -1 and 1,
  "justification": short one-sentence explanation
}}"""

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0
            )
            content = response.choices[0].message.content.strip()
            try:
                # Strip markdown code block if present
                if content.startswith("```"):
                    content = content.strip("`").strip()
                    if content.lower().startswith("json"):
                        content = content[len("json"):].strip()

                try:
                    return json.loads(content)
                except json.JSONDecodeError:
                    print("⚠️ Still invalid JSON. Raw content:", content)
                    return {"score": None, "justification": f"Malformed response: {content[:120]}"}
            except json.JSONDecodeError:
                # fallback: try extracting from inside code block or re-prompt later
                print("⚠️ Invalid JSON. Raw content:", content)
                return {"score": None, "justification": f"Malformed response: {content[:100]}"}
        except Exception as e:
            wait = 2 ** attempt
            print(f"Retry {attempt+1}/{max_retries} after error: {e}")
            time.sleep(wait)
    return {"score": None, "justification": "Failed after retries"}

# === Score each entry
results = []
for issue, label, summary in unique_entries:
    res = score_position(issue, label, summary)
    results.append({
        "issue": issue,
        "position_label": label,
        "summary": summary,
        "ideology_score": res.get("score"),
        "justification": res.get("justification")
    })

# === Save JSON
Path("src/Colorado/Colorado-Gubernatorial/data/co").mkdir(parents=True, exist_ok=True)
with open(OUTPUT_JSON, "w") as f:
    json.dump(results, f, indent=2)

# === Merge with candidate-position table
cand_df = pd.read_parquet(CANDIDATE_POSITIONS)
score_df = pd.DataFrame(results)

merged = cand_df.merge(score_df, on=["issue", "position_label"], how="left")
merged.to_parquet(OUTPUT_PARQUET, index=False)
print(f"✅ Saved: {OUTPUT_PARQUET}")
