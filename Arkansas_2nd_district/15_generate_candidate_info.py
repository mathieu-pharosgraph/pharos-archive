import json
import re
from pathlib import Path
from datetime import datetime
from collections import defaultdict

# --- File paths ---
TOP_ISSUES_PATH = "responses_deepseek_ark_2nd.jsonl"
STRUCTURED_PATH = "enriched_structured_insights_ark_2nd.jsonl"
NARRATIVE_PATH = "framing_narratives_enriched_ark_2nd.jsonl"
OUTPUT_PATH = "candidate_profile_summaries_ark_2nd.json"

# --- Load data ---
with open(TOP_ISSUES_PATH) as f:
    top_issues_data = [json.loads(line) for line in f if json.loads(line).get("prompt_type") == "top_issues"]

with open(STRUCTURED_PATH) as f:
    structured_data = [json.loads(line) for line in f]

with open(NARRATIVE_PATH) as f:
    narrative_data = [json.loads(line) for line in f if json.loads(line).get("prompt_type") == "framing"]

# --- Parse top issues ---
top_issues_map = defaultdict(list)
for r in top_issues_data:
    matches = re.findall(r"\d+\.\s+(.*)", r["response"])
    cleaned = [m.strip() for m in matches if m.strip()]
    if cleaned:
        top_issues_map[r["candidate"]] = cleaned[:10]

# --- Parse structured JSON fields ---
structured_map = defaultdict(lambda: defaultdict(list))
for r in structured_data:
    candidate = r["candidate"]
    ptype = r["prompt_type"]
    try:
        parsed = json.loads(r["structured"].replace("```json", "").replace("```", "").strip())
        structured_map[candidate][ptype].append(parsed)
    except:
        continue

# --- Parse framing narrative traits ---
narrative_map = defaultdict(lambda: defaultdict(list))
for r in narrative_data:
    candidate = r["candidate"]
    for field in ["traits", "themes", "criticisms", "archetypes", "alignments"]:
        if field in r:
            items = r[field] if isinstance(r[field], list) else []
            narrative_map[candidate][field].extend(items)

# --- Clean helper ---
def clean_for_json(obj):
    if isinstance(obj, (set, tuple)):
        return list(obj)
    elif isinstance(obj, dict):
        return {k: clean_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [clean_for_json(x) for x in obj]
    else:
        return obj

# --- Build per-candidate profiles ---
profiles = []
candidates = sorted(set(
    list(top_issues_map.keys()) +
    list(structured_map.keys()) +
    list(narrative_map.keys())
))

for candidate in candidates:
    entry = {
        "candidate": candidate,
        "date": datetime.now().strftime("%Y-%m-%d"),
        "top_issues": top_issues_map.get(candidate, []),
        "traits": narrative_map[candidate].get("traits", []),
        "themes": narrative_map[candidate].get("themes", []),
        "criticisms": narrative_map[candidate].get("criticisms", []),
        "archetypes": narrative_map[candidate].get("archetypes", []),
        "alignments": narrative_map[candidate].get("alignments", []),
    }

    for ptype in ["voter_pov", "moral", "contrastive", "salience"]:
        entry[ptype] = [clean_for_json(x) for x in structured_map[candidate].get(ptype, [])]

    profiles.append(entry)

# --- Save ---
with open(OUTPUT_PATH, "w") as f:
    json.dump(profiles, f, indent=2)

print(f"✅ Saved {len(profiles)} candidate profiles to {OUTPUT_PATH}")
