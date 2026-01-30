import json
from pathlib import Path
from collections import defaultdict

INPUT_PATH = Path("responses_deepseek_ark_2nd.jsonl")
OUTPUT_PATH = Path("candidate_issue_responses_by_topic_ark_2nd.json")

# Order of prompt_type preference
PROMPT_TYPE_PRIORITY = ["framing", "moral", "voter_pov", "contrastive", "salience"]

# Structure: {candidate: {issue: {prompt_type: response}}}
nested = defaultdict(lambda: defaultdict(dict))

# Load and filter
with INPUT_PATH.open("r") as f:
    for line in f:
        entry = json.loads(line)
        if entry.get("prompt_type") == "top_issues":
            continue
        cand = entry["candidate"]
        issue = entry["issue"]
        prompt_type = entry["prompt_type"]
        response = entry["response"].strip()
        if issue and response:
            nested[cand][issue][prompt_type] = response

# Select best prompt_type per (candidate, issue)
final_output = {}
for cand, issues in nested.items():
    final_output[cand] = {}
    for issue, responses in issues.items():
        for ptype in PROMPT_TYPE_PRIORITY:
            if ptype in responses:
                final_output[cand][issue] = responses[ptype]
                break

# Save to JSON
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT_PATH.open("w") as f:
    json.dump(final_output, f, indent=2)

print(f"✅ Saved cleaned candidate-issue response matrix to {OUTPUT_PATH}")
