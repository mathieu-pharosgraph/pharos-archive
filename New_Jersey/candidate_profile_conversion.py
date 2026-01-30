import json
from pathlib import Path

INPUT_PATH = Path("candidate_profile_summaries_nj.json")
OUTPUT_PATH = Path("candidate_issue_responses_by_topic_nj.json")

with INPUT_PATH.open() as f:
    profiles = json.load(f)

issue_data = {}

for entry in profiles:
    name = entry["candidate"]
    top_issues = entry.get("top_issues", [])
    
    issue_dict = {}
    for sentence in top_issues:
        if ":" in sentence:
            issue, detail = sentence.split(":", 1)
            issue_dict[issue.strip()] = detail.strip()
        else:
            issue_dict[sentence.strip()] = sentence.strip()  # fallback

    issue_data[name] = issue_dict

with OUTPUT_PATH.open("w") as f:
    json.dump(issue_data, f, indent=2)

print(f"✅ Saved reformatted issue data to {OUTPUT_PATH}")
