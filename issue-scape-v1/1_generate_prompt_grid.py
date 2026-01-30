import json
from itertools import product

# --- Candidate and Issue Lists ---
candidates = [
    "Kamala Harris", "Pete Buttigieg", "Tim Walz", "Gavin Newsom", "Jon Ossoff",
    "Gretchen Whitmer", "Chris Pappas", "Roy Cooper", "Sherrod Brown",
    "Donald J. Trump", "JD Vance", "Nikki Haley", "Ron DeSantis", "Tim Scott",
    "RFK Jr", "Thom Tillis", "Chris Sununu", "John Husted", "Brian Kemp", "Susan Collins",
    "Elon Musk", "Mark Zuckerberg"
]

issues = [
    "Immigration",
    "Inflation and Economy",
    "Crime and Policing",
    "Climate and Energy",
    "Abortion and Reproductive Rights",
    "Education",
    "Foreign Policy",
    "Gun Rights and Gun Control",
    "Health Care",
    "AI and Technology Regulation"
]

# --- Prompt Templates ---
prompt_templates = [
    ("framing", "How is {candidate} portrayed in debates about {issue}?"),
]
"""
prompt_templates = [
    ("salience", "What does the public know about {candidate}'s position on {issue}?"),
    ("framing", "How is {candidate} portrayed in debates about {issue}?"),
    ("moral", "What moral values underpin {candidate}'s stance on {issue}?"),
    ("contrastive", "How does {candidate}'s stance on {issue} compare to others in their party?"),
    ("voter_pov", "From a swing voter's perspective, how compelling is {candidate} on the issue of {issue}?")
]
"""
# --- Additional Candidate-Level Prompts ---
candidate_only_templates = [
    ("top_issues", "What are the top 10 political issues most commonly associated with {candidate} in public discourse?")
]

# --- Generate Prompt Grid ---
prompt_grid = []

# Issue-specific prompts
for candidate, issue in product(candidates, issues):
    for prompt_type, template in prompt_templates:
        prompt_text = template.format(candidate=candidate, issue=issue)
        prompt_grid.append({
            "candidate": candidate,
            "issue": issue,
            "prompt_type": prompt_type,
            "prompt": prompt_text
        })

# Candidate-only prompts
for candidate in candidates:
    for prompt_type, template in candidate_only_templates:
        prompt_text = template.format(candidate=candidate)
        prompt_grid.append({
            "candidate": candidate,
            "issue": None,
            "prompt_type": prompt_type,
            "prompt": prompt_text
        })

# --- Output to JSONL ---
with open("prompt_grid.jsonl", "w") as f:
    for item in prompt_grid:
        f.write(json.dumps(item) + "\n")

print(f"Generated {len(prompt_grid)} prompts across {len(candidates)} candidates and {len(issues)} issues, including top_issues prompts.")
