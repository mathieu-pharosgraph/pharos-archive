import json
from itertools import product

# --- Candidate and Issue Lists ---
candidates = [
    "Michael Bennet", "Phil Weiser", "Ken Salazar", "Mark Baisley", "Scott Bottoms",
    "Greg Lopez", "Jason Mikesell", "Barbara Kirkmeyer", "Paul Lundeen Green",
    "Stephen Hamilton", "Willow Collamer", "Willian Will McBride", "Bradley Wall"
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
    "Housing",
    "Affordability",
    "Infrastructure",
    "Mental health",
    "Democracy",
    "Broadband",
    "Water",
    "Student debt",
    "Broadband access"
]

# --- Prompt Templates ---
prompt_templates = [
    ("framing", "How is {candidate} portrayed in debates about {issue}?"),
    ("voter_pov", "From a swing voter's perspective, how compelling is {candidate} on the issue of {issue}?"),
    ("moral", "What moral values underpin {candidate}'s stance on {issue}?"),
    ("contrastive", "How does {candidate}'s stance on {issue} compare to others in their party?"),
    ("salience", "What does the public know about {candidate}'s position on {issue}?")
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
        context = (
            "Assume this prompt is part of a political analysis about prospective or declared candidates "
            "for the upcoming Colorado gubernatorial election. Even if a candidate has not formally announced, "
            "respond as if they are being discussed as a potential contender. "
        )
        prompt_text = context + template.format(candidate=candidate, issue=issue)
        prompt_grid.append({
            "candidate": candidate,
            "issue": issue,
            "prompt_type": prompt_type,
            "prompt": prompt_text
        })

# Candidate-only prompts
for candidate in candidates:
    for prompt_type, template in candidate_only_templates:
        context = "In the context of the upcoming Colorado gubernatorial election, "
        prompt_text = context + template.format(candidate=candidate)
        prompt_grid.append({
            "candidate": candidate,
            "issue": None,
            "prompt_type": prompt_type,
            "prompt": prompt_text
        })

# --- Output to JSONL ---
with open("prompt_grid_colorado.jsonl", "w") as f:
    for item in prompt_grid:
        f.write(json.dumps(item) + "\n")

print(f"Generated {len(prompt_grid)} prompts across {len(candidates)} candidates and {len(issues)} issues, including top_issues prompts.")
