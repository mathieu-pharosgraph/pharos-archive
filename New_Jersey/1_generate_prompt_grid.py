import json
from itertools import product

# --- Candidate and Issue Lists ---
candidates = [
    "jack ciattarelli", "mikie sherrill", "stephen zielinski", "vic kaplan", "joanne kuniansky", "gerardo cedrone", "karen zaletel"
]

issues = [
    "Immigration",
    "Inflation and Economy",
    "Property taxes",
    "Crime, policing and public safety",
    "Government transparency and accountability",
    "Climate and Energy",
    "Abortion and Reproductive Rights",
    "Education",
    "Foreign Policy",
    "Gun Rights and Gun Control",
    "Health Care",
    "AI and Technology Regulation",
    "Housing",
    "Affordability and cost of living",
    "Infrastructure",
    "Mental health",
    "Democracy",
    "Student debt"
]


# --- Prompt Templates ---
prompt_templates = [
    ("framing", "How is {candidate} portrayed in debates about {issue}? If you have no knowledge of this candidate or cannot find clear portrayals, respond with 'NA'."),
    ("voter_pov", "From a swing voter's perspective, how compelling is {candidate} on the issue of {issue}? If the candidate has no clear public position or presence on this issue, respond with 'NA'."),
    ("moral", "What moral values underpin {candidate}'s stance on {issue}? If the candidate has no known public stance, respond with 'NA'."),
    ("contrastive", "How does {candidate}'s stance on {issue} compare to others in their party? If no public information is available about their stance, respond with 'NA'."),
    ("salience", "What does the public know about {candidate}'s position on {issue}? If nothing is publicly known or discussed, respond with 'NA'.")
]

# --- Additional Candidate-Level Prompts ---
candidate_only_templates = [
    ("top_issues", "What are the top 10 political issues most commonly associated with {candidate} in public discourse? If the candidate has no clear public profile, respond with 'NA'.")
]


# --- Generate Prompt Grid ---
prompt_grid = []

# Issue-specific prompts
for candidate, issue in product(candidates, issues):
    for prompt_type, template in prompt_templates:
        context = (
            "Assume this prompt is part of a political analysis about prospective or declared candidates "
            "for the upcoming New Jersey gubernatorial election. Even if a candidate has not formally announced, "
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
        context = "In the context of the upcoming New Jersey gubernatorial election, "
        prompt_text = context + template.format(candidate=candidate)
        prompt_grid.append({
            "candidate": candidate,
            "issue": None,
            "prompt_type": prompt_type,
            "prompt": prompt_text
        })

# --- Output to JSONL ---
with open("prompt_grid_nj.jsonl", "w") as f:
    for item in prompt_grid:
        f.write(json.dumps(item) + "\n")

print(f"Generated {len(prompt_grid)} prompts across {len(candidates)} candidates and {len(issues)} issues, including top_issues prompts.")
