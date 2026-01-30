import json
from itertools import product

# --- Candidate and Issue Lists ---
candidates = [
    "eric adams", "zohran mamdani", "curtis sliwa", "andrew cuomo"
]

issues = [
    "Housing affordability and rent control",
    "Public safety and policing",
    "Cost of living and economic equity",
    "Education and childcare",
    "Climate action and environmental justice",
    "Leadership and governance",
    "Corporate taxation and revenue generation",
    "Healthcare Access & Equity",
    "Urban Infrastructure & Development",
    "Mental Health Services & Support",
    "Political Reform & Accountability",
    "Housing Zoning & Land Use Policies",
    "Immigration & Refugee Support",
    "Urban planning",
    "Workforce Development & Job Creation",
    "Homelessness & Housing First Programs",
    "Data Privacy & Digital Rights",
    "Public Transit & Infrastructure Investment",
    "Criminal Justice Reform & Mass Incarceration",
    "Election Security & Voting Rights",
    "Technology & Innovation in Governance",
    "Campaign Finance & Political Transparency",
    "Global City Positioning & International Relations"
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
            "for the upcoming New York City Mayoral election. Even if a candidate has not formally announced, "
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
with open("prompt_grid_nyc.jsonl", "w") as f:
    for item in prompt_grid:
        f.write(json.dumps(item) + "\n")

print(f"Generated {len(prompt_grid)} prompts across {len(candidates)} candidates and {len(issues)} issues, including top_issues prompts.")
