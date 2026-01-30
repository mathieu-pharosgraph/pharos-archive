import json
import numpy as np
from collections import defaultdict
from pathlib import Path

# === Config ===
INPUT_PATH = "sociodemo_scores_by_section_nyc.json"

# === Load LLM Output
with open(INPUT_PATH) as f:
    results = json.load(f)

# === Build Summary Structure
summary = defaultdict(lambda: defaultdict(list))  # candidate → (var, level) → list of scores
section_scores = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # candidate → section → (var, level) → list

for r in results:
    candidate = r["candidate"]
    section = r["section"]
    for var, levels in r["scores"].items():
        for level, obj in levels.items():
            score = obj.get("score")
            if isinstance(score, (int, float)):
                summary[candidate][(var, level)].append(score)
                section_scores[candidate][section][(var, level)].append(score)

# === Print Summary: Candidate-Level Averages
print("\n📊 Average socio-demo scores by candidate (across ALL sections):")
for candidate in sorted(summary.keys()):
    print(f"\n🧑 {candidate}")
    for (var, level), scores in sorted(summary[candidate].items()):
        avg = np.mean(scores)
        print(f"  {var:<20} {level:<25} → {avg:5.1f}")

# === Optional: Print Per-Section Summary
print("\n📚 Section-wise comparison:")
for candidate in sorted(section_scores.keys()):
    print(f"\n🧑 {candidate}")
    for section in sorted(section_scores[candidate].keys()):
        print(f"  📄 {section}")
        for (var, level), scores in sorted(section_scores[candidate][section].items()):
            avg = np.mean(scores)
            print(f"    {var:<20} {level:<25} → {avg:5.1f}")
