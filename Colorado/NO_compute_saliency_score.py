import json
from sentence_transformers import SentenceTransformer, util
from pathlib import Path

# --- Load embedding model ---
model = SentenceTransformer("all-MiniLM-L6-v2")

# --- Idealized salience references ---
IDEAL_SALIENT = "[Candidate] has a well-known, consistent, and public position on [Issue]."
IDEAL_NON_SALIENT = "[Candidate] is rarely mentioned in connection to [Issue] and has no clear public stance."

# --- Setup paths ---
INPUT_PATH = "responses_gpt4_colorado.jsonl"
OUTPUT_PATH = "responses_with_salience_colorado.jsonl"

# --- Load data ---
with open(INPUT_PATH) as f:
    records = [json.loads(line) for line in f]

# --- Compute and write updated records ---
with open(OUTPUT_PATH, "w") as out_f:
    for rec in records:
        candidate = rec["candidate"]
        issue = rec["issue"]
        text = rec["response"]

        # Option A: mention count
        rec["salience_mentions"] = text.lower().count(candidate.lower())

        # Option B: cosine similarity projection
        if candidate is None or issue is None:
            print(f"⚠️ Skipping row with missing data: candidate={candidate}, issue={issue}")
            continue

        salient_ref = IDEAL_SALIENT.replace("[Candidate]", candidate).replace("[Issue]", issue)
        nonsalient_ref = IDEAL_NON_SALIENT.replace("[Candidate]", candidate).replace("[Issue]", issue)

        vec_resp = model.encode(text, convert_to_tensor=True)
        vec_pos = model.encode(salient_ref, convert_to_tensor=True)
        vec_neg = model.encode(nonsalient_ref, convert_to_tensor=True)

        sim_pos = util.cos_sim(vec_resp, vec_pos).item()
        sim_neg = util.cos_sim(vec_resp, vec_neg).item()

        # Normalize to 0–1: -1 → 0, +1 → 1
        salience_score = (sim_pos - sim_neg + 1) / 2

        rec["salience_similarity_positive"] = round(sim_pos, 4)
        rec["salience_similarity_negative"] = round(sim_neg, 4)
        rec["salience_score"] = round(salience_score, 4)

        out_f.write(json.dumps(rec) + "\n")
        print(f"✓ Salience scored: {candidate} on {issue}")
