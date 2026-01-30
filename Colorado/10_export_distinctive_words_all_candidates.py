import pandas as pd
import json
import math
from collections import Counter

# --- Load narrative JSONL ---
with open("framing_narratives_enriched_colorado.jsonl") as f:
    records = [json.loads(line) for line in f if json.loads(line).get("prompt_type") == "framing"]

df = pd.DataFrame(records)
candidates = sorted(df["candidate"].dropna().unique())
fields = ["traits", "themes", "criticisms", "archetypes"]

def tfidf_rank_terms(df, field, candidate, min_freq=1):
    docs_c = df[df["candidate"] == candidate]
    docs_others = df[df["candidate"] != candidate]

    total_docs_c = len(docs_c)
    total_docs_others = len(docs_others)

    df_c = Counter()
    df_others = Counter()

    for _, row in docs_c.iterrows():
        tokens = set(row.get(field, []))
        df_c.update(tokens)

    for _, row in docs_others.iterrows():
        tokens = set(row.get(field, []))
        df_others.update(tokens)

    rows = []
    for word in set(df_c.keys()).union(df_others.keys()):
        a = df_c[word]
        b = df_others[word]
        if a + b >= min_freq:
            tfidf_c = (a / total_docs_c) * math.log((total_docs_others + 1) / (b + 1))
            rows.append({
                "candidate": candidate,
                "field": field,
                "word": word,
                "score": tfidf_c,
                "candidate_docs": a,
                "other_docs": b
            })
    return pd.DataFrame(rows)

# --- Collect all rows ---
all_rows = []

for field in fields:
    for cand in candidates:
        tfidf_df = tfidf_rank_terms(df, field, cand)
        top = tfidf_df.sort_values("score", ascending=False).head(15).copy()
        top["direction"] = "top"
        bottom = tfidf_df.sort_values("score", ascending=True).head(15).copy()
        bottom["direction"] = "bottom"
        all_rows.extend(pd.concat([top, bottom], axis=0).to_dict(orient="records"))

# --- Export ---
out_df = pd.DataFrame(all_rows)
out_df = out_df[["candidate", "field", "direction", "word", "score", "candidate_docs", "other_docs"]]
out_df.to_csv("distinctive_narrative_words_all_candidates_colorado.csv", index=False)
print("✅ Saved to: distinctive_narrative_words_all_candidates_colorado.csv")
