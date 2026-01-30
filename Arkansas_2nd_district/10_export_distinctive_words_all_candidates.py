import pandas as pd
import json
import math
from collections import Counter

# --- Load narrative JSONL ---
records = []
with open("framing_narratives_enriched_ark_2nd.jsonl") as f:
    for line in f:
        try:
            rec = json.loads(line)
            if rec.get("prompt_type") == "framing":
                records.append(rec)
        except Exception as e:
            print(f"❌ JSON parse error: {e}")


df = pd.DataFrame(records)
fields = ["traits", "themes", "criticisms", "archetypes"]
for field in fields:
    df[field] = df[field].apply(lambda x: x if isinstance(x, list) else [])

candidates = sorted(df["candidate"].dropna().unique())

def tfidf_rank_terms(df, field, candidate, min_freq=1):
    docs_c = df[df["candidate"] == candidate]
    docs_others = df[df["candidate"] != candidate]

    total_docs_c = len(docs_c)
    total_docs_others = len(docs_others)

    df_c = Counter()
    df_others = Counter()

    for _, row in docs_c.iterrows():
        value = row.get(field, [])
        if not isinstance(value, list):
            print(f"⚠️ Warning in candidate '{candidate}' for field '{field}': expected list, got {type(value).__name__} → {value}")
        tokens = set(value) if isinstance(value, list) else set()
        df_c.update(tokens)

    for _, row in docs_others.iterrows():
        value = row.get(field, [])
        if not isinstance(value, list):
            print(f"⚠️ Warning in non-{candidate} row for field '{field}': expected list, got {type(value).__name__} → {value}")
        tokens = set(value) if isinstance(value, list) else set()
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
out_df.to_csv("distinctive_narrative_words_all_candidates_ark_2nd.csv", index=False)
print("✅ Saved to: distinctive_narrative_words_all_candidates_ark_2nd.csv")
