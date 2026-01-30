#!/usr/bin/env python3
import pandas as pd, json, math, argparse
from collections import Counter
from pathlib import Path

def tfidf_rank_terms(df, field, candidate, min_freq=1):
    docs_c = df[df["candidate"] == candidate]
    docs_o = df[df["candidate"] != candidate]
    total_c, total_o = len(docs_c), len(docs_o)
    df_c, df_o = Counter(), Counter()
    for _, row in docs_c.iterrows():
        toks = set(row.get(field, []) if isinstance(row.get(field, []), list) else [])
        df_c.update(toks)
    for _, row in docs_o.iterrows():
        toks = set(row.get(field, []) if isinstance(row.get(field, []), list) else [])
        df_o.update(toks)
    rows = []
    vocab = set(df_c.keys()) | set(df_o.keys())
    for w in vocab:
        a, b = df_c[w], df_o[w]
        if a + b >= min_freq and total_c > 0 and total_o >= 0:
            score = (a/total_c) * math.log((total_o + 1) / (b + 1))
            rows.append({"candidate": candidate, "field": field, "word": w,
                         "score": score, "candidate_docs": a, "other_docs": b})
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    args = ap.parse_args()

    base = Path(args.out_root)/args.race_id/args.stamp
    inp  = base/"framing_narratives_enriched.jsonl"
    outp = base/"distinctive_narrative_words_all_candidates.csv"

    records = []
    with inp.open() as f:
        for line in f:
            try:
                rec = json.loads(line)
                if rec.get("prompt_type") == "framing":
                    records.append(rec)
            except Exception:
                pass

    if not records:
        Path(outp).write_text("")
        print(f"⚠️ No framing records; wrote empty CSV → {outp}")
        return

    df = pd.DataFrame(records)
    for fld in ["traits","themes","criticisms","archetypes"]:
        df[fld] = df[fld].apply(lambda x: x if isinstance(x, list) else [])

    candidates = sorted(df["candidate"].dropna().unique())
    rows = []
    for fld in ["traits","themes","criticisms","archetypes"]:
        for cand in candidates:
            tdf = tfidf_rank_terms(df, fld, cand)
            top = tdf.sort_values("score", ascending=False).head(15).copy(); top["direction"]="top"
            bot = tdf.sort_values("score", ascending=True).head(15).copy();  bot["direction"]="bottom"
            rows.extend(pd.concat([top, bot]).to_dict(orient="records"))

    out_df = pd.DataFrame(rows)[["candidate","field","direction","word","score","candidate_docs","other_docs"]]
    out_df.to_csv(outp, index=False)
    print(f"✅ Saved → {outp}")

if __name__ == "__main__":
    main()
