#!/usr/bin/env python3
import os, json, time, re, argparse
import numpy as np, pandas as pd
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from _common import load_race_config


DEFAULT_ISSUES = [
    "Inflation and Cost of Living",
    "Economic Development and Jobs",
    "National Debt and Fiscal Responsibility",
    "Healthcare Access and Costs",
    "Immigration and Border Security",
    "Energy Policy and Production",
    "Crime and Public Safety",
    "Education Policy",
    "Agriculture and Rural Development",
    "Infrastructure",
    "Abortion and Reproductive Rights",
    "Gun Rights and Gun Control",
    "Veterans' Affairs",
    "Social Security and Medicare Solvency",
    "Foreign Policy and International Conflict",
    "Taxes",
    "Election Integrity and Voting Rights",
    "Technology and Artificial Intelligence (AI) Regulation",
    "Water and Environmental Conservation",
    "Political Polarization and Bipartisanship",
]

class RateLimited(Exception): pass
class TransientLLMError(Exception): pass
def _classify_exc(e: Exception):
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    s = int(status) if status is not None else None
    if s == 429: raise RateLimited(str(e))
    if s is not None and 500 <= s < 600: raise TransientLLMError(str(e))
    raise e

@retry(wait=wait_exponential(min=1, max=8), stop=stop_after_attempt(4),
       retry=retry_if_exception_type((RateLimited, TransientLLMError)), reraise=True)
def label_topic(client, model, words, excerpts, ctx_points=None) -> str:
    word_list = ", ".join(words)
    joined_excerpts = "\n---\n".join(excerpts)
    ctx_block = ""
    if ctx_points:
        ctx_block = "Context bullets (use if relevant):\n" + "\n".join(f"- {p}" for p in ctx_points) + "\n\n"
    prompt = (
        "You are labeling topics in political discourse.\n" + ctx_block +
        "Top words: " + word_list + "\n" +
        "Example snippets:\n" + joined_excerpts + "\n\n"
        "Rules:\n- Output a concise, abstract topic label (avoid candidate names/slogans).\n"
        "- Prefer policy phrasing; 5–8 words max."
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role":"system","content":"Return a short phrase only."},
                {"role":"user","content":prompt},
            ],
            temperature=0.2, max_tokens=20,
        )
        text = (resp.choices[0].message.content or "").strip()
        return re.sub(r"[\s\r\n]+", " ", text).strip()[:80] or "Unlabeled"
    except Exception as e:
        _classify_exc(e)
        return "Unlabeled"

def _safe_slug(name: str) -> str:
    """
    Lowercase, replace '&' with 'and', collapse non-alphanumerics into underscores,
    and strip leading/trailing underscores. Suitable for filenames.
    """
    if not isinstance(name, str): 
        return "unnamed"
    s = name.lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--env", default="src/secret.env")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--base-url", default="https://api.deepseek.com")
    ap.add_argument("--topic-count", type=int, default=6)
    ap.add_argument("--top-words", type=int, default=10)
    ap.add_argument("--examples-per-topic", type=int, default=3)
    ap.add_argument("--config", default="src/new_race_pipes/configs/races.yaml")
    args = ap.parse_args()

    race = load_race_config(args.config, args.race_id)


    _ = load_dotenv(args.env) or load_dotenv(find_dotenv(usecwd=True))
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key: raise RuntimeError("DEEPSEEK_API_KEY missing.")
    client = OpenAI(api_key=key, base_url=args.base_url)

    base = Path(args.out_root)/args.race_id/args.stamp
    inp  = base/"analyzed_with_roles.jsonl"
    outdir = base/"issue_topic_affinities"
    outdir.mkdir(parents=True, exist_ok=True)

    # Optional selected issues from step 0; fallback to DEFAULT_ISSUES
    sel = base/"selected_issues.json"
    if sel.exists():
        ISSUES = json.loads(sel.read_text()).get("top_issues") or race.get("issues_20", [])
    else:
        ISSUES = race.get("issues_20", [])
    # stable de-dup
    seen=set(); ISSUES=[i for i in ISSUES if not (i in seen or seen.add(i))]

    records = [json.loads(l) for l in inp.read_text().splitlines() if l.strip()]
    for r in records: r["response"] = (r.get("response") or "").strip()

    # Build context index if available
    ctx_index = {}
    ctx_glob = race.get("context_glob")
    if ctx_glob:
        for fp in Path().glob(ctx_glob):
            try:
                for line in Path(fp).read_text().splitlines():
                    rec = json.loads(line)
                    keyt = (rec.get("candidate"), rec.get("issue"))
                    prior = ctx_index.get(keyt)
                    if not prior or len(rec.get("context_points",[])) > len(prior.get("context_points",[])):
                        ctx_index[keyt] = rec
            except Exception:
                pass

    def _ctx_points_for_issue(issue, cands_in_issue):
        pool = []
        for cand in cands_in_issue:
            rec = ctx_index.get((cand, issue)) or ctx_index.get((cand, None))
            if rec:
                pts = rec.get("context_points") or []
                pool.extend([p.strip() for p in pts if isinstance(p,str) and p.strip()])
        seen, out = set(), []
        for p in pool:
            if p not in seen:
                seen.add(p); out.append(p)
        return out[:10]

    for issue in ISSUES:
        cands_in_issue = sorted({r.get("candidate") for r in records if r.get("issue")==issue})
        recs_issue = [r for r in records if r.get("issue")==issue and r["response"]]
        if not recs_issue:
            continue

        texts = [r["response"] for r in recs_issue]
        vectorizer = TfidfVectorizer(max_features=2000, stop_words="english",
                                     ngram_range=(1,2), strip_accents="unicode", min_df=2)
        X = vectorizer.fit_transform(texts)
        feat = vectorizer.get_feature_names_out()
        if X.shape[1]==0:
            print(f"⚠️ skip '{issue}' — empty vocab")
            continue

        k = int(min(args.topic_count, X.shape[0], max(2, X.shape[1])))
        if k < 2:
            print(f"⚠️ skip '{issue}' — not enough content (k={k})")
            continue

        nmf = NMF(n_components=k, random_state=42, init="nndsvda", max_iter=500)
        W = nmf.fit_transform(X)
        H = nmf.components_

        topic_words = []
        for t in range(k):
            idx = np.argsort(H[t])[::-1][:args.top_words]
            topic_words.append([feat[i] for i in idx])

        examples = {}
        for t in range(k):
            top_idx = np.argsort(W[:, t])[::-1][:args.examples_per_topic]
            examples[t] = [texts[i][:300] for i in top_idx]

        ctx_points = _ctx_points_for_issue(issue, cands_in_issue)

        topic_labels = {}
        for t in range(k):
            lab = label_topic(client, args.model, topic_words[t], examples[t], ctx_points=ctx_points)
            topic_labels[t] = lab or f"Topic_{t}"
            print(f"✓ Labeled [{issue}] {t} → {topic_labels[t]}")

        safe_issue = _safe_slug(issue)
        out_path = outdir / f"{safe_issue}_affinities.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)  # extra safety
        with out_path.open("w", encoding="utf-8") as out_f:
            for rec, row in zip(recs_issue, W):
                affinity = {topic_labels[i]: float(round(float(row[i]),6)) for i in range(k)}
                rec_out = {**rec, "issue_topic_affinities": affinity}
                out_f.write(json.dumps(rec_out) + "\n")

        print(f"✅ Saved {len(recs_issue)} '{issue}' → {out_path}")

if __name__ == "__main__":
    main()
