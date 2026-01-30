# src/Arkansas_2nd_district/5_issue_topic_affinities_deepseek.py
import os, json, time, re
import numpy as np
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
from openai import OpenAI  # DeepSeek is OpenAI-compatible
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

# ---------- env & client ----------
ENV_PATH = os.getenv("SECRETS_PATH", "src/secret.env")
_ = load_dotenv(ENV_PATH) or load_dotenv(find_dotenv(usecwd=True))

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise RuntimeError("DEEPSEEK_API_KEY missing. Put it in src/secret.env or export it.")

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")
MODEL = "deepseek-chat"

# ---------- paths & params ----------
INPUT_PATH   = "analyzed_with_roles_ark_2nd.jsonl"
CONTEXT_PATH = "src/Arkansas_2nd_district/context_ark_2nd.jsonl"  # optional context packs
OUTPUT_DIR   = "issue_topic_affinities_ark_2nd"

TOPIC_COUNT = 6
TOP_WORDS   = 10
EXAMPLES_PER_TOPIC = 3
USE_CONTEXT = True  # <- set False to disable context injection for labels

ISSUES = [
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
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------- retryable error types ----------
class RateLimited(Exception): pass
class TransientLLMError(Exception): pass

def _classify_exc(e: Exception):
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    try:
        s = int(status) if status is not None else None
    except Exception:
        s = None
    if s == 429:
        raise RateLimited(str(e))
    if s is not None and 500 <= s < 600:
        raise TransientLLMError(str(e))
    raise e

# ---------- load optional per-candidate/issue context ----------
context_index = {}
if USE_CONTEXT and Path(CONTEXT_PATH).exists():
    with open(CONTEXT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                key = (rec.get("candidate"), rec.get("issue"))
                prior = context_index.get(key)
                if not prior or len(rec.get("context_points", [])) > len(prior.get("context_points", [])):
                    context_index[key] = rec
            except Exception:
                pass

def _context_points_for_issue(cands_in_issue):
    """Collect & dedupe context bullets for all candidates present in this issue."""
    if not USE_CONTEXT:
        return []
    pool = []
    for cand in cands_in_issue:
        rec = context_index.get((cand, issue)) or context_index.get((cand, None))
        if rec:
            pts = rec.get("context_points") or []
            pool.extend([p.strip() for p in pts if isinstance(p, str) and p.strip()])
    # stable dedupe
    seen, out = set(), []
    for p in pool:
        if p not in seen:
            seen.add(p); out.append(p)
    return out[:10]  # cap for brevity

# ---------- LLM helper ----------
@retry(wait=wait_exponential(min=1, max=8),
       stop=stop_after_attempt(4),
       retry=retry_if_exception_type((RateLimited, TransientLLMError)),
       reraise=True)
def label_topic(words, excerpts, ctx_points=None) -> str:
    word_list = ", ".join(words)
    joined_excerpts = "\n---\n".join(excerpts)
    ctx_block = ""
    if ctx_points:
        ctx_block = "Context bullets (use if relevant):\n" + "\n".join(f"- {p}" for p in ctx_points) + "\n\n"

    prompt = (
        "You are labeling topics in political discourse.\n"
        + ctx_block +
        "Top words: " + word_list + "\n"
        "Example snippets:\n" + joined_excerpts + "\n\n"
        "Rules:\n"
        "- Output a concise, abstract topic label (avoid candidate names and slogans).\n"
        "- Prefer policy/issue phrasing, e.g., 'Drug price transparency', 'Border wall & E-Verify'.\n"
        "- 5–8 words max."
    )

    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are a political analyst naming topics from media narratives. Respond with a short phrase."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=20,  # DeepSeek uses max_tokens
        )
        text = (resp.choices[0].message.content or "").strip()
        if not text:
            return "Unlabeled"
        return re.sub(r"[\s\r\n]+", " ", text).strip()[:80]
    except Exception as e:
        _classify_exc(e)
        return "Unlabeled"

# ---------- data load ----------
with open(INPUT_PATH, "r", encoding="utf-8") as f:
    all_records = [json.loads(line) for line in f]

# Clean up inputs a bit
for r in all_records:
    r["response"] = (r.get("response") or "").strip()

# ---------- per-issue processing ----------
for issue in ISSUES:
    # all candidate names present for this issue (for context collection)
    cands_in_issue = list({r.get("candidate") for r in all_records if r.get("issue") == issue})
    records = [r for r in all_records if r.get("issue") == issue and r["response"]]
    if not records:
        continue

    texts = [r["response"] for r in records if r["response"]]

    # Guard: need enough non-empty docs
    if len(texts) == 0:
        continue

    # TF-IDF — slightly stronger defaults for political text
    vectorizer = TfidfVectorizer(
        max_features=2000,
        stop_words="english",
        ngram_range=(1, 2),
        strip_accents="unicode",
        min_df=2
    )
    X = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out()
    if X.shape[1] == 0:
        print(f"⚠️  Skipping '{issue}' — empty vocabulary after preprocessing.")
        continue

    # Choose a feasible number of topics
    max_components = int(min(TOPIC_COUNT, X.shape[0], max(2, X.shape[1])))
    if max_components < 2:
        print(f"⚠️  Skipping '{issue}' — not enough content for topic modeling (components={max_components}).")
        continue

    nmf = NMF(n_components=max_components, random_state=42, init="nndsvda", max_iter=500, alpha_W=0.0, alpha_H=0.0, l1_ratio=0.0)
    W = nmf.fit_transform(X)       # (n_docs x k)
    H = nmf.components_            # (k x n_terms)

    # Top words per topic
    topic_word_lists = []
    for k in range(max_components):
        comp = H[k]
        idx = np.argsort(comp)[::-1][:TOP_WORDS]
        words = [feature_names[i] for i in idx]
        topic_word_lists.append(words)
        print(f"\n[{issue}] Topic {k}: {', '.join(words)}")

    # Excerpts per topic
    topic_examples = {}
    for k in range(max_components):
        top_idx = np.argsort(W[:, k])[::-1][:EXAMPLES_PER_TOPIC]
        topic_examples[k] = [texts[i][:300] for i in top_idx]

    # Collect per-issue context bullets (from all candidates present)
    ctx_points = _context_points_for_issue(cands_in_issue)

    # LLM topic labels
    topic_labels = {}
    for k in range(max_components):
        label = label_topic(topic_word_lists[k], topic_examples[k], ctx_points=ctx_points)
        topic_labels[k] = label or f"Topic_{k}"
        print(f"✓ Labeled [{issue}] Topic {k} → {topic_labels[k]}")

    # Output per-record affinities
    out_path = os.path.join(OUTPUT_DIR, f"{issue.lower().replace(' ', '_')}_affinities.jsonl")
    with open(out_path, "w", encoding="utf-8") as out_f:
        for rec, row in zip(records, W):
            affinity = {topic_labels[i]: float(round(weight, 6)) for i, weight in enumerate(row)}
            rec_out = {**rec, "issue_topic_affinities": affinity}
            out_f.write(json.dumps(rec_out) + "\n")

    print(f"✅ Saved topic affinities for {len(records)} '{issue}' responses → {out_path}")
