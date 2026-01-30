import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from openai import OpenAI
from tenacity import retry, wait_exponential, stop_after_attempt
from dotenv import load_dotenv
import os
import random

# --- Setup ---
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

INPUT_PATH = "analyzed_with_roles_nyc.jsonl"
OUTPUT_DIR = "issue_topic_affinities_nyc"
TOPIC_COUNT = 6
TOP_WORDS = 10
EXAMPLES_PER_TOPIC = 3
ISSUES = [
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

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- LLM topic labeling with retry logic ---
@retry(wait=wait_exponential(min=1, max=8), stop=stop_after_attempt(4))
def label_topic(words, excerpts):
    prompt = (
        f"The following topic contains top words: {', '.join(words)}\n"
        f"Here are example summaries:\n"
        + "\n---\n".join(excerpts)
        + "\n\nWhat label best describes this topic? Respond with a concise phrase. You are labeling topics in political discourse. Avoid naming specific individuals. Use abstract labels like 'Border Security' or 'Legal Immigration Reform'."
    )
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are a political analyst naming topics from media narratives."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3,
        max_tokens=20
    )
    return response.choices[0].message.content.strip()

# --- Process each issue ---
with open(INPUT_PATH) as f:
    all_records = [json.loads(line) for line in f]

for issue in ISSUES:
    records = [r for r in all_records if r["issue"] == issue]
    if not records:
        continue

    texts = [r["response"] for r in records]

    # TF-IDF and NMF
    vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
    X = vectorizer.fit_transform(texts)
    nmf = NMF(n_components=TOPIC_COUNT, random_state=42)
    W = nmf.fit_transform(X)
    H = nmf.components_
    feature_names = vectorizer.get_feature_names_out()

    # Top words per topic
    topic_word_lists = []
    for topic_idx, topic in enumerate(H):
        top_words = [feature_names[i] for i in topic.argsort()[:-TOP_WORDS - 1:-1]]
        topic_word_lists.append(top_words)
        print(f"\n[{issue}] Topic {topic_idx}: {', '.join(top_words)}")

    # Excerpts per topic
    topic_examples = {}
    for topic_idx in range(TOPIC_COUNT):
        top_doc_indices = np.argsort(W[:, topic_idx])[::-1][:EXAMPLES_PER_TOPIC]
        topic_examples[topic_idx] = [texts[i] for i in top_doc_indices]

    # LLM topic labeling
    topic_labels = {}
    for i, (words, excerpts) in enumerate(topic_examples.items()):
        label = label_topic(topic_word_lists[i], excerpts)
        topic_labels[i] = label
        print(f"✓ Labeled [{issue}] Topic {i} → {label}")

    # Output per-record affinities
    output_path = os.path.join(OUTPUT_DIR, f"{issue.lower().replace(' ', '_')}_affinities.jsonl")
    with open(output_path, "w") as out_f:
        for rec, row in zip(records, W):
            affinity_dict = {
                topic_labels[i]: round(weight, 4)
                for i, weight in enumerate(row)
            }
            rec["issue_topic_affinities"] = affinity_dict
            out_f.write(json.dumps(rec) + "\n")

    print(f"✅ Saved topic affinities for {len(records)} '{issue}' responses → {output_path}")
