import json
import spacy
from pathlib import Path
from collections import Counter
from typing import List, Dict
from sentence_transformers import SentenceTransformer, util

# --- Load NLP model ---
nlp = spacy.load("en_core_web_sm")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# --- Extended frame lexicon and prototypes ---
FRAME_LEXICON = {
    "protectionism": ["tariff", "shield", "trade war"],
    "economic growth": ["jobs", "investment", "entrepreneurship"],
    "corruption": ["bribe", "scandal", "misconduct"],
    "freedom": ["liberty", "rights", "freedom"],
    "inequality": ["unequal", "gap", "disparity"],
    "security": ["threat", "border", "protection", "safety"],
    "trust": ["credibility", "faith", "confidence"],
    "greed": ["profit", "exploit", "selfish"],
    "entitlement": ["owed", "demand", "expectation"],
    "accountability": ["responsible", "blame", "hold"],
    "globalism": ["international", "global", "multilateral"],
    "national pride": ["patriotism", "flag", "country"]
}


MORAL_LEXICON = {
    "care": ["protect", "compassion", "nurture", "suffering"],
    "harm": ["hurt", "injure", "abuse", "violence"],
    "fairness": ["fair", "justice", "equality", "integrity"],
    "cheating": ["exploit", "greed", "cheating", "unfair"],
    "loyalty": ["patriot", "allegiance", "devotion", "us"],
    "betrayal": ["betray", "traitor", "turncoat", "disloyal"],
    "authority": ["obedience", "tradition", "hierarchy", "order"],
    "subversion": ["undermine", "disrupt", "rebel", "defy"],
    "sanctity": ["pure", "sacred", "clean", "holy"],
    "degradation": ["corrupt", "pollute", "dirty", "shame"]
}




# --- Prototypes (descriptions to be embedded) ---

FRAME_PROTOTYPES = {
    "protectionism": "Using trade barriers or tariffs to protect domestic industry",
    "economic growth": "Promoting economic expansion, job creation, and private enterprise",
    "corruption": "Engaging in unethical or illegal activities for personal gain",
    "freedom": "Emphasizing individual rights, liberties, and protection from government overreach",
    "inequality": "Describing disparities in wealth, opportunity, or rights",
    "security": "Prioritizing defense, safety, and protection against threats",
    "trust": "Concern with reliability, honesty, and institutional credibility",
    "greed": "Framing actors as driven by selfish economic motives",
    "entitlement": "Portraying demands as undeserved or excessive",
    "accountability": "Focusing on blame, transparency, or consequences",
    "globalism": "Highlighting international cooperation or influence",
    "national pride": "Appeals to patriotism, identity, or sovereignty"
}

MORAL_PROTOTYPES = {
    "care": "Protecting others and showing compassion",
    "harm": "Causing injury, suffering, or pain",
    "fairness": "Upholding justice, equality, and fairness",
    "cheating": "Gaining advantage through dishonest or unfair means",
    "loyalty": "Faithfulness to one's group, nation, or allies",
    "betrayal": "Breaking trust or allegiance to one's group or cause",
    "authority": "Respecting leadership, tradition, and social hierarchy",
    "subversion": "Opposing or undermining legitimate authority",
    "sanctity": "Valuing purity, cleanliness, and sacredness",
    "degradation": "Violating what is considered pure, sacred, or honorable"
}

# --- Embed Prototypes ---
frame_protos = {k: embedder.encode(v, convert_to_tensor=True) for k, v in FRAME_PROTOTYPES.items()}
moral_protos = {k: embedder.encode(v, convert_to_tensor=True) for k, v in MORAL_PROTOTYPES.items()}

# --- Helper Functions ---
def extract_terms(text: str) -> List[str]:
    doc = nlp(text)
    return [token.lemma_.lower() for token in doc if token.is_alpha and not token.is_stop]

def match_lexicon(terms: List[str], lexicon: Dict[str, List[str]]) -> Dict[str, int]:
    matched = {}
    for label, keywords in lexicon.items():
        count = sum(term in keywords for term in terms)
        if count > 0:
            matched[label] = count
    return matched

def get_top_n(items: List[str], n: int = 3) -> List[str]:
    counts = Counter(items)
    return [item for item, _ in counts.most_common(n)]

def match_semantic_scores(text: str, prototypes: Dict[str, any]) -> Dict[str, float]:
    vec = embedder.encode(text, convert_to_tensor=True)
    return {label: round(util.cos_sim(vec, proto).item(), 4) for label, proto in prototypes.items()}

# --- Input and Output ---
INPUT_PATH = "responses_gpt4_nyc.jsonl"
OUTPUT_PATH = "analyzed_responses_nyc.jsonl"

with open(INPUT_PATH) as f:
    records = [json.loads(line) for line in f]

with open(OUTPUT_PATH, "w") as f_out:
    for rec in records:
        text = rec["response"].strip().upper()
        if text in {"NA", "N/A", "UNKNOWN", ""}:
            continue

        terms = extract_terms(rec["response"])
        matched_frames_lex = match_lexicon(terms, FRAME_LEXICON)
        matched_morals_lex = match_lexicon(terms, MORAL_LEXICON)

        frame_scores = match_semantic_scores(rec["response"], frame_protos)
        moral_scores = match_semantic_scores(rec["response"], moral_protos)

        rec["matched_frames_lexical"] = list(matched_frames_lex.keys())
        rec["matched_frames_lexical_scores"] = matched_frames_lex
        rec["matched_frames_semantic_scores"] = frame_scores

        rec["matched_moral_foundations_lexical"] = list(matched_morals_lex.keys())
        rec["matched_moral_foundations_lexical_scores"] = matched_morals_lex
        rec["matched_moral_foundations_semantic_scores"] = moral_scores

        f_out.write(json.dumps(rec) + "\n")
        print(f"✓ Analyzed: {rec['candidate']} on {rec['issue']} ({rec['prompt_type']})")

