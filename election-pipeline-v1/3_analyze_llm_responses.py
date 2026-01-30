#!/usr/bin/env python3
import json, argparse, os, tempfile
from pathlib import Path
import spacy
from sentence_transformers import SentenceTransformer, util
from collections import Counter
from typing import List, Dict

# Load once
nlp = spacy.load("en_core_web_sm")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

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
FRAME_PROTOS = {
    "protectionism":    "Using trade barriers or tariffs to protect domestic industry",
    "economic growth":  "Promoting economic expansion, job creation, and private enterprise",
    "corruption":       "Engaging in unethical or illegal activities for personal gain",
    "freedom":          "Emphasizing individual rights, liberties, and protection from government overreach",
    "inequality":       "Describing disparities in wealth, opportunity, or rights",
    "security":         "Prioritizing defense, safety, and protection against threats",
    "trust":            "Concern with reliability, honesty, and institutional credibility",
    "greed":            "Framing actors as driven by selfish economic motives",
    "entitlement":      "Portraying demands as undeserved or excessive",
    "accountability":   "Focusing on blame, transparency, or consequences",
    "globalism":        "Highlighting international cooperation or influence",
    "national pride":   "Appeals to patriotism, identity, or sovereignty",
}

MORAL_PROTOS = {
    "care":        "Protecting others and showing compassion",
    "harm":        "Causing injury, suffering, or pain",
    "fairness":    "Upholding justice, equality, and fairness",
    "cheating":    "Gaining advantage through dishonest or unfair means",
    "loyalty":     "Faithfulness to one's group, nation, or allies",
    "betrayal":    "Breaking trust or allegiance to one's group or cause",
    "authority":   "Respecting leadership, tradition, and social hierarchy",
    "subversion":  "Opposing or undermining legitimate authority",
    "sanctity":    "Valuing purity, cleanliness, and sacredness",
    "degradation": "Violating what is considered pure, sacred, or honorable",
}
frame_protos = {k: embedder.encode(v, convert_to_tensor=True) for k, v in FRAME_PROTOS.items()}
moral_protos = {k: embedder.encode(v, convert_to_tensor=True) for k, v in MORAL_PROTOS.items()}

def extract_terms(text: str): 
    doc = nlp(text)
    return [t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop]

def match_lexicon(terms, lex): 
    return {lab: sum(t in kws for t in terms) for lab, kws in lex.items() if any(t in kws for t in terms)}

def match_semantic_scores(text: str, protos: Dict[str, any]):
    vec = embedder.encode(text, convert_to_tensor=True)
    return {lab: round(util.cos_sim(vec, p).item(), 4) for lab,p in protos.items()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    args = ap.parse_args()

    base = Path(args.out_root)/args.race_id/args.stamp
    inp = base/"responses.jsonl"
    out = base/"analyzed_responses.jsonl"
    assert inp.exists(), f"Missing {inp}. Run step 2 first."

    rows_out = []
    for rec in (json.loads(l) for l in inp.read_text().splitlines() if l.strip()):
        txt = (rec.get("response") or "").strip()
        if txt.upper() in {"NA","N/A","UNKNOWN",""}: 
            continue
        terms = extract_terms(txt)
        outrec = rec.copy()
        outrec["matched_frames_lexical"] = list(match_lexicon(terms, FRAME_LEXICON).keys())
        outrec["matched_frames_lexical_scores"] = match_lexicon(terms, FRAME_LEXICON)
        outrec["matched_frames_semantic_scores"] = match_semantic_scores(txt, frame_protos)
        outrec["matched_moral_foundations_lexical"] = list(match_lexicon(terms, MORAL_LEXICON).keys())
        outrec["matched_moral_foundations_lexical_scores"] = match_lexicon(terms, MORAL_LEXICON)
        outrec["matched_moral_foundations_semantic_scores"] = match_semantic_scores(txt, moral_protos)
        rows_out.append(outrec)
        print(f"✓ Analyzed {outrec.get('candidate')} / {outrec.get('issue')} ({outrec.get('prompt_type')})")

    with open(out, "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"✓ Saved {len(rows_out)} → {out}")

if __name__ == "__main__":
    main()
