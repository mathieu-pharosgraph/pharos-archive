#!/usr/bin/env python3
import os, json, argparse, re, json as _json, traceback
from pathlib import Path

from _common import load_race_config, ensure_dir, now_stamp, write_jsonl, add_project_root

add_project_root()

from src.llm_clients import generate_response, BadRequest, RateLimited, TransientLLMError

PROMPT = """You are a neutral elections analyst.
Given the race context and a list of possible issues, select and RANK the TOP {k} issues
that will be most important for this race's voters and media narrative.

Return ONLY valid JSON in this exact format:
{{
  "ranked_issues": [
    {{"issue": "<exact string from the provided list>", "rank": 1, "rationale": "<why this matters now>", "score": 0.0}},
    {{"issue": "<...>", "rank": 2, "rationale": "<...>", "score": 0.0}}
  ],
  "top_issues": ["<issue #1>", "<issue #2>", "..."]  // same items as ranked_issues, ordered by rank
}}

Guidelines:
- Rank strictly (1 = most important). Return at most {k} items.
- "issue" MUST match exactly one of the provided options (no new wording).
- "rationale" = 1–2 sentences; be specific about current drivers (events, salience, policy).
- "score" (optional) = confidence/salience [0.0, 1.0].

Race context:
{context}

Candidate field (for reference): {cands}

Issues to choose from:
{issues}
"""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="src/new_race_pipes/configs/races.yaml")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--stamp", default=None, help="timestamp folder (YYYYMMDD_HHMMSS); default: create new")
    args = ap.parse_args()

    race = load_race_config(args.config, args.race_id)

    stamp = args.stamp or now_stamp()
    outdir = Path(args.out_root) / race["id"] / stamp
    ensure_dir(outdir)

    prompt = PROMPT.format(
        k=args.k,
        context=race["context"],
        cands=", ".join(race["candidates"]),
        issues="\n".join(f"- {i}" for i in race["issues_20"])
    )

    # -------------------- LLM call with robust logging --------------------
    resp = ""
    try:
        resp = generate_response(
            prompt,
            provider=race["llm"]["provider"],
            model=race["llm"]["model"],
            system_prompt=("Return only valid JSON. Do not include prose, backticks, or comments. "
               "If uncertain, still rank best-effort using the provided issues list and mark rationale as 'uncertain'."),
            temperature=0.3,
            max_tokens=800,
        )

        # Save raw on success
        (outdir / "selected_issues_raw.txt").write_text(resp, encoding="utf-8")
        print("📄 wrote raw LLM output →", outdir / "selected_issues_raw.txt")

    except Exception as e:
        # Save structured error for debugging
        err_payload = {
            "error": str(e),
            "traceback": traceback.format_exc(),
            "provider": race["llm"]["provider"],
            "model": race["llm"]["model"],
            "k": int(args.k),
            "prompt_first_1200": prompt[:1200],
        }
        (outdir / "selected_issues_error.json").write_text(
            _json.dumps(err_payload, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        print("❗ wrote LLM error log →", outdir / "selected_issues_error.json")
        raise
    # ---------------------------------------------------------------------

    # Parse JSON object from raw (first {...})
    m = re.search(r"\{[\s\S]*\}", resp or "")
    obj = {"ranked_issues": [], "top_issues": []}
    if m:
        try:
            obj = _json.loads(m.group(0))
        except Exception:
            pass

    # Normalize ranked list
    ranked = obj.get("ranked_issues") or []
    clean = []
    for it in ranked:
        if isinstance(it, dict) and isinstance(it.get("issue"), str):
            try:
                rnk = int(it.get("rank"))
            except Exception:
                rnk = 999
            clean.append({
                "issue": it["issue"].strip(),
                "rank": rnk,
                "rationale": str(it.get("rationale", "")).strip(),
                "score": float(it.get("score", 0.0)) if str(it.get("score", "")).strip() != "" else 0.0
            })
    clean.sort(key=lambda x: x["rank"])

    # Legacy ordered list
    top_list = [x["issue"] for x in clean][:int(args.k)]

    # Write outputs
    (outdir / "selected_issues_ranked.json").write_text(
        json.dumps({"ranked_issues": clean}, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    (outdir / "selected_issues.json").write_text(
        json.dumps({"top_issues": top_list}, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"✓ {race['id']} → ranked={len(clean)}; wrote selected_issues_ranked.json and selected_issues.json (stamp={stamp})")
    print(outdir)

if __name__ == "__main__":
    main()
