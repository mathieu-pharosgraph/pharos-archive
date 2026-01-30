#!/usr/bin/env python3
import os, json, time, argparse, re
from pathlib import Path

from _common import (
    load_race_config, ensure_dir, now_stamp, load_context_index,
    add_project_root
)

add_project_root()

from src.llm_clients import generate_response, BadRequest, RateLimited, TransientLLMError

# -------------------- helpers --------------------

def now_iso():
    from datetime import datetime, timezone
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"

def build_messages(item, ctx):
    system_msg = (
        "You are a neutral elections analyst. Use the provided CONTEXT as primary evidence. "
        "Rely on your general knowledge if context is thin. Avoid advocacy. "
        "If uncertain, state uncertainty and give best-effort synthesis; do not reply 'NA' unless absolutely necessary."
    )
    ctx_lines = []
    if ctx:
        bio = (ctx.get("context_bio") or "").strip()
        if bio:
            ctx_lines.append(f"Bio: {bio}")
        pts = ctx.get("context_points") or []
        pts = [p.strip() for p in pts if p and str(p).strip()][:6]
        if pts:
            ctx_lines.append("Evidence:")
            for i, p in enumerate(pts, start=1):
                ctx_lines.append(f"[{i}] {p}")
    ctx_str = "\n".join(ctx_lines)

    question = item["prompt"].strip()
    tail = (
        "\n\nPlease answer with:\n"
        "- answer (concise)\n"
        "- confidence (0–1)\n"
        "- evidence_refs: list of indices from the CONTEXT evidence you used (e.g., [1,3])"
    )
    user_msg = f"{question}\n\nCONTEXT (use these first):\n{ctx_str}{tail}" if ctx_str else f"{question}{tail}"
    return system_msg, user_msg

def synthesize_context_with_llm(candidate: str, issue: str, race_label: str, race_context: str, hints: list[str],
                                provider: str, model: str) -> dict:
    """
    Returns {"candidate":..., "issue":..., "context_bio":"", "context_points":[...]}
    using only LLM knowledge + YAML race context + optional issue hints.
    """
    system_msg = (
        "You are a neutral elections analyst. Return JSON only (no prose/backticks). "
        "Rely on your general knowledge; do not browse."
    )
    prompt = (
        f"Race: {race_label}\n"
        f"Context: {race_context}\n"
        f"Candidate: {candidate}\n"
        f"Issue: {issue}\n"
        f"Issue hints (optional): {', '.join(hints or [])}\n\n"
        "Task: Provide 3–6 concise, neutral bullets (context_points) summarizing well-known public positions "
        "or portrayals relevant to this candidate on this issue. If knowledge is uncertain, include one 'uncertainty' bullet.\n"
        "Return ONLY JSON like:\n"
        "{\n"
        '  "context_bio": "",\n'
        '  "context_points": ["...", "..."]\n'
        "}\n"
    )
    raw = generate_response(
        prompt,
        provider=provider,
        model=model,
        system_prompt=system_msg,
        temperature=0.2,
        max_tokens=500
    ).strip()

    m = re.search(r"\{[\s\S]*\}", raw)
    obj = {"context_bio": "", "context_points": []}
    if m:
        try:
            obj = json.loads(m.group(0))
        except Exception:
            pass

    pts = obj.get("context_points") or []
    clean = []
    for p in pts:
        p = str(p).strip()
        if p and p.lower() not in {"na", "n/a"}:
            clean.append(p)
        if len(clean) >= 6:
            break

    return {
        "candidate": candidate,
        "issue": issue,
        "context_bio": str(obj.get("context_bio", "")).strip(),
        "context_points": clean
    }

# -------------------- main --------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="src/new_race_pipes/configs/races.yaml")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--stamp", default=None)
    ap.add_argument("--sleep", type=float, default=0.25)
    args = ap.parse_args()

    # load race config & hints
    race_cfg = load_race_config(args.config, args.race_id)

    ISSUE_HINTS = race_cfg.get("issue_hints", {}) or {}
    RACE_CONTEXT = race_cfg.get("context", "")
    RACE_LABEL = race_cfg.get("label", args.race_id)

    stamp = args.stamp or now_stamp()
    outdir = Path(args.out_root) / args.race_id / stamp
    ensure_dir(outdir)

    # load prompt grid
    prompt_path = outdir / "prompt_grid.jsonl"
    assert prompt_path.exists(), f"Missing {prompt_path}. Run step 1 first."
    prompts = [json.loads(l) for l in prompt_path.read_text().splitlines() if l.strip()]

    # load context packs (primary)
    ctx_index = load_context_index(race_cfg.get("context_glob", ""))

    # generated context cache within this run
    generated_ctx_path = outdir / "context_generated.jsonl"
    generated_keys = set()
    if generated_ctx_path.exists():
        for line in generated_ctx_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                generated_keys.add((r.get("candidate"), r.get("issue")))
            except Exception:
                pass
    gen_ctx_f = open(generated_ctx_path, "a", encoding="utf-8")

    # outputs
    out_file = outdir / "responses.jsonl"
    err_file = outdir / "responses_errors.jsonl"
    done = set()
    if out_file.exists():
        for l in out_file.read_text().splitlines():
            try:
                done.add(json.loads(l)["prompt"])
            except Exception:
                pass
    out_f = open(out_file, "a", encoding="utf-8")
    err_f = open(err_file, "a", encoding="utf-8")

    processed = skipped = errors = 0

    try:
        for item in prompts:
            if item["prompt"] in done:
                skipped += 1
                continue

            # pick context: exact candidate+issue pack, fallback candidate-only, else synthesize via LLM using YAML
            key_exact = (item.get("candidate"), item.get("issue"))
            key_any   = (item.get("candidate"), None)
            ctx = ctx_index.get(key_exact) or ctx_index.get(key_any)

            if not ctx:
                hints = ISSUE_HINTS.get(item.get("issue"), [])
                key = (item.get("candidate"), item.get("issue"))
                if key not in generated_keys:
                    syn = synthesize_context_with_llm(
                        candidate=item.get("candidate"),
                        issue=item.get("issue"),
                        race_label=RACE_LABEL,
                        race_context=RACE_CONTEXT,
                        hints=hints,
                        provider=race_cfg["llm"]["provider"],
                        model=race_cfg["llm"]["model"]
                    )
                    gen_ctx_f.write(json.dumps(syn, ensure_ascii=False) + "\n"); gen_ctx_f.flush()
                    generated_keys.add(key)
                    ctx = syn
                else:
                    # read it back
                    with open(generated_ctx_path, "r", encoding="utf-8") as f:
                        for line in f:
                            try:
                                r = json.loads(line)
                                if (r.get("candidate"), r.get("issue")) == key:
                                    ctx = r
                                    break
                            except Exception:
                                pass

            system_prompt, user_prompt = build_messages(item, ctx)

            try:
                txt = generate_response(
                    user_prompt,
                    provider=race_cfg["llm"]["provider"],
                    model=race_cfg["llm"]["model"],
                    system_prompt=system_prompt,
                    temperature=0.1,
                    max_tokens=800
                )
                rec = {
                    **item,
                    "race_id": args.race_id,
                    "model": race_cfg["llm"]["model"],
                    "provider": race_cfg["llm"]["provider"],
                    "response": txt,
                    "timestamp": time.time(),
                    "ts_iso": now_iso(),
                }
                out_f.write(json.dumps(rec) + "\n"); out_f.flush()
                done.add(item["prompt"])
                processed += 1
                print(f"✓ {item['candidate']} on {item.get('issue')} ({item.get('prompt_type')})")

            except BadRequest as e:
                err_f.write(json.dumps({
                    "ts_iso": now_iso(),
                    "error_type": "BadRequest",
                    "msg": str(e),
                    "prompt": item["prompt"][:1000]
                }) + "\n"); err_f.flush()
                errors += 1
                print(f"⚠️ BadRequest: {e}")

            except RateLimited as e:
                print(f"⏳ Rate limited: {e}; sleeping 5s…")
                time.sleep(5)
                continue

            except TransientLLMError as e:
                print(f"🔁 Transient error: {e}; sleeping 3s…")
                time.sleep(3)
                continue

            except Exception as e:
                err_f.write(json.dumps({
                    "ts_iso": now_iso(),
                    "error_type": type(e).__name__,
                    "msg": str(e)
                }) + "\n"); err_f.flush()
                errors += 1
                print(f"⚠️ Error: {e}")

            time.sleep(args.sleep)

    finally:
        out_f.close(); err_f.close(); gen_ctx_f.close()

    print(f"Done: processed={processed} skipped={skipped} errors={errors} → {out_file}")

if __name__ == "__main__":
    main()
