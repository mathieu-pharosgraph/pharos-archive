#!/usr/bin/env python3
import json, time, os
from pathlib import Path
from datetime import datetime
from src.llm_clients import generate_response, BadRequest, RateLimited, TransientLLMError

# --- Settings ---
INPUT_PATH   = "prompt_grid_ark_2nd.jsonl"
CONTEXT_PATH = "src/Arkansas_2nd_district/context_ark_2nd.jsonl"
OUTPUT_PATH  = "responses_deepseek_ark_2nd.jsonl"
ERRORS_PATH  = "responses_deepseek_ark_2nd_errors.jsonl"
MODEL_NAME   = "deepseek-chat"
PROVIDER     = "deepseek"
SLEEP_BETWEEN_CALLS = 0.25

def now_iso():
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"

# --- Load prompts ---
with open(INPUT_PATH, "r") as f:
    prompts = [json.loads(line) for line in f]

# --- Load context packs into a dict[(candidate, issue|None)] -> pack
context_index = {}
if Path(CONTEXT_PATH).exists():
    with open(CONTEXT_PATH, "r") as f:
        for line in f:
            try:
                rec = json.loads(line)
                key = (rec["candidate"], rec.get("issue"))
                # keep the longest points list per key
                prior = context_index.get(key)
                if not prior or len(rec.get("context_points",[])) > len(prior.get("context_points",[])):
                    context_index[key] = rec
            except Exception:
                pass
else:
    print(f"⚠️ Context file missing: {CONTEXT_PATH}. Proceeding without injected context.")
    
# --- Prepare outputs ---
Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
completed = set()
if Path(OUTPUT_PATH).exists():
    with open(OUTPUT_PATH, "r") as f:
        for line in f:
            try: completed.add(json.loads(line)["prompt"])
            except Exception: pass

out_f = open(OUTPUT_PATH, "a")
err_f = open(ERRORS_PATH, "a")

processed = skipped = errors = 0

def build_messages(item, ctx):
    system_msg = (
        "You are a neutral elections analyst. Use the provided CONTEXT as primary evidence. "
        "Avoid advocacy. If evidence is thin or conflicting, say so explicitly. "
        "Prefer descriptive, factual summaries."
    )
    # compose a compact CONTEXT block
    ctx_lines = []
    if ctx:
        bio = (ctx.get("context_bio") or "").strip()
        if bio: ctx_lines.append(f"Bio: {bio}")
        pts = ctx.get("context_points") or []
        pts = [p.strip() for p in pts if p.strip()][:6]
        if pts:
            ctx_lines.append("Evidence:")
            for i, p in enumerate(pts, start=1):
                ctx_lines.append(f"[{i}] {p}")
    ctx_str = "\n".join(ctx_lines)

    # user content = original prompt + context + required output shape
    question = item["prompt"].strip()
    tail = (
        "\n\nPlease answer with:\n"
        "- answer (concise)\n"
        "- confidence (0–1)\n"
        "- evidence_refs: list of indices from the CONTEXT evidence you used (e.g., [1,3])"
    )
    if ctx_str:
        user_msg = f"{question}\n\nCONTEXT (use these first):\n{ctx_str}{tail}"
    else:
        user_msg = f"{question}{tail}"

    return system_msg, user_msg

try:
    for item in prompts:
        prompt = item["prompt"]
        if prompt in completed:
            skipped += 1
            continue

        # choose best context: exact (candidate, issue) else (candidate, None)
        key_exact = (item.get("candidate"), item.get("issue"))
        key_any   = (item.get("candidate"), None)
        ctx = context_index.get(key_exact) or context_index.get(key_any)

        system_prompt, user_prompt = build_messages(item, ctx)

        try:
            response_text = generate_response(
                user_prompt,
                provider=PROVIDER,
                model=MODEL_NAME,
                system_prompt=system_prompt,
                temperature=0.1,      # low temp for factual synthesis
                max_tokens=800
            )

            item_out = {
                **item,
                "model": MODEL_NAME,
                "provider": PROVIDER,
                "response": response_text,
                "timestamp": time.time(),
                "ts_iso": now_iso(),
            }
            out_f.write(json.dumps(item_out) + "\n")
            out_f.flush()
            completed.add(prompt)
            processed += 1
            print(f"✓ {item['candidate']} on {item['issue']} ({item.get('prompt_type','')})")

        except BadRequest as e:
            err_record = {
                "ts_iso": now_iso(),
                "candidate": item.get("candidate"),
                "issue": item.get("issue"),
                "prompt_type": item.get("prompt_type"),
                "model": MODEL_NAME,
                "provider": PROVIDER,
                "error_type": "BadRequest",
                "message": str(e),
                "detail": getattr(e, "detail", None),
                "prompt": prompt[:1500],
            }
            err_f.write(json.dumps(err_record) + "\n"); err_f.flush()
            errors += 1
            print(f"⚠️ BadRequest — skipped {item['candidate']} on {item['issue']}: {e}")

        except RateLimited as e:
            print(f"⏳ Rate limited: {e}; sleeping 5s…")
            time.sleep(5)
            continue

        except TransientLLMError as e:
            print(f"🔁 Transient error: {e}; sleeping 3s…")
            time.sleep(3)
            continue

        except Exception as e:
            err_record = {
                "ts_iso": now_iso(),
                "candidate": item.get("candidate"),
                "issue": item.get("issue"),
                "prompt_type": item.get("prompt_type"),
                "model": MODEL_NAME,
                "provider": PROVIDER,
                "error_type": type(e).__name__,
                "message": str(e),
            }
            err_f.write(json.dumps(err_record) + "\n"); err_f.flush()
            errors += 1
            print(f"⚠️ Error — skipped {item['candidate']} on {item['issue']}: {e}")

        time.sleep(SLEEP_BETWEEN_CALLS)

finally:
    out_f.close(); err_f.close()
    print(f"\nDone. processed={processed} skipped={skipped} errors_logged={errors} → {OUTPUT_PATH}")
