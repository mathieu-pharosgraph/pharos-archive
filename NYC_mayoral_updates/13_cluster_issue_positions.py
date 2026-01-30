# src/Arkansas_2nd_district/7_issue_position_clustering_deepseek.py
import os, json, re
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
from openai import OpenAI  # DeepSeek is OpenAI-compatible

# ========= env & client =========
ENV_PATH = os.getenv("SECRETS_PATH", "src/secret.env")
_ = load_dotenv(ENV_PATH) or load_dotenv(find_dotenv(usecwd=True))

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise RuntimeError("DEEPSEEK_API_KEY missing. Put it in src/secret.env or export it.")

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")
MODEL = "deepseek-chat"

# ========= paths =========
INPUT_PATH = Path("outputs/issue_position_options_ark_2nd.json")
OUTPUT_PATH = Path("outputs/issue_position_clusters_ark_2nd.json")

# ========= JSON extraction =========
def parse_json_array(text: str) -> list:
    if not text:
        return []
    t = text.strip()
    # direct parse
    if t.startswith("[") and t.endswith("]"):
        try:
            obj = json.loads(t)
            return obj if isinstance(obj, list) else []
        except Exception:
            pass
    # fallback: first [...] non-greedy
    m = re.search(r"\[[\s\S]*?\]", t)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, list) else []
        except Exception:
            return []
    return []

# ========= retry helpers =========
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

@retry(
    wait=wait_exponential(min=1, max=10),
    stop=stop_after_attempt(4),
    retry=retry_if_exception_type((RateLimited, TransientLLMError)),
    reraise=True,
)
def call_llm(prompt: str) -> str:
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "Return ONLY valid JSON (a list). No markdown, no explanation."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=700,  # DeepSeek uses max_tokens
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        _classify_exc(e)

# ========= prompt builder (escape braces in f-strings) =========
def build_clustering_prompt(issue: str, positions: list[dict]) -> str:
    descriptions = "\n".join([f"- {pos.get('label','').strip()}: {pos.get('summary','').strip()}" for pos in positions])
    return (
        f"You are given a list of policy positions on the issue of '{issue}'.\n"
        "Group these into 3 to 5 distinct clusters based on substantive similarities in policy goals.\n\n"
        "For each cluster, return:\n"
        "- cluster_label: e.g., 'progressive', 'centrist', 'conservative'\n"
        "- cluster_summary: a short 1–2 sentence explanation\n"
        "- includes: list of the original position labels in this cluster\n\n"
        f"Positions:\n{descriptions}\n\n"
        "Return format:\n"
        "[\n"
        "  {{\n"
        '    "cluster_label": "...",\n'
        '    "cluster_summary": "...",\n'
        '    "includes": ["..."]\n'
        "  }}\n"
        "]"
    )

# ========= main =========
def main():
    with INPUT_PATH.open() as f:
        issue_position_map = json.load(f)

    clustered_outputs = {}

    for issue, positions in issue_position_map.items():
        if not positions:
            clustered_outputs[issue] = []
            continue

        prompt = build_clustering_prompt(issue, positions)
        print(f"\n⏳ Clustering positions for issue: {issue}")

        try:
            raw = call_llm(prompt)
            parsed = parse_json_array(raw)
            if not parsed:
                print(f"⚠️  Empty/invalid JSON for '{issue}' — writing [].")
                parsed = []
            # normalize includes to labels only (strings), drop empties
            norm = []
            for c in parsed:
                if isinstance(c, dict):
                    lab = str(c.get("cluster_label", "")).strip()
                    summ = str(c.get("cluster_summary", "")).strip()
                    inc = c.get("includes", [])
                    if isinstance(inc, list):
                        inc = [str(x).strip() for x in inc if str(x).strip()]
                    norm.append({"cluster_label": lab, "cluster_summary": summ, "includes": inc})
            clustered_outputs[issue] = norm
        except Exception as e:
            print(f"❌ Failed to cluster '{issue}': {e}")
            clustered_outputs[issue] = []

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w") as f:
        json.dump(clustered_outputs, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Saved clustered issue positions to: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
