import os, json, glob, time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import sys
import tempfile
import pandas as pd



BA_TZ = ZoneInfo("America/Argentina/Buenos_Aires")


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmpp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmpp, path)  # atomic rename
    finally:
        try:
            if os.path.exists(tmpp):
                os.remove(tmpp)
        except Exception:
            pass

def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    atomic_write_bytes(Path(path), text.encode(encoding))

def add_project_root():
    """Ensure repo root (parent of 'src') is on sys.path."""
    here = Path(__file__).resolve()
    # .../src/new_race_pipes/_common.py -> repo root is two levels up from 'src'
    root = here.parents[2]  # repo root containing 'src'
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

        
def now_stamp():
    # timestamp for folder names, local to BA
    return datetime.now(BA_TZ).strftime("%Y%m%d_%H%M%S")

def ensure_dir(p: str | Path):
    Path(p).mkdir(parents=True, exist_ok=True)

def load_yaml(path: str | Path):
    import yaml
    with open(path, "r") as f:
        return yaml.safe_load(f)

def load_context_index(context_glob: str):
    """Index context packs as dict[(candidate, issue|None)] -> best pack"""
    idx = {}
    for fp in glob.glob(context_glob or ""):
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    key = (rec.get("candidate"), rec.get("issue"))
                    prior = idx.get(key)
                    if not prior or len(rec.get("context_points",[])) > len(prior.get("context_points",[])):
                        idx[key] = rec
                except Exception:
                    pass
    return idx

def write_jsonl(path: str | Path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def read_jsonl(path: str | Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if line:
                yield json.loads(line)

def load_yaml(path: str | Path):
    import yaml
    with open(path, "r") as f:
        return yaml.safe_load(f)

def load_race_config(config: str | Path, race_id: str) -> dict:
    """
    Load a single race config, supporting three patterns:

    1) config is a directory: use <config>/<race_id>.yaml
    2) config is a YAML with top-level 'races': list[...] → match by id
    3) config is a single-race YAML: just return it (optionally validate id)
    """
    p = Path(config)

    # (1) Directory of per-race configs
    if p.is_dir():
        fp = p / f"{race_id}.yaml"
        if not fp.exists():
            raise FileNotFoundError(f"No YAML for race_id={race_id} under {p} (expected {fp}).")
        cfg = load_yaml(fp)
        cfg_id = cfg.get("id")
        if cfg_id and cfg_id != race_id:
            raise ValueError(f"Config {fp} has id={cfg_id}, expected {race_id}.")
        return cfg

    # (2) Single YAML file
    cfg = load_yaml(p)

    # 2a: old-style multi-race
    races = cfg.get("races")
    if isinstance(races, list):
        for r in races:
            if r.get("id") == race_id:
                return r
        raise KeyError(f"race_id={race_id} not found in {p}")

    # 2b: single-race YAML
    cfg_id = cfg.get("id")
    if cfg_id and cfg_id != race_id:
        raise ValueError(f"Config {p} has id={cfg_id}, expected {race_id}.")
    return cfg

# prompt templates (same as your originals)
PROMPT_TEMPLATES = [
    ("framing",      "How is {candidate} portrayed in debates about {issue}? If you have no knowledge of this candidate or cannot find clear portrayals, respond with 'NA'."),
    ("voter_pov",    "From a swing voter's perspective, how compelling is {candidate} on the issue of {issue}? If the candidate has no clear public position or presence on this issue, respond with 'NA'."),
    ("moral",        "What moral values underpin {candidate}'s stance on {issue}? If the candidate has no known public stance, respond with 'NA'."),
    ("contrastive",  "How does {candidate}'s stance on {issue} compare to others in their party? If no public information is available about their stance, respond with 'NA'."),
    ("salience",     "What does the public know about {candidate}'s position on {issue}? If nothing is publicly known or discussed, respond with 'NA'."),
]
CANDIDATE_ONLY_TEMPLATES = [
    ("top_issues", "What are the top 10 political issues most commonly associated with {candidate} in public discourse? If the candidate has no clear public profile, respond with 'NA'.")
]

def drop_invalid_blocks(df: pd.DataFrame, *, context: str = "") -> pd.DataFrame:
    """
    Drop Census Block Groups that are non-inhabited or water-only,
    using ONLY columns that are known to exist in our CBG file.

    Rules (based on actual schema):
      - total_pop > 0
      - bg_land_area > 0

    We explicitly do NOT filter on total_votes or turnout.
    """

    before = len(df)
    keep = pd.Series(True, index=df.index)

    # --- Population filter ---
    if "total_pop" in df.columns:
        pop = pd.to_numeric(df["total_pop"], errors="coerce").fillna(0)
        keep &= pop > 0

    # --- Land-area filter ---
    if "bg_land_area" in df.columns:
        land = pd.to_numeric(df["bg_land_area"], errors="coerce").fillna(0)
        keep &= land > 0

    out = df.loc[keep].copy()
    dropped = before - len(out)

    if dropped > 0:
        tag = f"[{context}] " if context else ""
        print(f"{tag}Filtered out {dropped:,} / {before:,} blocks (pop<=0 or land_area<=0)")

    return out
