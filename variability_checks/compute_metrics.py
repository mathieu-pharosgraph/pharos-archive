# compute_metrics.py
# - Computes canonical metrics (as before)
# - Adds replicate stats for search-enabled and fixed-source runs:
#     mean, sd, q025, q975 per metric
# - Computes SNR for key metrics using day-over-day canonical delta vs pooled SD
# - Estimates retrieval share of variance: max(0, 1 - var_fixed/var_search)

import json, pathlib, math, re, hashlib
from collections import Counter, defaultdict
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd

from src.variability_checks.settings import DATA_DIR, TOPICS

EPS = 1e-12
LOOKBACK_NOVEL_DAYS = 3
LOOKBACK_EMERGENCE_DAYS = 7
EMA_WINDOW = 3
EMA_ALPHA = 2 / (EMA_WINDOW + 1)
PROMINENCE_COUNT_THRESHOLD = 2

METRIC_KEYS_SCALAR = [
    "narrative_volatility_index",
    "novel_fact_rate",
    "frame_mix_shift_kl",
    "emergence_count",
]
# Vector metrics kept in per-day JSON for charts; not summarized in CSV.

def normalize(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def domain_from_url(url: str) -> str:
    from urllib.parse import urlparse
    try:
        return re.sub(r"^www\.", "", urlparse(url).netloc)
    except Exception:
        return "unknown"

def jaccard(a: set, b: set) -> float:
    if not a and not b: 
        return 1.0
    return len(a & b) / max(1, len(a | b))

def kl_divergence(p: Dict[str, float], q: Dict[str, float]) -> float:
    keys = set(p) | set(q)
    sp, sq = sum(p.get(k, 0.0) for k in keys), sum(q.get(k, 0.0) for k in keys)
    out = 0.0
    for k in keys:
        pk = (p.get(k, 0.0) / sp) if sp > 0 else 0.0
        qk = (q.get(k, 0.0) / sq) if sq > 0 else 0.0
        if pk <= 0: 
            continue
        out += pk * math.log((pk + EPS) / (qk + EPS))
    return float(out)

def titles_set(day_obj: Dict[str, Any]) -> set:
    return {normalize(x.get("title", "")) for x in day_obj.get("top_narratives", []) if x.get("title")}

def collect_events_keys(day_obj: Dict[str, Any]) -> set:
    keys = set()
    for ev in day_obj.get("events", []) or []:
        head = normalize(ev.get("headline", ""))
        dom = domain_from_url(ev.get("source_url", ""))
        if not head:
            continue
        keys.add(hashlib.md5(f"{dom}::{head}".encode()).hexdigest())
    return keys

def extract_frame_share(day_obj: Dict[str, Any]) -> Dict[str, float]:
    m = day_obj.get("metrics", {}) or {}
    fs = m.get("frame_share")
    if isinstance(fs, dict) and sum(fs.values()) > 0:
        return {k: float(v) for k, v in fs.items()}
    # derive from narratives when explicit shares absent
    c = Counter()
    for n in day_obj.get("top_narratives", []) or []:
        f = n.get("frame")
        if isinstance(f, str) and f:
            c[f] += 1
    tot = sum(c.values())
    return {k: v / tot for k, v in c.items()} if tot else {}

def tone_map(s: str) -> float:
    s = (s or "").lower()
    if s.startswith("pos"): return 0.5
    if s.startswith("neg"): return -0.5
    return 0.0

def extract_actor_tone(day_obj: Dict[str, Any]) -> Dict[str, float]:
    m = day_obj.get("metrics", {}) or {}
    at = m.get("actor_tone")
    if isinstance(at, dict) and at:
        return {str(k): float(v) for k, v in at.items()}
    agg = defaultdict(list)
    for n in day_obj.get("top_narratives", []) or []:
        tba = n.get("tone_by_actor", {}) or {}
        if isinstance(tba, dict):
            for a, t in tba.items():
                agg[a].append(tone_map(t))
    return {a: float(np.mean(v)) for a, v in agg.items()} if agg else {}

def extract_blame_scores(day_obj: Dict[str, Any]) -> Dict[str, float]:
    m = day_obj.get("metrics", {}) or {}
    b = m.get("blame_credit_scores")
    if isinstance(b, dict) and b:
        return {str(k): float(v) for k, v in b.items()}
    agg = defaultdict(list)
    for n in day_obj.get("top_narratives", []) or []:
        bc = n.get("blame_or_credit", {}) or {}
        if isinstance(bc, dict):
            for a, s in bc.items():
                try:
                    agg[a].append(float(s))
                except Exception:
                    pass
    return {a: float(np.mean(v)) for a, v in agg.items()} if agg else {}

def extract_entities(day_obj: Dict[str, Any]):
    c_counts, s_counts, a_counts = Counter(), Counter(), Counter()
    for ev in day_obj.get("events", []) or []:
        for c in ev.get("affected_countries", []) or []:
            if c: c_counts[normalize(c)] += 1
        for s in ev.get("affected_sectors", []) or []:
            if s: s_counts[normalize(s)] += 1
    for n in day_obj.get("top_narratives", []) or []:
        for a in n.get("key_actors", []) or []:
            if a: a_counts[normalize(a)] += 1
    return c_counts, s_counts, a_counts

def ema(series: List[float], alpha: float) -> float:
    if not series: return float("nan")
    e = series[0]
    for x in series[1:]:
        e = alpha * x + (1 - alpha) * e
    return e

def list_days(topic_dir: pathlib.Path) -> List[str]:
    # canonical files
    days = []
    for p in sorted(topic_dir.glob("*.canonical.json")):
        try:
            days.append(p.stem.split(".")[0])
        except Exception:
            pass
    return sorted(days)

def load_json(path: pathlib.Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def compute_day_metrics(topic_dir: pathlib.Path, days: List[str], idx: int, obj_today: Dict[str,Any]) -> Dict[str, Any]:
    # neighbors
    obj_yest = load_json(topic_dir / f"{days[idx-1]}.canonical.json") if idx-1 >= 0 else None
    lookback_novel = [load_json(topic_dir / f"{d}.canonical.json") for d in days[max(0, idx-LOOKBACK_NOVEL_DAYS):idx]]
    lookback_7 = [load_json(topic_dir / f"{d}.canonical.json") for d in days[max(0, idx-7):idx]]

    # 1) NVI
    nvi = 1.0 - jaccard(titles_set(obj_today), titles_set(obj_yest)) if obj_yest else None

    # 2) Novel Fact Rate
    today_keys = collect_events_keys(obj_today)
    hist_keys = set()
    for d in lookback_novel:
        if d: hist_keys |= collect_events_keys(d)
    novel_fact_rate = (len([k for k in today_keys if k not in hist_keys]) / max(1, len(today_keys))) if today_keys else 0.0

    # 3) Frame Mix Shift
    frame_today = extract_frame_share(obj_today)
    frame_yest = extract_frame_share(obj_yest) if obj_yest else {}
    frame_mix_shift = kl_divergence(frame_today, frame_yest) if obj_yest else None

    # 4) Actor Tone Shift vs 7d avg
    tone_today = extract_actor_tone(obj_today)
    past_tones = defaultdict(list)
    for d in lookback_7:
        if not d: continue
        at = extract_actor_tone(d)
        for a, v in at.items():
            past_tones[a].append(v)
    actor_tone_shift = {}
    for a, v_today in tone_today.items():
        hist = past_tones.get(a, [])
        avg = float(np.mean(hist)) if hist else 0.0
        actor_tone_shift[a] = v_today - avg

    # 5) Blame/Credit momentum (EMA + DoD)
    bc_today = extract_blame_scores(obj_today)
    series_days = days[max(0, idx-(EMA_WINDOW-1)): idx+1]
    per_actor_series = defaultdict(list)
    for dn in series_days:
        d = load_json(topic_dir / f"{dn}.canonical.json")
        s = extract_blame_scores(d) if d else {}
        for a in set(list(s.keys()) + list(bc_today.keys())):
            per_actor_series[a].append(s.get(a, 0.0))
    bc_ema = {a: ema(vals, EMA_ALPHA) for a, vals in per_actor_series.items()}
    bc_yest = extract_blame_scores(obj_yest) if obj_yest else {}
    bc_dod = {a: bc_today.get(a, 0.0) - bc_yest.get(a, 0.0) for a in set(bc_today) | set(bc_yest)}

    # 6) Emergence Count
    c_today, s_today, a_today = extract_entities(obj_today)
    c_hist, s_hist, a_hist = Counter(), Counter(), Counter()
    for d in [load_json(topic_dir / f"{dn}.canonical.json") for dn in days[max(0, idx-LOOKBACK_EMERGENCE_DAYS):idx]]:
        if not d: continue
        ch, sh, ah = extract_entities(d)
        c_hist.update(ch); s_hist.update(sh); a_hist.update(ah)

    def newly_crossing(today_counts: Counter, hist_counts: Counter) -> List[str]:
        out = []
        for ent, c in today_counts.items():
            if c >= PROMINENCE_COUNT_THRESHOLD and hist_counts.get(ent, 0) < PROMINENCE_COUNT_THRESHOLD:
                out.append(ent)
        return out

    emergence = {
        "countries": newly_crossing(c_today, c_hist),
        "sectors": newly_crossing(s_today, s_hist),
        "actors": newly_crossing(a_today, a_hist),
    }
    emergence_count = sum(len(v) for v in emergence.values())

    return {
        "narrative_volatility_index": nvi,
        "novel_fact_rate": novel_fact_rate,
        "frame_mix_shift_kl": frame_mix_shift,
        "actor_tone_shift": actor_tone_shift,
        "blame_credit_ema": bc_ema,
        "blame_credit_dod": bc_dod,
        "emergence_count": emergence_count,
        "emergence_detail": emergence,
        "frame_share": frame_today,
    }

def metric_stats(vals: List[Optional[float]]) -> Dict[str, Optional[float]]:
    xs = [v for v in vals if (v is not None and not (isinstance(v, float) and math.isnan(v)))]
    if not xs:
        return {"mean": None, "sd": None, "q025": None, "q975": None}
    a = np.array(xs, dtype=float)
    return {
        "mean": float(np.mean(a)),
        "sd": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "q025": float(np.quantile(a, 0.025)) if len(a) > 1 else float(a[0]),
        "q975": float(np.quantile(a, 0.975)) if len(a) > 1 else float(a[0]),
    }

def glob_reps(topic_dir: pathlib.Path, day: str, kind: str) -> List[pathlib.Path]:
    """
    kind in {'rep_search','rep_fixed'}
    Supports both legacy *seedNN.json and new *runNN.json filenames.
    """
    patt1 = list(topic_dir.glob(f"{day}.{kind}_seed*.json"))  # legacy
    patt2 = list(topic_dir.glob(f"{day}.{kind}_run*.json"))   # new
    return sorted(patt1 + patt2)

def compute_replicate_metrics(topic_dir: pathlib.Path, days: List[str], idx: int, kind: str) -> Dict[str, Any]:
    """kind in {'rep_search','rep_fixed'}"""
    day = days[idx]
    files = glob_reps(topic_dir, day, kind)
    if not files:
        return {"files": 0, "stats": {}}
    # For NVI and FrameMix vs yesterday, we need yesterday canonical
    obj_yest = load_json(topic_dir / f"{days[idx-1]}.canonical.json") if idx-1 >= 0 else None
    # Build 3-day canonical lookback for NovelFactRate denominator
    lookback_novel = [load_json(topic_dir / f"{d}.canonical.json") for d in days[max(0, idx-LOOKBACK_NOVEL_DAYS):idx]]

    vals = {k: [] for k in METRIC_KEYS_SCALAR}
    for p in files:
        obj = load_json(p)
        if not obj:
            continue

        # NVI vs yesterday canonical
        nvi = 1.0 - jaccard(titles_set(obj), titles_set(obj_yest)) if obj_yest else None

        # Novel Fact Rate vs canonical back window
        today_keys = collect_events_keys(obj)
        hist_keys = set()
        for d in lookback_novel:
            if d: hist_keys |= collect_events_keys(d)
        nfr = (len([k for k in today_keys if k not in hist_keys]) / max(1, len(today_keys))) if today_keys else 0.0

        # Frame mix shift vs yesterday canonical
        f_today = extract_frame_share(obj)
        f_yest = extract_frame_share(obj_yest) if obj_yest else {}
        fkl = kl_divergence(f_today, f_yest) if obj_yest else None

        # Emergence Count using canonical 7d history
        c_today, s_today, a_today = extract_entities(obj)
        c_hist, s_hist, a_hist = Counter(), Counter(), Counter()
        for d in [load_json(topic_dir / f"{dn}.canonical.json") for dn in days[max(0, idx-LOOKBACK_EMERGENCE_DAYS):idx]]:
            if not d: continue
            ch, sh, ah = extract_entities(d)
            c_hist.update(ch); s_hist.update(sh); a_hist.update(ah)

        def newly_crossing(today_counts, hist_counts):
            out = []
            for ent, c in today_counts.items():
                if c >= PROMINENCE_COUNT_THRESHOLD and hist_counts.get(ent, 0) < PROMINENCE_COUNT_THRESHOLD:
                    out.append(ent)
            return out

        emerg_cnt = sum(len(v) for v in [
            newly_crossing(c_today, c_hist),
            newly_crossing(s_today, s_hist),
            newly_crossing(a_today, a_hist),
        ])

        vals["narrative_volatility_index"].append(nvi)
        vals["novel_fact_rate"].append(nfr)
        vals["frame_mix_shift_kl"].append(fkl)
        vals["emergence_count"].append(emerg_cnt)

    stats = {k: metric_stats(v) for k, v in vals.items()}
    return {"files": len(files), "stats": stats}

def snr_day_over_day(topic_dir: pathlib.Path, days: List[str], idx: int, stats_today: Dict[str, Any], stats_yest: Optional[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    if idx-1 < 0 or not stats_yest:
        return {k: None for k in METRIC_KEYS_SCALAR}
    snr = {}
    for k in METRIC_KEYS_SCALAR:
        # canonical delta
        can_today = load_json(topic_dir / f"{days[idx]}.canonical.json")
        can_yest  = load_json(topic_dir / f"{days[idx-1]}.canonical.json")
        met_today = compute_day_metrics(topic_dir, days, idx, can_today)[k]
        met_yest  = compute_day_metrics(topic_dir, days, idx-1, can_yest)[k]
        if (met_today is None) or (met_yest is None):
            snr[k] = None
            continue
        delta = abs(met_today - met_yest)

        # pooled SD from replicate search stats
        s1 = stats_today.get(k, {}).get("sd")
        s0 = stats_yest.get(k, {}).get("sd") if stats_yest else None
        if (s1 is None) or (s0 is None):
            snr[k] = None
            continue
        pooled = math.sqrt(s1**2 + s0**2)
        snr[k] = (delta / pooled) if pooled > 0 else None
    return snr

def retrieval_share(stats_search: Dict[str,Any], stats_fixed: Dict[str,Any]) -> Dict[str, Optional[float]]:
    out = {}
    for k in METRIC_KEYS_SCALAR:
        v_search_sd = stats_search.get(k, {}).get("sd")
        v_fixed_sd  = stats_fixed.get(k, {}).get("sd")
        if (v_search_sd is None) or (v_fixed_sd is None):
            out[k] = None
            continue
        if v_search_sd <= 0:
            out[k] = 0.0
            continue
        # heuristic: 1 - var_fixed/var_search
        out[k] = max(0.0, 1.0 - (v_fixed_sd**2) / (v_search_sd**2))
    return out

def main(date_override: Optional[str] = None):
    base = pathlib.Path(DATA_DIR)
    metrics_root = pathlib.Path("data/metrics")
    metrics_root.mkdir(parents=True, exist_ok=True)

    for t in TOPICS:
        slug = t["slug"]
        topic_dir = base / slug
        if not topic_dir.exists():
            print(f"… {slug}: no data dir")
            continue

        days = list_days(topic_dir)
        if not days:
            print(f"… {slug}: no canonical files")
            continue

        # Determine which days to compute
        target_days = [date_override] if date_override else [days[-1]]
        for day in target_days:
            if day not in days:
                print(f"… {slug}: day {day} not found; skipping")
                continue
            idx = days.index(day)

            out_dir = metrics_root / slug
            out_dir.mkdir(parents=True, exist_ok=True)

            can = load_json(topic_dir / f"{day}.canonical.json")
            if not can:
                print(f"… {slug}: missing canonical {day}")
                continue

            # Canonical metrics
            m_can = compute_day_metrics(topic_dir, days, idx, can)

            # Replicate stats (search & fixed)
            m_rep_search = compute_replicate_metrics(topic_dir, days, idx, kind="rep_search")
            m_rep_fixed  = compute_replicate_metrics(topic_dir, days, idx, kind="rep_fixed")

            # Yesterday replicate stats for SNR
            m_rep_search_y = None
            if idx-1 >= 0:
                m_rep_search_y = compute_replicate_metrics(topic_dir, days, idx-1, kind="rep_search")["stats"]

            # SNR using replicate SEARCH variance
            snr = snr_day_over_day(topic_dir, days, idx, m_rep_search["stats"], m_rep_search_y)

            # Retrieval vs Generation share (0..1)
            rshare = retrieval_share(m_rep_search["stats"], m_rep_fixed["stats"])

            # Write day JSON
            day_json = {
                "topic": slug,
                "date": day,
                "canonical": m_can,
                "replicates": {
                    "search": m_rep_search,
                    "fixed":  m_rep_fixed,
                },
                "snr_search": snr,
                "retrieval_share_of_variance": rshare,
            }
            with (out_dir / f"{day}.json").open("w", encoding="utf-8") as f:
                json.dump(day_json, f, ensure_ascii=False, indent=2)
            print(f"✓ {slug} → {out_dir / (day + '.json')}")

            # Append/update CSV (flat)
            csv_path = out_dir / "metrics.csv"
            row = {
                "topic": slug,
                "date": day,
                "NVI": m_can["narrative_volatility_index"],
                "NovelFactRate": m_can["novel_fact_rate"],
                "FrameMixKL": m_can["frame_mix_shift_kl"],
                "EmergenceCount": m_can["emergence_count"],
                "NVI_q025": m_rep_search["stats"].get("narrative_volatility_index",{}).get("q025"),
                "NVI_q975": m_rep_search["stats"].get("narrative_volatility_index",{}).get("q975"),
                "SNR_NVI": snr.get("narrative_volatility_index"),
                "RetrievalShare_NVI": rshare.get("narrative_volatility_index"),
            }
            # naive append
            write_header = not csv_path.exists()
            df = pd.DataFrame([row])
            df.to_csv(csv_path, mode="a", header=write_header, index=False)

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="YYYY-MM-DD (default=latest computed)", default=None)
    args = ap.parse_args()
    main(args.date)
