python - << 'PY'
import pandas as pd
import numpy as np
from pathlib import Path

# ---------- PATHS ----------
SAFF     = "data/topics/story_affinity.parquet"
LABELS   = "data/affinity/reports/topics_enriched_labels.csv"  # or *_dedup.csv
CHANNELS = "data/affinity/topic_week_channels.parquet"
S9_CBG   = "data/affinity/std_topic_weekly_cbg.parquet"        # after s9_2
CBG_FEAT = "fundraising_participation/data/geo/cbg_features.parquet"
EVENTS   = "data/topics/topic_events.parquet"                  # from s2

OUTDIR = Path("out/topic_week_state_summary")
OUTDIR.mkdir(parents=True, exist_ok=True)
OUTCSV = OUTDIR / "topic_week_state_summary.csv"


# ============================================================
# 1) STORY COUNTS PER (week_start, std_topic) FROM STORY_AFFINITY
# ============================================================

print("[1] Building story counts per (week_start, std_topic) from story_affinity...")

sa = pd.read_parquet(SAFF)
needed_cols = [c for c in ["period","label_key","mode"] if c in sa.columns]
sa = sa[needed_cols].copy()

sa["mode"] = sa["mode"].astype(str)
sa = sa[sa["mode"] == "voting"].copy()

sa["period"] = pd.to_datetime(sa["period"], errors="coerce")
sa = sa[sa["period"].notna()].copy()

sa["week_start"] = sa["period"] - pd.to_timedelta(sa["period"].dt.weekday, unit="D")

labels_df = pd.read_csv(LABELS, dtype=str)
if not {"label_key","std_topic"} <= set(labels_df.columns):
    raise SystemExit(f"{LABELS} must contain columns ['label_key','std_topic']")

labels_df["label_key"] = labels_df["label_key"].astype(str)
sa["label_key"] = sa["label_key"].astype(str)

sa = sa.merge(labels_df[["label_key","std_topic"]], on="label_key", how="left")
sa = sa.dropna(subset=["std_topic"]).copy()

story_counts = (
    sa.groupby(["week_start","std_topic"], observed=True)["label_key"]
      .nunique()
      .reset_index()
      .rename(columns={"label_key":"num_stories"})
)

print("[1] story_counts:", story_counts.shape)


# ============================================================
# 2) ARTICLE COUNTS PER (week_start, std_topic) FROM TOPIC_EVENTS (s2)
# ============================================================

print("[2] Building article counts per (week_start, std_topic) from topic_events...")

events = pd.read_parquet(EVENTS)  # expects: day, label_key, items
if not {"day","items","label_key"} <= set(events.columns):
    raise SystemExit(f"{EVENTS} must contain at least ['day','items','label_key']")

events["day"] = pd.to_datetime(events["day"], errors="coerce")
events = events.dropna(subset=["day","label_key"]).copy()

events["label_key"] = events["label_key"].astype(str)
events = events.merge(labels_df[["label_key","std_topic"]], on="label_key", how="left")
events = events.dropna(subset=["std_topic"]).copy()

events["week_start"] = events["day"] - pd.to_timedelta(events["day"].dt.weekday, unit="D")

article_counts = (
    events.groupby(["week_start","std_topic"], observed=True)["items"]
          .sum()
          .reset_index()
          .rename(columns={"items":"num_news_items"})
)

# keep a separate alias as num_articles if you’d like
article_counts["num_articles"] = article_counts["num_news_items"]

print("[2] article_counts:", article_counts.shape)


# ============================================================
# 3) CHANNEL SCORES PER (week_start, std_topic)
# ============================================================

print("[3] Loading channels...")

chan = pd.read_parquet(CHANNELS)
chan = chan[chan["mode"] == "voting"].copy()

chan["week_start"] = pd.to_datetime(chan["week_start"], errors="coerce")
chan = chan.dropna(subset=["week_start"]).copy()

chan_cols = ["std_topic","week_start","week_end"] + \
            [c for c in chan.columns if c.endswith("_week_mean_w")]

chan = chan[chan_cols].copy()

print("[3] channels:", chan.shape)


# ============================================================
# 4) VOTER POTENTIAL DEM / GOP PER (week_start, std_topic, state)
# ============================================================

print("[4] Building DEM/GOP voter potential per state (CBG-pop weighted)...")

cbg = pd.read_parquet(CBG_FEAT)
if "state" not in cbg.columns:
    raise SystemExit("Expected a 'state' column in CBG_FEAT.")
if "adults_18plus" not in cbg.columns:
    raise SystemExit("Expected an 'adults_18plus' population column in CBG_FEAT.")

cbg["geoid"] = cbg["cbg_id"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(12)
cbg_state_pop = cbg[["geoid", "state", "adults_18plus"]].rename(
    columns={"state":"state", "adults_18plus":"cbg_pop"}
)

s9 = pd.read_parquet(S9_CBG)
s9 = s9[s9["mode"] == "voting"].copy()

s9["geoid"] = s9["geoid"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(12)
s9 = s9.merge(cbg_state_pop, on="geoid", how="left")
s9 = s9.dropna(subset=["state","cbg_pop"]).copy()

s9cols = [
    "week_start","std_topic","state","cbg_pop",
    "affinity_vote_dem_week_mean_w",
    "affinity_vote_gop_week_mean_w",
]
s9 = s9[s9cols].copy()

def wt_avg(x, w):
    x = pd.to_numeric(x, errors="coerce")
    w = pd.to_numeric(w, errors="coerce")
    m = (~x.isna()) & (~w.isna()) & (w > 0)
    if not m.any():
        return np.nan
    return float(np.average(x[m], weights=w[m]))

state_aff = (
    s9.groupby(["week_start","std_topic","state"], observed=True)
       .apply(lambda g: pd.Series({
           "voter_affinity_dem": wt_avg(g["affinity_vote_dem_week_mean_w"], g["cbg_pop"]),
           "voter_affinity_gop": wt_avg(g["affinity_vote_gop_week_mean_w"], g["cbg_pop"]),
       }))
       .reset_index()
)

print("[4] state_aff:", state_aff.shape)


# ============================================================
# 5) Merge counts + channels + state affinities
# ============================================================

print("[5] Merging all pieces...")

tw = story_counts.merge(
    article_counts,
    on=["week_start","std_topic"],
    how="outer"
).merge(
    chan,
    on=["week_start","std_topic"],
    how="outer"
)

# Merge with state-level voter potential on (week_start,std_topic,state)
final = state_aff.merge(
    tw,
    on=["week_start","std_topic"],
    how="left"
)

fixed_cols = [
    "week_start","std_topic","state",
    "num_stories","num_news_items","num_articles",
    "voter_affinity_dem","voter_affinity_gop"
]
other_cols = [c for c in final.columns if c not in fixed_cols]
final = final[fixed_cols + other_cols]

final.to_csv(OUTCSV, index=False)
print(f"[DONE] Wrote {OUTCSV} with shape {final.shape}")
PY
