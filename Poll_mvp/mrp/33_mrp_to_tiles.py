# -*- coding: utf-8 -*-
"""
33_mrp_to_tiles.py
Join BG posterior means to national geometry, write GeoJSON + MBTiles for Streamlit.
"""
import os, subprocess
from pathlib import Path
import geopandas as gpd
import pandas as pd

WAVE = os.environ.get("WAVE","2025-05-20")
GEOM = Path("data/tiger/bg_2022.parquet")
IN   = Path(f"outputs/mrp/posterior/{WAVE}_bg_approval.parquet")
OUT_GJ = Path(f"tiles/bg_{WAVE}_mrp.geojson")
OUT_MB = Path(f"tiles/bg_{WAVE}_mrp.mbtiles")
OUT_GJ.parent.mkdir(parents=True, exist_ok=True)

g = gpd.read_parquet(GEOM)[["GEOID","geometry"]].to_crs(4326)
df = pd.read_parquet(IN)
df["GEOID"] = (df["state"].astype(str).str.zfill(2)+
               df["county"].astype(str).str.zfill(3)+
               df["tract"].astype(str).str.zfill(6)+
               df["block_group"].astype(str).str.zfill(1))
m = g.merge(df[["GEOID","mean","lo","hi"]], on="GEOID", how="left")

# Field used by the app (tooltips + coloring in MVT via approve_pct/100)
m["approve_pct"] = (m["mean"] * 100).round(1)  # keep NaN if missing

# Keep only what the app needs
m[["GEOID","approve_pct","mean","lo","hi","geometry"]].to_file(OUT_GJ, driver="GeoJSON")
print("Wrote", OUT_GJ, "features:", len(m))

cmd = [
  "tippecanoe","-o", str(OUT_MB), "-l", f"bg_{WAVE}_mrp",
  "-Z","3","-z","12","-B","3","-P",
  "--extend-zooms-if-still-dropping",
  "--no-feature-limit","--no-tile-size-limit",
  "--detect-shared-borders","--coalesce-densest-as-needed","--force",
  "-y","GEOID","-y","approve_pct","-y","mean","-y","lo","-y","hi",
  str(OUT_GJ)
]
print("Running:", " ".join(cmd))
subprocess.check_call(cmd)
print("Wrote", OUT_MB)
