#!/usr/bin/env python3
"""
Step 31.5: Convert blockgroup_candidate_scores.parquet (WKT + props) to MBTiles.

Inputs:
  - Default: <out_root>/<race_id>/<stamp>/blockgroup_candidate_scores.parquet
  - Or provide --input-parquet for historical runs / custom paths

Outputs:
  - Default: <run_dir>/blockgroup_candidate_scores.mbtiles
  - Also writes a temporary GeoJSONL used for tippecanoe.

Requires:
  - tippecanoe installed on the machine (vector tiles compiler)

Notes:
  - Output is VECTOR tiles (MBTiles). Great for Mapbox GL / DeckGL / Kepler / etc.
  - Properties include candidate + scores, so clients can filter/style by candidate.
"""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional
import json
import pandas as pd
import shapely.wkt
from shapely.geometry import mapping


def require_tippecanoe() -> str:
    exe = shutil.which("tippecanoe")
    if not exe:
        raise SystemExit(
            "ERROR: tippecanoe not found on PATH.\n"
            "Install it on Ubuntu:\n"
            "  sudo apt-get update && sudo apt-get install -y tippecanoe\n"
            "or build from source: https://github.com/felt/tippecanoe\n"
        )
    return exe


def write_geojsonl(
    df: pd.DataFrame,
    out_geojsonl: Path,
    wkt_col: str = "wkt",
    keep_cols: Optional[List[str]] = None,
) -> int:
    if wkt_col not in df.columns:
        raise SystemExit(f"ERROR: Expected WKT column '{wkt_col}' not found. Columns={list(df.columns)}")

    if keep_cols is None:
        # reasonable defaults for your pipeline
        keep_cols = [
            "race_id", "precinct", "block_group", "county_name",
            "candidate",
            "softmax_score", "sociodemo_score", "confidence",
            "poll_prior", "visibility_score", "moral_salience",
            "composite_score",
        ]

    # Keep only columns that exist
    keep_cols = [c for c in keep_cols if c in df.columns]

    n_written = 0
    out_geojsonl.parent.mkdir(parents=True, exist_ok=True)

    with out_geojsonl.open("w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            wkt = row[wkt_col]
            if not isinstance(wkt, str) or not wkt.strip():
                continue
            try:
                geom = shapely.wkt.loads(wkt)
            except Exception:
                continue
            if geom is None or geom.is_empty:
                continue

            props = {c: row[c] for c in keep_cols}
            # Make sure we don't emit NaN (JSON doesn't like it)
            for k, v in list(props.items()):
                if pd.isna(v):
                    props[k] = None

            feat = {
                "type": "Feature",
                "geometry": mapping(geom),
                "properties": props,
            }
            f.write(json.dumps(feat) + "\n")
            n_written += 1

    return n_written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)

    ap.add_argument(
        "--input-parquet",
        default=None,
        help="Optional explicit input parquet path (overrides out_root/race_id/stamp default).",
    )
    ap.add_argument(
        "--output-mbtiles",
        default=None,
        help="Optional explicit output mbtiles path (default: <run_dir>/blockgroup_candidate_scores.mbtiles).",
    )

    ap.add_argument("--layer", default="blockgroups", help="Tippecanoe layer name.")
    ap.add_argument("--minzoom", type=int, default=4)
    ap.add_argument("--maxzoom", type=int, default=10)

    ap.add_argument(
        "--keep-cols",
        default=None,
        help="Comma-separated list of columns to keep as properties (default is sensible subset).",
    )

    args = ap.parse_args()

    run_dir = Path(args.out_root) / args.race_id / args.stamp
    default_in = run_dir / "blockgroup_candidate_scores.parquet"
    in_path = Path(args.input_parquet) if args.input_parquet else default_in
    if not in_path.exists():
        raise SystemExit(f"ERROR: Input parquet not found: {in_path}")

    out_mbtiles = Path(args.output_mbtiles) if args.output_mbtiles else (run_dir / "blockgroup_candidate_scores.mbtiles")
    out_mbtiles.parent.mkdir(parents=True, exist_ok=True)

    keep_cols = None
    if args.keep_cols:
        keep_cols = [c.strip() for c in args.keep_cols.split(",") if c.strip()]

    # Ensure tippecanoe exists
    tippecanoe = require_tippecanoe()

    # Read parquet
    df = pd.read_parquet(in_path)

    # Write temporary geojsonl
    with tempfile.TemporaryDirectory() as td:
        geojsonl_path = Path(td) / "blockgroups.geojsonl"
        n = write_geojsonl(df, geojsonl_path, keep_cols=keep_cols)
        if n == 0:
            raise SystemExit("ERROR: wrote 0 features to GeoJSONL. Check WKT column and data.")

        print(f"[ok] wrote {n} features → {geojsonl_path}")

        # Build mbtiles via tippecanoe
        cmd = [
            tippecanoe,
            "-o", str(out_mbtiles),
            "-l", args.layer,
            "-Z", str(args.minzoom),
            "-z", str(args.maxzoom),
            "--force",
            "--drop-densest-as-needed",
            "--extend-zooms-if-still-dropping",
            "--no-feature-limit",
            "--no-tile-size-limit",
            str(geojsonl_path),
        ]
        print("→", " ".join(cmd))
        subprocess.check_call(cmd)

    print(f"✅ Saved MBTiles → {out_mbtiles}")


if __name__ == "__main__":
    main()
