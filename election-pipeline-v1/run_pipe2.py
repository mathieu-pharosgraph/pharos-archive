#!/usr/bin/env python3
import argparse, subprocess, sys
import os
from pathlib import Path
from _common import load_yaml, now_stamp
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]

def expect(p: Path, label: str):
    """Fail if the exact path does not exist."""
    if not p.exists():
        print(f"[ERROR] Missing artifact after {label}: {p}", file=sys.stderr)
        sys.exit(3)

def expect_any(paths: list[Path], label: str):
    """Fail if none of the given paths exist."""
    for p in paths:
        if p.exists():
            return
    print(f"[ERROR] Missing artifact after {label}. Tried:\n  - " + "\n  - ".join(str(p) for p in paths), file=sys.stderr)
    sys.exit(3)

def expect_nonempty_dir(d: Path, label: str):
    """Fail if directory doesn't exist or is empty."""
    if not d.exists() or not d.is_dir():
        print(f"[ERROR] Missing artifact directory after {label}: {d}", file=sys.stderr)
        sys.exit(3)
    # non-empty (has at least one file)
    if not any(d.iterdir()):
        print(f"[ERROR] Empty artifact directory after {label}: {d}", file=sys.stderr)
        sys.exit(3)



def expect(path: Path, label: str):
    if not path.exists():
        print(f"[ERROR] Missing artifact after {label}: {path}", file=sys.stderr)
        sys.exit(3)

def sh(cmd):
    """Run a subprocess with the right Python and PYTHONPATH."""
    print("→", " ".join(cmd))

    # Base environment
    env = os.environ.copy()

    # Ensure PYTHONPATH includes the repo root so `src.*` imports work
    existing_pp = env.get("PYTHONPATH")
    if existing_pp:
        if str(REPO_ROOT) not in existing_pp.split(":"):
            env["PYTHONPATH"] = f"{REPO_ROOT}:{existing_pp}"
    else:
        env["PYTHONPATH"] = str(REPO_ROOT)

    # Use the current Python interpreter for any 'python' calls
    if cmd and cmd[0] == "python":
        cmd = [sys.executable] + cmd[1:]

    subprocess.check_call(cmd, env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        default="src/new_race_pipes/configs/races",
        help="Either a YAML file with 'races:' or a directory of per-race YAMLs",
    )
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--races", nargs="*", help="race ids; omit or use --all for all")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--reuse-stamp", help="use an existing timestamp folder")
    ap.add_argument("--k-issues", type=int, default=12, help="top issues to pick in step 0")
    ap.add_argument("--verify-only", action="store_true",
                help="Only verify that expected outputs exist for --reuse-stamp; do not run steps.")    
    ap.add_argument(
        "--visibility-source",
        choices=["auto", "newsapi", "csv"],
        default="auto",
        help=(
            "Source for candidate visibility scores in Step 27:\n"
            "  auto   = use CSV if cbg_data.google_trends_csv exists, otherwise NewsAPI\n"
            "  newsapi = force NewsAPI-based visibility (requires NEWSAPI_KEY)\n"
            "  csv    = force use of cbg_data.google_trends_csv (existing CSV)"
        ),
    )
    ap.add_argument(
        "--skip-prelude",
        action="store_true",
        help="Skip global prelude steps (primary config generation + market mapping/price refresh). "
            "Use this when running many races in parallel; run the prelude once outside.",
    )
    args = ap.parse_args()

    from pathlib import Path
    cfg_path = Path(args.config)

    if cfg_path.is_dir():
        # New style: one YAML per race
        ids = []
        for fp in sorted(cfg_path.glob("*.yaml")):
            data = load_yaml(fp)
            rid = data.get("id") or fp.stem
            ids.append(rid)
    else:
        # Old style: races.yaml or single-race YAML
        cfg = load_yaml(cfg_path)
        if isinstance(cfg.get("races"), list):
            ids = [r["id"] for r in cfg["races"]]
        else:
            rid = cfg.get("id")
            if not rid:
                raise RuntimeError(f"Config {cfg_path} is not a 'races:' list and has no 'id'.")
            ids = [rid]

    picked = ids if args.all or not args.races else args.races
    bad = [r for r in picked if r not in ids]
    if bad:
        print(f"Unknown race ids: {bad}", file=sys.stderr)
        sys.exit(2)

    stamp = args.reuse_stamp or now_stamp()
    print(f"=== RUN STAMP: {stamp} ===")

    # --------------------------------------------------------------
    # Prelude: generate primary configs + update market data
    # --------------------------------------------------------------
    if (not args.verify_only) and (not args.skip_prelude):
        # 0a) Generate DEM/GOP primary configs from base configs
        sh([
            "python", "src/new_race_pipes/tools/generate_primary_configs.py",
            "--races-dir", args.config,
        ])

        # 0b) Polymarket mapping from primary configs
        sh([
            "python", "src/new_race_pipes/markets/polymarket_from_overrides.py",
            "--races-dir", args.config,
            "--out-yaml", "src/new_race_pipes/markets/configs/polymarket_market_map.yml",
        ])

        # 0c) Polymarket daily prices (global)
        sh([
            "python", "src/new_race_pipes/markets/polymarket_update_prices.py",
            "--mapping", "src/new_race_pipes/markets/configs/polymarket_market_map.yml",
            "--out", "data/markets/polymarket_daily_prices.parquet",
        ])

        # 0d) Kalshi mapping from base configs
        sh([
            "python", "src/new_race_pipes/markets/kalshi_from_configs.py",
            "--races-dir", args.config,
            "--out-yaml", "src/new_race_pipes/markets/configs/kalshi_market_map.yml",
        ])

        # 0e) Kalshi daily prices (global)
        sh([
            "python", "src/new_race_pipes/markets/kalshi_update_prices.py",
            "--mapping", "src/new_race_pipes/markets/configs/kalshi_market_map.yml",
            "--out", "data/markets/kalshi_daily_prices.parquet",
        ])

    
    if args.verify_only:
        if not args.reuse_stamp:
            print("--verify-only requires --reuse-stamp <STAMP>", file=sys.stderr)
            sys.exit(2)

    for rid in picked:
        print(f"\n### Race: {rid} ###")
        run_dir = Path(args.out_root) / rid / stamp


        sh(["python","src/new_race_pipes/0_select_top_issues.py",
            "--config", args.config, "--race-id", rid,
            "--out-root", args.out_root, "--stamp", stamp,
            "--k", str(args.k_issues)])
        expect_any([
            run_dir/"selected_issues.json",
            run_dir/"selected_issues_ranked.json",
        ], "Step 0 (selected issues)")

        
        sh(["python","src/new_race_pipes/1_generate_prompt_grid.py",
            "--config", args.config, "--race-id", rid,
            "--out-root", args.out_root, "--stamp", stamp])
        expect(run_dir/"prompt_grid.jsonl", "Step 1 (prompt grid)")

        
        sh(["python","src/new_race_pipes/2_run_llm_responses.py",
            "--config", args.config, "--race-id", rid,
            "--out-root", args.out_root, "--stamp", stamp])
        expect(run_dir/"responses.jsonl", "Step 2 (responses)")


        sh(["python","src/new_race_pipes/3_analyze_llm_responses.py",
            "--race-id", rid, "--out-root", args.out_root, "--stamp", stamp])
        expect(run_dir/"analyzed_responses.jsonl", "Step 3 (analyzed responses)")

        
        sh(["python","src/new_race_pipes/4_extract_framing_polarity.py",
            "--race-id", rid, "--out-root", args.out_root, "--stamp", stamp])
        expect(run_dir/"framing_polarity.jsonl", "Step 4 (framing polarity)")

        
        sh(["python","src/new_race_pipes/5_extract_framing_narratives.py",
            "--race-id", rid, "--out-root", args.out_root, "--stamp", stamp])
        expect(run_dir/"framing_narratives_enriched.jsonl", "Step 5 (narrative tags)")
        
        
        sh(["python","src/new_race_pipes/6_extract_structured_insights.py",
            "--race-id", rid, "--out-root", args.out_root, "--stamp", stamp])
        expect(run_dir/"structured_insights.jsonl", "Step 6 (structured insights)")

        
        sh(["python","src/new_race_pipes/7_refine_roles_llm.py",
            "--race-id", rid, "--out-root", args.out_root, "--stamp", stamp])
        expect(run_dir/"analyzed_with_roles.jsonl", "Step 7 (roles refined)")

        
        sh(["python","src/new_race_pipes/8_issue_dimensions_nmf.py",
            "--race-id", rid, "--out-root", args.out_root, "--stamp", stamp,
            "--config", args.config])
        expect_nonempty_dir(run_dir/"issue_topic_affinities", "Step 8 (issue topic affinities)")

        
        sh(["python","src/new_race_pipes/9_prepare_looker_export.py",
            "--race-id", rid, "--out-root", args.out_root, "--stamp", stamp])
        expect_any([
            run_dir/"looker_export.parquet",
            run_dir/"looker_export.csv",
        ], "Step 9 (looker export)")

        
        sh(["python","src/new_race_pipes/10_export_distinctive_words_all_candidates.py",
            "--race-id", rid, "--out-root", args.out_root, "--stamp", stamp])
        expect(run_dir/"distinctive_narrative_words_all_candidates.csv",
            "Step 10 (distinctive narrative words)")

        
        sh(["python","src/new_race_pipes/11_candidate_issue_responses_by_topic.py",
            "--race-id", rid, "--out-root", args.out_root, "--stamp", stamp])
        expect(run_dir/"candidate_issue_responses_by_topic.json",
            "Step 11 (candidate issue responses by topic)")
        
        sh(["python","src/new_race_pipes/12_extract_issue_positions.py",
            "--race-id", rid, "--out-root", args.out_root, "--stamp", stamp,
            "--config", args.config])
        expect(run_dir/"issue_position_options.json", "Step 12 (issue position options)")

        
        sh(["python","src/new_race_pipes/13_cluster_issue_positions.py",
            "--race-id", rid, "--out-root", args.out_root, "--stamp", stamp])
        expect(run_dir/"issue_position_clusters.json", "Step 13 (issue position clusters)")
        
        
        sh(["python","src/new_race_pipes/14_score_candidate_issue_positions.py",
            "--race-id", rid, "--out-root", args.out_root, "--stamp", stamp])
        expect_any([
            run_dir/"candidate_position_scores.json",
            run_dir/"candidate_position_scores_flat.parquet",
        ], "Step 14 (candidate position scores)")

        
        sh(["python","src/new_race_pipes/15_generate_candidate_info.py",
            "--race-id", rid, "--out-root", args.out_root, "--stamp", stamp])
        expect(run_dir/"candidate_profile_summaries.json", "Step 15 (candidate profiles)")

        
        sh(["python","src/new_race_pipes/16_moral_foundations.py",
            "--race-id", rid, "--out-root", args.out_root, "--stamp", stamp])
        expect_any([
            run_dir/"candidate_moral_foundation_matrix_by_group.json",
            run_dir/"candidate_moral_salience_by_group.csv",
        ], "Step 16 (moral foundations)")

        
        sh(["python","src/new_race_pipes/17_issue_position_ideology.py",
            "--race-id", rid, "--out-root", args.out_root, "--stamp", stamp])
        expect(run_dir/"candidate_ideology_positions.parquet",
            "Step 17 (candidate ideology positions)")
        
                # --- Step 18: socio-demographic weights for issue positions ---
        sh([
            "python","src/new_race_pipes/18_assign_weights_positions_socio_demo.py",
            "--race-id", rid,
            "--out-root", args.out_root,
            "--stamp", stamp,
            # keep passing the same env/model defaults via args if you want later
        ])
        expect(run_dir/"issue_position_group_scores.json",
               "Step 18 (group scores per issue position)")
        expect(run_dir/"issue_variable_importance_weights.json",
               "Step 18 (variable importance weights)")

        # --- Step 19: issue importance distribution by socio-demo group ---
        sh([
            "python","src/new_race_pipes/19_issue_importance_by_socio_demo.py",
            "--race-id", rid,
            "--out-root", args.out_root,
            "--stamp", stamp,
        ])
        expect(run_dir/"issue_importance_by_group.json",
               "Step 19 (issue importance by group)")

        # --- Step 20: aggregate block/precinct-level scores (requires cbg_data in config) ---
        sh([
            "python","src/new_race_pipes/20_aggregate_block_issue_score.py",
            "--config", args.config,
            "--race-id", rid,
            "--out-root", args.out_root,
            "--stamp", stamp,
        ])
        expect(run_dir/"block_issue_alignment.json",
               "Step 20 (block/precinct-level issue alignment)")

        # --- Step 21: candidate × block-group alignment scores ---
        sh([
            "python","src/new_race_pipes/21_score_candidate_alignment.py",
            "--race-id", rid,
            "--out-root", args.out_root,
            "--stamp", stamp,
            "--config", args.config,
        ])
        expect(run_dir/"candidate_issue_block_scores.csv",
               "Step 21 (candidate alignment at block level)")

        # --- Step 22: aggregate candidate alignment to precinct ---
        sh([
            "python", "src/new_race_pipes/22_aggregate_alignment_to_precinct.py",
            "--race-id", rid,
            "--stamp", stamp,
            "--out-root", args.out_root,
            "--config", args.config,
        ])
        expect(run_dir/"precinct_candidate_scores_from_alignment_softmax.csv",
            "Step 22 (aggregate candidate scores to precinct)")

        # --- Step 23: Opposition research (contradictions, moral inconsistencies, attacks) ---
        sh([
            "python", "src/new_race_pipes/23_opposition_research_analysis.py",
            "--race-id", rid,
            "--stamp", stamp,
            "--out-root", args.out_root,
            "--config", args.config,
        ])
        expect(run_dir/"opposition_contradictions.json",
            "Step 23 (opposition contradictions)")
        expect(run_dir/"opposition_moral_inconsistencies.json",
            "Step 23 (opposition moral inconsistencies)")
        expect(run_dir/"opposition_attack_lines.json",
            "Step 23 (opposition attack lines)")

        # --- Step 24: Issue-level opposition research with voter block risks ---
        sh([
            "python", "src/new_race_pipes/24_opposition_research.py",
            "--race-id", rid,
            "--stamp", stamp,
            "--out-root", args.out_root,
            "--config", args.config,
        ])
        expect(run_dir/"opposition_research_analysis.jsonl",
               "Step 24 (opposition research analysis)")


        # --- Step 25: LLM-based socio-demo scoring for each candidate and profile section ---
        sh([
            "python", "src/new_race_pipes/25_score_candidate_by_segment.py",
            "--race-id", rid,
            "--stamp", stamp,
            "--out-root", args.out_root,
        ])
        expect(run_dir/"sociodemo_scores_by_section.jsonl",
            "Step 25 (candidate socio-demographic scoring)")
        
        # --- Step 26: aggregate candidate × segment sociodemo scores ---
        sh([
            "python", "src/new_race_pipes/26_aggregate_sociodemo_scores.py",
            "--race-id", rid,
            "--stamp", stamp,
            "--out-root", args.out_root,
        ])
        expect(run_dir/"candidate_segment_scores_aggregated.json",
            "Step 26 (aggregate sociodemo scores)")


        # --- Step 27: Visibility scores (NewsAPI or CSV) ---

        # 27_compute_google_visibility_scores.py now supports:
        #   --source auto|newsapi|csv
        #   auto   = use CSV if it exists, otherwise NewsAPI
        #   newsapi = force NewsAPI (requires NEWSAPI_KEY in env)
        #   csv    = force CSV (requires cbg_data.google_trends_csv file)
        sh([
            "python", "src/new_race_pipes/27_compute_google_visibility_scores.py",
            "--race-id", rid,
            "--stamp", stamp,
            "--out-root", args.out_root,
            "--config", args.config,
            "--source", args.visibility_source,
        ])
        expect(run_dir/"google_visibility_scores.csv",
               "Step 27 (visibility)")

        # --- Step 28: socio-demo variable importance weights (LLM) ---
        sh([
            "python", "src/new_race_pipes/28_meta_scores_socio_demo_profiles.py",
            "--race-id", rid,
            "--stamp", stamp,
            "--out-root", args.out_root,
            "--config", args.config,
        ])
        expect(run_dir/"sociodemo_variable_weights.json",
            "Step 28 (sociodemo variable importance weights)")

        # --- Step 29: precinct/block-level socio-demo alignment scores ---
        sh([
            "python", "src/new_race_pipes/29_precinct_level_score.py",
            "--race-id", rid,
            "--stamp", stamp,
            "--out-root", args.out_root,
            "--config", args.config,
        ])
        expect(run_dir/"precinct_candidate_scores_sociodemo.csv",
               "Step 29 (precinct-level socio-demo scores)")
        
        # --- Step 30: Blend alignment + sociodemo + visibility + polls + moral salience ---
        sh([
            "python", "src/new_race_pipes/30_blend_alignment_and_sociodemo.py",
            "--race-id", rid,
            "--stamp", stamp,
            "--out-root", args.out_root,
            "--config", args.config,
        ])
        expect(run_dir/"precinct_candidate_scores_composite.csv",
            "Step 30 (precinct composite scores)")        
        

        # --- Step 31: Build geospatial WKT parquet for Athena ---
        sh([
            "python", "src/new_race_pipes/31_build_geo_parquet_with_scores.py",
            "--race-id", rid,
            "--stamp", stamp,
            "--out-root", args.out_root,
            "--config", args.config,
        ])
        expect(run_dir/"blockgroup_candidate_scores.parquet",
            "Step 31 (WKT geometry parquet)")

        # --- Step 31.5: Build MBTiles from WKT parquet (optional, requires tippecanoe) ---
        sh([
            "python", "src/new_race_pipes/31_5_build_mbtiles_from_parquet.py",
            "--race-id", rid,
            "--stamp", stamp,
            "--out-root", args.out_root,
        ])
        expect(run_dir/"blockgroup_candidate_scores.mbtiles",
               "Step 31.5 (MBTiles)")

                # --- Step 32: Flatten key outputs to Parquet for Athena ---
        sh([
            "python", "src/new_race_pipes/32_flatten_outputs_to_parquet.py",
            "--race-id", rid,
            "--stamp", stamp,
            "--out-root", args.out_root,
        ])
        # We don't use expect() here because multiple parquet files are produced,
        # but block_issue_alignment_flat is a good canary:
        # expect(run_dir/"block_issue_alignment_flat.parquet",
        #        "Step 32 (flatten outputs to Parquet)")


        # --- Step 33: Compute socio-demo group weights for gap analysis ---
        sh([
            "python", "src/new_race_pipes/33_group_weights_gap_analysis.py",
            "--race-id", rid,
            "--stamp", stamp,
            "--out-root", args.out_root,
            "--config", args.config,
        ])
        expect(run_dir/"sociodemo_group_weights.parquet",
               "Step 33 (sociodemo group weights)")
        

    print("\n✓ Pipeline complete.")
    print(f"Outputs under {args.out_root}/<race_id>/{stamp}/")

if __name__ == "__main__":
    main()