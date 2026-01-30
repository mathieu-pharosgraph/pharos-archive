#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="."

CLEAN=0
if [[ "${1-}" == "--clean" ]]; then
  CLEAN=1
fi

if [[ $CLEAN -eq 1 ]]; then
  echo "🧹 Cleaning prior outputs…"
  rm -f \
    responses_deepseek_ark_2nd.jsonl \
    framing_contrast_ark_2nd.parquet \
    structured_flat_ark_2nd.parquet \
    framing_narratives_enriched_ark_2nd.parquet \
    candidate_position_scores_ark_2nd.json \
    candidate_position_scores_ark_2nd_flat.parquet \
    outputs/issue_position_options_ark_2nd.json \
    outputs/issue_position_clusters_ark_2nd.json \
    outputs/debug_failed_llm_outputs_ark_2nd.json \
    outputs/candidate_moral_foundation_matrix_by_group_ark_2nd.json \
    candidate_moral_foundation_matrix_by_group_ark_2nd_flat.parquet \
    candidate_ideology_positions_ark_2nd.parquet \
    outputs/position_ideology_scores_ark_2nd.json \
    looker_export_ark_2nd.parquet
fi

run() {
  echo "▶ $1"
  python "$1"
}

# 1–16: your existing steps
run src/Arkansas_2nd_district/1_generate_prompt_grid.py
run src/Arkansas_2nd_district/2_run_llm_responses.py
run src/Arkansas_2nd_district/3_analyze_llm_responses.py
run src/Arkansas_2nd_district/4_extract_framing_polarity.py
run src/Arkansas_2nd_district/5_extract_framing_narratives.py
run src/Arkansas_2nd_district/6_extract_structured_insights.py
run src/Arkansas_2nd_district/7_refine_roles_llm.py
run src/Arkansas_2nd_district/8_issue_dimensions_nmf.py
run src/Arkansas_2nd_district/9_prepare_looker_export.py
run src/Arkansas_2nd_district/10_export_distinctive_words_all_candidates.py
run src/Arkansas_2nd_district/11_candidate_issue_responses_by_topic.py
run src/Arkansas_2nd_district/12_extract_issue_positions.py
run src/Arkansas_2nd_district/13_cluster_issue_positions.py
run src/Arkansas_2nd_district/14_score_candidate_issue_positions.py
run src/Arkansas_2nd_district/15_generate_candidate_info.py
run src/Arkansas_2nd_district/16_moral_foundations.py

# Convert all expected files to parquet for the app
run src/Arkansas_2nd_district/convert_to_parquet.py

# 17: ideology scoring (DeepSeek) — must run before convert_to_parquet
run src/Arkansas_2nd_district/17_issue_position_ideology.py



echo "✅ Pipeline completed."
