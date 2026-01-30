import subprocess
import time
from pathlib import Path

# === Define script paths ===
SCRIPT_DIR = Path("src/New_Jersey/")  # adjust if needed
SCRIPTS = [
    
    "18_opposition_research_analysis.py",
    "19_opposition_research.py",
    "20_generate_candidate_info.py",
    "21_score_candidate_by_segment.py",
    "22_aggregate_sociodemo_scores.py",
    "23_meta_scores_socio_demo_profiles.py",
    "24_precinct_level_score.py",
    "25_build_geo_dataframe_with_scores.py"
]

# === Run each script ===
for script_name in SCRIPTS:
    script_path = SCRIPT_DIR / script_name
    print(f"\n🚀 Running {script_name} ...")

    if not script_path.exists():
        print(f"❌ Script not found: {script_path}")
        continue

    start = time.time()
    try:
        result = subprocess.run(
            ["python", str(script_path)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"❌ Error running {script_name}")
        print("STDERR:", e.stderr)
    end = time.time()
    print(f"✅ Finished {script_name} in {end - start:.2f} seconds")

"""
"1_generate_prompt_grid.py",
    "2_run_llm_responses.py",
    "3_analyze_llm_responses.py",
    "4_extract_framing_polarity.py",
    "5_extract_framing_narratives.py",
    "6_extract_structured_insights.py",
    "7_refine_roles_llm.py",
    "8_issue_dimensions_nmf.py",
    "9_prepare_looker_export.py",
    "10_export_distinctive_words_all_candidates.py",
    "11_candidate_issue_responses_by_topic.py",
    "12_extract_issue_positions.py",
    "13_cluster_issue_positions.py",
    "14_score_candidate_issue_positions.py",
    "15_assign_weights_positions_socio_demo.py",
    "16_issue_importance_by_socio_demo.py",
    "17_aggregate_precinct_issue_score.py",
    src/New_Jersey/17.5_score_candidate_alignment_nj.py,
    """