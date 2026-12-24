"""Streamlit UI components and Plotly visualization helpers."""

from resume_matcher.ui.charts import (
    create_ats_categories_chart,
    create_batch_ranking_chart,
    create_component_breakdown_chart,
    create_overall_score_gauge,
    create_skill_gap_chart,
)
from resume_matcher.ui.services import (
    BatchAnalysisBundle,
    SingleAnalysisBundle,
    analyze_batch_resumes,
    analyze_single_resume,
    has_local_minilm_cache,
    load_synthetic_sample_catalog,
    read_synthetic_sample_bytes,
    resolve_local_hf_cache_dir,
    try_load_local_encoder,
    try_load_role_classifier,
)

__all__ = [
    "BatchAnalysisBundle",
    "SingleAnalysisBundle",
    "analyze_batch_resumes",
    "analyze_single_resume",
    "create_ats_categories_chart",
    "create_batch_ranking_chart",
    "create_component_breakdown_chart",
    "create_overall_score_gauge",
    "create_skill_gap_chart",
    "has_local_minilm_cache",
    "load_synthetic_sample_catalog",
    "read_synthetic_sample_bytes",
    "resolve_local_hf_cache_dir",
    "try_load_local_encoder",
    "try_load_role_classifier",
]
