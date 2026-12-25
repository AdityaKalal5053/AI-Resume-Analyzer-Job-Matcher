"""Offline unit and integration tests for Phase 6 exports, Plotly charts, services, and UI."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import joblib
import plotly.graph_objects as go
import pytest

from resume_matcher.config import SAMPLES_DIR
from resume_matcher.genai import MatchExplanation
from resume_matcher.reporting import (
    EXPORT_SCHEMA_VERSION,
    build_batch_csv_export,
    build_csv_export,
    build_json_export,
    build_pdf_report,
    sanitize_csv_cell,
)
from resume_matcher.schemas import ATSReport, JobSpec, MatchResult, ParsedResume, SkillGapResult
from resume_matcher.ui import (
    analyze_batch_resumes,
    analyze_single_resume,
    create_ats_categories_chart,
    create_batch_ranking_chart,
    create_component_breakdown_chart,
    create_overall_score_gauge,
    create_skill_gap_chart,
    has_local_minilm_cache,
    load_synthetic_sample_catalog,
    read_synthetic_sample_bytes,
    try_load_local_encoder,
    try_load_role_classifier,
)
from resume_matcher.ui.services import DEFAULT_ROLE_MODEL_PATH


def _load_sample_inputs() -> tuple[bytes, str, str]:
    catalog = load_synthetic_sample_catalog()
    res_bytes, res_name = read_synthetic_sample_bytes(catalog["resumes"][0]["path"])
    jd_bytes, _ = read_synthetic_sample_bytes(catalog["jobs"][0]["path"])
    return res_bytes, res_name, jd_bytes.decode("utf-8")


def test_sanitize_csv_cell_blocks_formula_injection() -> None:
    assert sanitize_csv_cell("=CMD|' /C calc'!A0") == "'=CMD|' /C calc'!A0"
    assert sanitize_csv_cell("+1+2") == "'+1+2"
    assert sanitize_csv_cell("-100") == "'-100"
    assert sanitize_csv_cell("@SUM(A1)") == "'@SUM(A1)"
    assert sanitize_csv_cell("\tfoo") == "'\tfoo"
    assert sanitize_csv_cell("\rbar") == "'\rbar"
    assert sanitize_csv_cell("normal text") == "normal text"
    assert sanitize_csv_cell(None) == ""


def test_json_csv_and_pdf_exports_privacy_and_xml_safety() -> None:
    # Use fictional-PII synthetic resume (SYN-RES-08) to verify zero raw PII leaks into exports.
    pii_bytes, pii_name = read_synthetic_sample_bytes(
        "resumes/08_marketing_mismatch_with_fictional_pii.txt"
    )
    jd_bytes, _ = read_synthetic_sample_bytes("jobs/01_ml_engineer.txt")
    bundle = analyze_single_resume(
        file_bytes=pii_bytes,
        filename=pii_name,
        jd_text=jd_bytes.decode("utf-8"),
        jd_title="=ML Engineer <Senior> & C++ / .NET",
        jd_company="Fictional Labs",
        encoder=None,
        is_synthetic_demo=True,
    )

    json_bytes = build_json_export(
        bundle.match_result,
        bundle.parsed_resume,
        bundle.job_spec,
        explanation=bundle.explanation,
        include_redacted_text=False,
        is_synthetic_demo=True,
    )
    json_str = json_bytes.decode("utf-8")
    parsed_json = json.loads(json_str)
    assert parsed_json["export_schema_version"] == EXPORT_SCHEMA_VERSION
    assert parsed_json["is_synthetic_demo"] is True
    assert "raw_text" not in parsed_json["resume"]
    assert "clean_text" not in parsed_json["resume"]
    assert "redacted_text" not in parsed_json["resume"]
    assert "jordan.taylor@example.com" not in json_str
    assert "+1-555-0199" not in json_str
    assert "123 Example Street" not in json_str
    assert "01/01/1995" not in json_str

    # Optional redacted_text inclusion still excludes raw PII.
    json_with_red = json.loads(
        build_json_export(
            bundle.match_result,
            bundle.parsed_resume,
            bundle.job_spec,
            include_redacted_text=True,
        ).decode("utf-8")
    )
    assert "redacted_text" in json_with_red["resume"]
    assert "jordan.taylor@example.com" not in json_with_red["resume"]["redacted_text"]

    # Single CSV export: UTF-8-SIG BOM, formula neutralized, zero PII.
    csv_bytes = build_csv_export(
        bundle.match_result,
        bundle.parsed_resume,
        bundle.job_spec,
        skill_detail=bundle.skill_detail,
    )
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
    csv_str = csv_bytes.decode("utf-8-sig")
    assert "'=ML Engineer" in csv_str
    assert "jordan.taylor@example.com" not in csv_str
    assert "+1-555-0199" not in csv_str

    # PDF export survives XML special chars (<, >, &, C++, .NET) without kaleido.
    pdf_bytes = build_pdf_report(
        bundle.match_result,
        bundle.parsed_resume,
        bundle.job_spec,
        explanation=bundle.explanation,
        skill_detail=bundle.skill_detail,
        is_synthetic_demo=True,
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 2000

    # Minimal PDF edge case: empty MatchResult, no ATS, no skills, Gemini explanation label.
    empty_match = MatchResult(
        overall_score=0.0,
        semantic_score=0.0,
        skill_score=0.0,
        lexical_score=0.0,
        experience_score=0.0,
        weights_used={"semantic": 0.4, "skill": 0.3, "lexical": 0.15, "experience": 0.15},
        ats_report=None,
    )
    gem_exp = MatchExplanation(
        source="gemini",
        model_used="gemini-2.5-flash",
        factual_summary={},
        narrative_summary="Sample <escaped> narrative & tips.",
        strengths=["Solid C++ fundamentals."],
        skill_gap_priorities=[],
        ats_improvement_tips=[],
        disclaimer="AI-generated decision support only.",
    )
    min_pdf = build_pdf_report(empty_match, ParsedResume(), JobSpec(), explanation=gem_exp)
    assert min_pdf.startswith(b"%PDF-")


def test_all_five_plotly_charts_and_edge_cases() -> None:
    res_bytes, res_name, jd_text = _load_sample_inputs()
    bundle = analyze_single_resume(
        file_bytes=res_bytes,
        filename=res_name,
        jd_text=jd_text,
        encoder=None,
    )

    f_gauge = create_overall_score_gauge(bundle.match_result.overall_score)
    assert isinstance(f_gauge, go.Figure) and len(f_gauge.data) == 1
    assert f_gauge.layout.margin.l >= 32
    assert f_gauge.layout.margin.r >= 40

    f_comp = create_component_breakdown_chart(bundle.match_result)
    assert isinstance(f_comp, go.Figure) and len(f_comp.data) == 1
    assert f_comp.layout.title.text == "Component Score Breakdown"
    assert len(f_comp.layout.title.text) <= 32
    assert f_comp.layout.xaxis.range[1] >= 120
    assert list(f_comp.layout.xaxis.tickvals) == [0, 20, 40, 60, 80, 100]
    assert f_comp.layout.margin.r >= 32

    f_gap = create_skill_gap_chart(bundle.match_result.skill_gap)
    assert isinstance(f_gap, go.Figure) and len(f_gap.data) == 3

    assert bundle.match_result.ats_report is not None
    f_ats = create_ats_categories_chart(bundle.match_result.ats_report)
    assert isinstance(f_ats, go.Figure) and len(f_ats.data) == 1

    # Standalone ATS (no keywords category) still renders cleanly.
    solo_ats = ATSReport(
        overall_score=80.0,
        category_scores={"parseability": 90.0, "sections": 80.0, "impact": 70.0, "readability": 80.0},
    )
    assert isinstance(create_ats_categories_chart(solo_ats), go.Figure)

    # Batch chart normal & empty.
    f_batch = create_batch_ranking_chart(["#1 — a.txt", "#2 — b.txt"], [bundle.match_result, bundle.match_result])
    assert isinstance(f_batch, go.Figure) and len(f_batch.data) == 1
    f_batch_empty = create_batch_ranking_chart([], [])
    assert isinstance(f_batch_empty, go.Figure) and len(f_batch_empty.data) == 0

    # Empty skill gap still builds 3 stacked bars with non-overlapping legend and aligned height.
    empty_gap_fig = create_skill_gap_chart(SkillGapResult())
    assert len(empty_gap_fig.data) == 3
    assert empty_gap_fig.layout.height == 310
    assert empty_gap_fig.layout.legend.y <= -0.32
    assert empty_gap_fig.layout.margin.b >= 64
    assert empty_gap_fig.layout.xaxis.dtick == 1

    # Populated high-count skill gap uses adaptive ticks, hover templates, and non-zero labels.
    big_gap = SkillGapResult(
        missing_required=[f"skill-{i}" for i in range(12)],
        missing_preferred=["pref-1"],
    )
    big_gap_fig = create_skill_gap_chart(big_gap)
    assert big_gap_fig.layout.xaxis.dtick is None
    assert big_gap_fig.layout.xaxis.nticks == 7
    assert "fullData.name" in big_gap_fig.data[2].hovertemplate
    assert "12" in list(big_gap_fig.data[2].text)
    assert list(big_gap_fig.data[0].text) == ["", "", ""]

    # Component chart matches skill gap height; batch ranking enables y-axis automargin.
    assert f_comp.layout.height == 310
    assert f_batch.layout.yaxis.automargin is True


def test_services_consent_gate_batch_isolation_and_loaders(tmp_path: Path) -> None:
    res_bytes, res_name, jd_text = _load_sample_inputs()

    # Path traversal blocked on synthetic loader.
    with pytest.raises(FileNotFoundError):
        read_synthetic_sample_bytes("../../pyproject.toml")

    # Local loader checks on empty tmp dir (never downloads).
    assert has_local_minilm_cache(tmp_path) is False
    enc, enc_err = try_load_local_encoder(cache_root=tmp_path)
    assert enc is None and enc_err is not None

    clf, clf_err = try_load_role_classifier(tmp_path / "missing.joblib")
    assert clf is None and clf_err is not None

    # Consent gate: enable_gemini=True WITHOUT consent must NOT invoke client_factory.
    called = False

    def _boom_factory(*args: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("Gemini must not be called without explicit consent!")

    no_consent = analyze_single_resume(
        file_bytes=res_bytes,
        filename=res_name,
        jd_text=jd_text,
        enable_gemini=True,
        gemini_consent=False,
        streamlit_secrets={"ENABLE_GEMINI": "true", "GEMINI_API_KEY": "FAKE-KEY"},
        gemini_client_factory=_boom_factory,
    )
    assert called is False
    assert no_consent.explanation.source == "local_fallback"
    assert any("consent" in w.lower() for w in no_consent.warnings)

    # With explicit consent + mocked client -> uses mocked Gemini cleanly.
    fake_json = json.dumps(
        {
            "narrative_summary": "Strong match across core Python and ML tooling.",
            "strengths": ["Python experience"],
            "skill_gap_priorities": ["Verify MLflow"],
            "ats_improvement_tips": [],
        }
    )
    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: SimpleNamespace(text=fake_json)
        )
    )
    with_consent = analyze_single_resume(
        file_bytes=res_bytes,
        filename=res_name,
        jd_text=jd_text,
        enable_gemini=True,
        gemini_consent=True,
        streamlit_secrets={"ENABLE_GEMINI": "true", "GEMINI_API_KEY": "FAKE-KEY"},
        gemini_client_factory=lambda *args: fake_client,
    )
    assert with_consent.explanation.source == "gemini"

    # Batch analysis isolates invalid file without crashing valid files.
    mkt_bytes, mkt_name = read_synthetic_sample_bytes(
        "resumes/08_marketing_mismatch_with_fictional_pii.txt"
    )
    batch = analyze_batch_resumes(
        uploads=[(mkt_bytes, mkt_name), (b"bad", "unsupported.exe"), (res_bytes, res_name)],
        jd_text=jd_text,
    )
    assert len(batch.errors) == 1
    assert batch.errors[0][0] == "unsupported.exe"
    assert len(batch.ranked_results) == 2
    assert batch.ranked_results[0][1].overall_score >= batch.ranked_results[1][1].overall_score

    batch_csv = build_batch_csv_export(batch.ranked_results, batch.resumes, batch.job_spec)
    assert batch_csv.startswith(b"\xef\xbb\xbf")
    assert b"jordan.taylor@example.com" not in batch_csv

    with pytest.raises(ValueError):
        analyze_single_resume(file_bytes=res_bytes, filename=res_name, jd_text="   ")
    with pytest.raises(ValueError):
        analyze_batch_resumes(uploads=[], jd_text=jd_text)
    with pytest.raises(ValueError):
        analyze_batch_resumes(uploads=[(res_bytes, res_name)], jd_text="")


def test_streamlit_apptest_smoke_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Headless Streamlit AppTest exercising all 3 pages, demo runs, and Clear Session Data."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    app_path = Path(SAMPLES_DIR).parents[1] / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert at.title[0].value == "AI Resume Analyzer & Job Matcher"

    # Verify default auxiliary role classifier checkbox remains lazy/off.
    role_cb = next(cb for cb in at.sidebar.checkbox if "Role Classifier" in cb.label)
    assert role_cb.value is False

    # Disable semantic encoder in headless smoke test so it stays instant & offline.
    for cb in at.sidebar.checkbox:
        if "MiniLM" in cb.label:
            cb.set_value(False)
    at.run()
    assert not at.exception

    # Run full Single Resume Analysis using synthetic demo resume + JD.
    res_box = next(sb for sb in at.selectbox if "demo resume" in sb.label.lower())
    jd_box = next(sb for sb in at.selectbox if "demo JD" in sb.label)
    res_box.set_value(res_box.options[1])
    jd_box.set_value(jd_box.options[1])
    at.run()
    analyze_btn = next(b for b in at.button if b.label == "Analyze Match")
    analyze_btn.click().run()
    assert not at.exception
    assert "single_analysis_bundle" in at.session_state

    # Run Clear Session Data and verify session state is purged.
    clear_btn = next(b for b in at.sidebar.button if b.label == "Clear Session Data")
    clear_btn.click().run()
    assert not at.exception
    assert "single_analysis_bundle" not in at.session_state

    # Navigate to Batch Ranking and execute the 8-resume synthetic demo batch.
    at.sidebar.radio[0].set_value("Batch Ranking").run()
    assert not at.exception
    demo_batch_cb = next(cb for cb in at.checkbox if "all 8 synthetic" in cb.label.lower())
    demo_batch_cb.set_value(True)
    batch_jd_box = next(sb for sb in at.selectbox if "demo JD" in sb.label)
    batch_jd_box.set_value(batch_jd_box.options[1])
    at.run()
    rank_btn = next(b for b in at.button if b.label == "Rank Resumes")
    rank_btn.click().run()
    assert not at.exception
    assert "batch_analysis_bundle" in at.session_state

    # Navigate to Methodology & Privacy and verify exactly one disclaimer info banner.
    at.sidebar.radio[0].set_value("Methodology & Privacy").run()
    assert not at.exception
    disclaimer_infos = [
        el for el in at.info if "never for automated hiring or rejection" in el.value.lower()
    ]
    assert len(disclaimer_infos) == 1


def test_role_classifier_default_e1_loader_and_fallbacks(tmp_path: Path) -> None:
    """Verify E1 default path, explicit missing/corrupt errors, and non-scoring integration."""
    assert DEFAULT_ROLE_MODEL_PATH.name == "role_classifier_e1.joblib"

    # Missing file reports the requested filename (no silent fallback to B0).
    missing_clf, missing_err = try_load_role_classifier(tmp_path / "missing_e1.joblib")
    assert missing_clf is None
    assert missing_err is not None
    assert "missing_e1.joblib" in missing_err
    assert "role_classifier.joblib" not in missing_err

    # Corrupt bytes fail gracefully with a clear exception-type warning.
    corrupt_path = tmp_path / "corrupt.joblib"
    corrupt_path.write_bytes(b"not-a-valid-joblib-payload")
    corrupt_clf, corrupt_err = try_load_role_classifier(corrupt_path)
    assert corrupt_clf is None
    assert corrupt_err is not None
    assert "Could not load role classifier" in corrupt_err

    # Valid joblib object missing required RoleClassifier keys fails gracefully.
    invalid_payload_path = tmp_path / "invalid_payload.joblib"
    joblib.dump({"unexpected": True}, invalid_payload_path)
    inv_clf, inv_err = try_load_role_classifier(invalid_payload_path)
    assert inv_clf is None
    assert inv_err is not None
    assert "ValueError" in inv_err

    # Live artifact check (skips cleanly in environments without local gitignored model binary).
    if not DEFAULT_ROLE_MODEL_PATH.exists():
        pytest.skip("Local role_classifier_e1.joblib artifact not present.")

    clf, clf_err = try_load_role_classifier()
    assert clf_err is None
    assert clf is not None
    assert clf.model_name == "E1_soft_50_50"
    assert len(clf.classes_) == 24

    res_bytes, res_name, jd_text = _load_sample_inputs()
    without_clf = analyze_single_resume(
        file_bytes=res_bytes,
        filename=res_name,
        jd_text=jd_text,
        role_classifier=None,
    )
    with_clf = analyze_single_resume(
        file_bytes=res_bytes,
        filename=res_name,
        jd_text=jd_text,
        role_classifier=clf,
    )
    assert with_clf.match_result.overall_score == without_clf.match_result.overall_score
    preds = with_clf.match_result.predicted_role_categories
    assert len(preds) == 3
    assert all(isinstance(cat, str) and 0.0 <= prob <= 1.0 for cat, prob in preds)
    assert sum(prob for _, prob in preds) <= 1.0 + 1e-6
