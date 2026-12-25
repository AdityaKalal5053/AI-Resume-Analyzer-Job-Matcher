"""Pure Plotly figure builders aligned with the project's light Streamlit theme."""

from __future__ import annotations

from collections.abc import Sequence

import plotly.graph_objects as go

from resume_matcher.schemas import ATSReport, MatchResult, SkillGapResult

_PRIMARY_BLUE = "#2563EB"
_TEAL = "#0D9488"
_AMBER = "#D97706"
_CORAL = "#DC2626"
_SLATE = "#0F172A"
_MUTED = "#64748B"
_SURFACE = "#F8FAFC"


def _apply_base_layout(fig: go.Figure, title: str, *, height: int = 300) -> go.Figure:
    fig.update_layout(
        title={"text": title, "font": {"size": 15, "color": _SLATE}},
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor=_SURFACE,
        font={"color": _SLATE, "family": "sans-serif", "size": 12},
        margin={"l": 20, "r": 24, "t": 48, "b": 28},
    )
    return fig


def create_overall_score_gauge(overall_score: float) -> go.Figure:
    """Create a 0-100 gauge indicator framed strictly as decision support."""
    score = max(0.0, min(100.0, float(overall_score)))
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 30, "color": _SLATE}},
            title={
                "text": "Match Index (Decision Support Only)",
                "font": {"size": 14, "color": _MUTED},
            },
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": _MUTED},
                "bar": {"color": _PRIMARY_BLUE},
                "bgcolor": "#FFFFFF",
                "borderwidth": 1,
                "bordercolor": "#CBD5E1",
                "steps": [
                    {"range": [0, 35], "color": "#FEE2E2"},
                    {"range": [35, 55], "color": "#FEF3C7"},
                    {"range": [55, 75], "color": "#DBEAFE"},
                    {"range": [75, 100], "color": "#CCFBF1"},
                ],
            },
        )
    )
    fig = _apply_base_layout(fig, "Overall Hybrid Match Score", height=270)
    fig.update_layout(margin={"l": 36, "r": 44, "t": 52, "b": 28})
    return fig


def create_component_breakdown_chart(match_result: MatchResult) -> go.Figure:
    """Horizontal bar chart showing Semantic, Skill, Lexical, and Experience scores."""
    order = [
        ("experience", "Experience"),
        ("lexical", "Lexical"),
        ("skill", "Skill Overlap"),
        ("semantic", "Semantic"),
    ]
    labels = [
        f"{display} ({match_result.weights_used.get(key, 0.0) * 100:.0f}%)"
        for key, display in order
    ]
    values = [float(getattr(match_result, f"{key}_score")) for key, _ in order]
    bar_colors = ["#6366F1", "#0EA5E9", _TEAL, _PRIMARY_BLUE]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker={"color": bar_colors},
            text=[f"{v:.1f}" for v in values],
            textposition="outside",
            hovertemplate="%{y}: <b>%{x:.1f}/100</b><extra></extra>",
        )
    )
    fig.update_xaxes(
        range=[0, 122],
        tickvals=[0, 20, 40, 60, 80, 100],
        title="Score (0–100)",
    )
    fig.update_yaxes(title="")
    fig = _apply_base_layout(fig, "Component Score Breakdown", height=310)
    fig.update_layout(margin={"l": 20, "r": 36, "t": 48, "b": 42})
    return fig


def create_skill_gap_chart(skill_gap: SkillGapResult) -> go.Figure:
    """Stacked horizontal bar chart comparing matched vs missing skills across tiers."""
    tiers = ["general", "preferred", "required"]
    display = ["General", "Preferred", "Required"]

    exact_counts = [sum(1 for m in skill_gap.exact_matches if m.tier == t) for t in tiers]
    semantic_counts = [sum(1 for m in skill_gap.semantic_matches if m.tier == t) for t in tiers]
    missing_counts = [
        len(skill_gap.missing_general),
        len(skill_gap.missing_preferred),
        len(skill_gap.missing_required),
    ]

    def _labels(counts: list[int]) -> list[str]:
        return [str(c) if c > 0 else "" for c in counts]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Matched (Exact)",
                y=display,
                x=exact_counts,
                orientation="h",
                marker_color=_TEAL,
                text=_labels(exact_counts),
                textposition="inside",
                insidetextanchor="middle",
                hovertemplate="%{y} — %{fullData.name}: <b>%{x}</b><extra></extra>",
            ),
            go.Bar(
                name="Matched (Semantic)",
                y=display,
                x=semantic_counts,
                orientation="h",
                marker_color="#38BDF8",
                text=_labels(semantic_counts),
                textposition="inside",
                insidetextanchor="middle",
                hovertemplate="%{y} — %{fullData.name}: <b>%{x}</b><extra></extra>",
            ),
            go.Bar(
                name="Missing",
                y=display,
                x=missing_counts,
                orientation="h",
                marker_color=_CORAL,
                text=_labels(missing_counts),
                textposition="inside",
                insidetextanchor="middle",
                hovertemplate="%{y} — %{fullData.name}: <b>%{x}</b><extra></extra>",
            ),
        ]
    )
    max_total = max(
        (e + s + m for e, s, m in zip(exact_counts, semantic_counts, missing_counts, strict=True)),
        default=0,
    )
    fig.update_layout(
        barmode="stack",
        legend={
            "orientation": "h",
            "y": -0.38,
            "yanchor": "top",
            "x": 0.5,
            "xanchor": "center",
        },
    )
    if max_total <= 8:
        fig.update_xaxes(title="Skill Count", dtick=1, rangemode="tozero")
    else:
        fig.update_xaxes(title="Skill Count", nticks=7, rangemode="tozero")
    fig.update_yaxes(title="")
    fig = _apply_base_layout(fig, "Matched vs Missing Skills by Tier", height=310)
    fig.update_layout(margin={"l": 20, "r": 24, "t": 48, "b": 72})
    return fig


def create_ats_categories_chart(ats_report: ATSReport) -> go.Figure:
    """Horizontal bar chart of transparent ATS-readiness category scores."""
    display_map = {
        "readability": "Readability",
        "impact": "Impact Language",
        "keywords": "JD Keywords",
        "sections": "Section Completeness",
        "parseability": "Parseability",
    }
    ordered_keys = [k for k in display_map if k in ats_report.category_scores]
    labels = [display_map[k] for k in ordered_keys]
    values = [float(ats_report.category_scores[k]) for k in ordered_keys]
    bar_colors = [_TEAL if v >= 70 else (_AMBER if v >= 50 else _CORAL) for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker={"color": bar_colors},
            text=[f"{v:.1f}" for v in values],
            textposition="outside",
            hovertemplate="%{y}: <b>%{x:.1f}/100</b><extra></extra>",
        )
    )
    fig.add_vline(
        x=70,
        line_dash="dash",
        line_color=_MUTED,
        annotation_text="Target 70",
        annotation_position="top",
    )
    fig.update_xaxes(range=[0, 112], title="Heuristic Score (0–100)")
    fig.update_yaxes(title="")
    return _apply_base_layout(fig, "ATS-Readiness Category Breakdown (Heuristic)", height=290)


def create_batch_ranking_chart(
    ranked_labels: Sequence[str],
    ranked_results: Sequence[MatchResult],
) -> go.Figure:
    """Horizontal bar chart ranking multiple candidates by overall match index."""
    if not ranked_labels or not ranked_results:
        fig = go.Figure()
        fig.update_xaxes(range=[0, 100])
        return _apply_base_layout(fig, "Batch Resume Ranking (No Results)", height=240)

    # Reverse order so rank #1 renders at the top.
    labels = list(reversed(ranked_labels))
    results = list(reversed(ranked_results))
    scores = [float(r.overall_score) for r in results]
    custom = [
        [r.semantic_score, r.skill_score, r.lexical_score, r.experience_score] for r in results
    ]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker={"color": _PRIMARY_BLUE},
            text=[f"{s:.1f}" for s in scores],
            textposition="outside",
            customdata=custom,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Overall: %{x:.1f}/100<br>"
                "Semantic: %{customdata[0]:.1f} | Skill: %{customdata[1]:.1f}<br>"
                "Lexical: %{customdata[2]:.1f} | Exp: %{customdata[3]:.1f}<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(range=[0, 112], title="Overall Match Score (0–100)")
    fig.update_yaxes(title="", automargin=True)
    height = max(260, min(620, 90 + 38 * len(labels)))
    fig = _apply_base_layout(fig, "Batch Resume Ranking (Decision Support Only)", height=height)
    fig.update_layout(margin={"l": 16, "r": 36, "t": 50, "b": 38})
    return fig
