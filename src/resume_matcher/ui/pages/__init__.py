"""Modular Streamlit application pages."""

from resume_matcher.ui.pages.about import render_about_page
from resume_matcher.ui.pages.analyze import render_analyze_page
from resume_matcher.ui.pages.batch import render_batch_page

__all__ = [
    "render_about_page",
    "render_analyze_page",
    "render_batch_page",
]
