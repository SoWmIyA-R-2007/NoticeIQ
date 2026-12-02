"""
NoticeIQ — AI-Powered Academic Notice Intelligence & Action Assistant.
Tagline: Understand. Verify. Prioritize. Act.

Streamlit frontend orchestrating multi-format document processing, Gemini API
structured extraction, evidence traceability, integrity checking, student relevance
intelligence, smart action planning, and contextual Q&A.
"""

from __future__ import annotations

import base64
import json
import sys
from datetime import date, datetime
from html import escape
from pathlib import Path
from typing import List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from action_planner import build_action_plan
from gemini_service import (
    DEFAULT_GEMINI_MODEL,
    SUPPORTED_GEMINI_MODELS,
    analyze_notice_with_gemini,
    ask_notice_with_gemini,
    resolve_gemini_api_key,
    verify_gemini_connection,
)
from notice_processor import (
    NoticeProcessingError,
    SAMPLE_ACADEMIC_NOTICE,
    process_direct_text,
    process_pdf_bytes,
)
from relevance_engine import (
    compute_completeness_report,
    evaluate_student_relevance,
    validate_and_augment_integrity_issues,
)
from schemas import (
    EvidenceField,
    ExtractedNoticeIntelligence,
    NoticeAnalysisResult,
    ProcessedNotice,
    StudentProfile,
)

# ---------------------------------------------------------------------------
# Page Config & Theme CSS (White, Navy #0F2942, Electric Blue #2563EB)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="NoticeIQ | Academic Notice Intelligence & Action Assistant",
    page_icon=str(PROJECT_ROOT / "assets" / "logo.png"),
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _logo_base64() -> str:
    logo_path = PROJECT_ROOT / "assets" / "logo.png"
    if logo_path.exists():
        return base64.b64encode(logo_path.read_bytes()).decode("ascii")
    return ""


def inject_noticeiq_css() -> None:
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    scroll-behavior: smooth !important;
}
header[data-testid="stHeader"] { display: none !important; }
#MainMenu, footer, div[data-testid="stToolbar"] { visibility: hidden; display: none !important; }

.main .block-container {
    padding-top: 0 !important;
    padding-bottom: 2rem !important;
    max-width: 1220px !important;
}

.niq-header-wrap {
    position: sticky;
    top: 0;
    z-index: 999;
    background: rgba(255, 255, 255, 0.96);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid #E2E8F0;
    margin-left: -1.5rem;
    margin-right: -1.5rem;
    padding: 0 1.5rem;
}
.niq-header {
    max-width: 1180px;
    margin: 0 auto;
    height: 70px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
}
.niq-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    text-decoration: none !important;
    color: #0F2942 !important;
}
.niq-nav {
    display: flex;
    align-items: center;
    gap: 20px;
    flex-wrap: wrap;
}
.niq-nav a {
    color: #475569 !important;
    text-decoration: none !important;
    font-size: 0.88rem;
    font-weight: 600;
}
.niq-nav a:hover { color: #2563EB !important; }
.niq-hero {
    background: linear-gradient(135deg, #0F2942 0%, #173B61 65%, #1E4E8C 100%);
    color: #FFFFFF;
    border-radius: 18px;
    padding: 32px 36px;
    margin: 20px 0 24px 0;
    box-shadow: 0 10px 28px rgba(15, 41, 66, 0.14);
}
.niq-eyebrow {
    display: inline-block;
    background: rgba(37, 99, 235, 0.25);
    border: 1px solid rgba(147, 197, 253, 0.35);
    color: #DBEAFE;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 4px 12px;
    border-radius: 999px;
    margin-bottom: 10px;
}
.niq-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    margin-bottom: 14px;
}
.niq-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 16px;
}
@media (max-width: 900px) {
    .niq-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .niq-nav { display: none; }
}
@media (max-width: 560px) {
    .niq-kpi-grid { grid-template-columns: 1fr; }
}
.niq-kpi-card {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 14px 16px;
}
.niq-kpi-label { font-size: 0.78rem; font-weight: 600; color: #64748B; text-transform: uppercase; }
.niq-kpi-value { font-size: 1.25rem; font-weight: 700; color: #0F2942; margin-top: 4px; }
.niq-kpi-sub { font-size: 0.8rem; color: #475569; margin-top: 4px; }
.niq-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
}
.niq-section-head {
    margin-top: 24px;
    margin-bottom: 12px;
    padding-bottom: 6px;
    border-bottom: 2px solid #F1F5F9;
}
.niq-section-title {
    font-size: 1.3rem;
    font-weight: 800;
    color: #0F2942;
    margin: 0;
}
.niq-section-sub {
    font-size: 0.88rem;
    color: #64748B;
    margin: 3px 0 0 0;
}
.niq-footer {
    background: #F4F6FA;
    border-top: 1px solid #E2E8F0;
    margin-top: 40px;
    padding: 24px 28px;
    border-radius: 14px;
    color: #475569;
    font-size: 0.86rem;
}
</style>
""",
        unsafe_allow_html=True,
    )


inject_noticeiq_css()


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------

def init_state() -> None:
    defaults = {
        "processed_notice": None,
        "processing_error": None,
        "pasted_notice_text": "",
        "analysis_bundle": None,
        "analysis_error": None,
        "qa_history": [],
        "session_api_key": "",
        "conn_status": None,
        "completed_tasks": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()


# ---------------------------------------------------------------------------
# Visualization Builders (Strictly Data-Driven via Plotly)
# ---------------------------------------------------------------------------

def build_evidence_status_chart(intelligence: ExtractedNoticeIntelligence) -> go.Figure:
    """Bar chart showing Evidence Status across all 11 extracted notice attributes."""
    attrs = [
        "notice_title",
        "organizing_body",
        "event_date",
        "registration_deadline",
        "venue",
        "eligibility",
        "registration_procedure",
        "registration_fee",
        "required_materials",
        "contact_information",
        "event_duration",
    ]
    counts = {"Supported by source": 0, "Ambiguous in source": 0, "Unavailable": 0}
    for attr in attrs:
        field: EvidenceField = getattr(intelligence, attr)
        counts[field.status] = counts.get(field.status, 0) + 1

    labels = list(counts.keys())
    values = list(counts.values())
    colors = ["#16A34A", "#D97706", "#94A3B8"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker=dict(color=colors, cornerradius=6),
                text=values,
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Fields: %{y}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        template="plotly_white",
        title=dict(text="Evidence Status Across 11 Extracted Fields", font=dict(size=15, color="#0F2942")),
        height=300,
        margin=dict(l=20, r=20, t=48, b=24),
        yaxis=dict(title="Field Count", dtick=1, range=[0, max(values) + 2], gridcolor="#E2E8F0"),
        xaxis=dict(title=None, showgrid=False),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
    )
    return fig


def build_timeline_chart(intelligence: ExtractedNoticeIntelligence) -> Optional[go.Figure]:
    """Chronological timeline plot when multiple ISO dates are present in the notice."""
    dated_events = [ev for ev in intelligence.timeline_dates if ev.date_iso]
    if len(dated_events) < 2:
        return None

    sorted_events = sorted(dated_events, key=lambda e: e.date_iso or "")
    color_map = {
        "Deadline": "#DC2626",
        "Event": "#2563EB",
        "Submission": "#D97706",
        "Other": "#0F2942",
    }

    fig = go.Figure()
    for ev in sorted_events:
        fig.add_trace(
            go.Scatter(
                x=[ev.date_iso],
                y=[ev.label],
                mode="markers+text",
                marker=dict(size=14, color=color_map.get(ev.event_type, "#2563EB")),
                text=[ev.date_display],
                textposition="middle right",
                name=ev.event_type,
                hovertemplate=f"<b>{ev.label}</b><br>Date: {ev.date_display}<br>Type: {ev.event_type}<extra></extra>",
            )
        )

    fig.update_layout(
        template="plotly_white",
        title=dict(text="Extracted Notice Timeline", font=dict(size=15, color="#0F2942")),
        height=max(240, 75 * len(sorted_events) + 90),
        margin=dict(l=20, r=110, t=48, b=30),
        xaxis=dict(title="Date", gridcolor="#E2E8F0"),
        yaxis=dict(title=None, autorange="reversed", gridcolor="#F1F5F9"),
        showlegend=False,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
    )
    return fig


def _status_badge_html(status: str) -> str:
    styles = {
        "Supported by source": ("#DCFCE7", "#166534"),
        "Ambiguous in source": ("#FEF3C7", "#92400E"),
        "Unavailable": ("#F1F5F9", "#475569"),
        "HIGH": ("#FEE2E2", "#991B1B"),
        "MEDIUM": ("#FEF3C7", "#92400E"),
        "LOW": ("#DBEAFE", "#1E40AF"),
        "High": ("#FEE2E2", "#991B1B"),
        "Medium": ("#FEF3C7", "#92400E"),
        "Low": ("#DBEAFE", "#1E40AF"),
        "HIGHLY RELEVANT": ("#DCFCE7", "#166534"),
        "PARTIALLY RELEVANT": ("#FEF3C7", "#92400E"),
        "NOT CURRENTLY ELIGIBLE": ("#FEE2E2", "#991B1B"),
        "NEEDS VERIFICATION": ("#E0E7FF", "#1E3A8A"),
        "Upcoming": ("#DBEAFE", "#1E40AF"),
        "Due soon": ("#FEF3C7", "#92400E"),
        "Past deadline": ("#FEE2E2", "#991B1B"),
        "Date unavailable": ("#F1F5F9", "#475569"),
    }
    bg, fg = styles.get(status, ("#F1F5F9", "#334155"))
    return f'<span class="niq-badge" style="background:{bg};color:{fg};">{escape(status)}</span>'


# ---------------------------------------------------------------------------
# 1. HEADER & WELCOME HERO
# ---------------------------------------------------------------------------

logo_b64 = _logo_base64()
logo_img_tag = (
    f'<img src="data:image/png;base64,{logo_b64}" width="38" height="38" style="border-radius:10px;" alt="NoticeIQ Logo"/>'
    if logo_b64
    else ""
)

st.markdown(
    f"""
<div class="niq-header-wrap">
  <div class="niq-header">
    <a href="#top" class="niq-brand">
      {logo_img_tag}
      <div>
        <div style="font-size:1.15rem;font-weight:800;line-height:1.1;">NoticeIQ</div>
        <div style="font-size:0.74rem;color:#64748B;font-weight:600;">Understand. Verify. Prioritize. Act.</div>
      </div>
    </a>
    <nav class="niq-nav">
      <a href="#input">Input</a>
      <a href="#dashboard">Dashboard</a>
      <a href="#evidence">Evidence</a>
      <a href="#integrity">Integrity</a>
      <a href="#actions">Action Plan</a>
      <a href="#qa">Ask Notice</a>
      <a href="#demo">Demo</a>
    </nav>
  </div>
</div>
<div id="top"></div>
<section class="niq-hero">
  <span class="niq-eyebrow">Gemini AI · Evidence-Grounded Academic Intelligence</span>
  <h1 style="margin:0 0 8px 0;font-size:2rem;font-weight:800;letter-spacing:-0.02em;">
    Turn Lengthy College Notices into Verified Action Plans
  </h1>
  <p style="margin:0;color:#E2E8F0;font-size:1rem;max-width:780px;line-height:1.55;">
    Upload a campus PDF or paste an announcement. NoticeIQ extracts key facts with source citations,
    detects missing or conflicting details, checks eligibility against your student profile, and builds a prioritized checklist.
  </p>
</section>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 2. NOTICE INPUT, PREVIEW & STUDENT PROFILE PANEL
# ---------------------------------------------------------------------------

st.markdown(
    '<div id="input" class="niq-section-head">'
    '<h2 class="niq-section-title">1. Notice Input &amp; Student Context</h2>'
    '<p class="niq-section-sub">Provide an academic notice via PDF or direct text, then optionally personalize relevance checks with your student profile.</p>'
    "</div>",
    unsafe_allow_html=True,
)

_, key_src = resolve_gemini_api_key(st.session_state.get("session_api_key", ""))
with st.expander("Gemini API Configuration & Model Settings", expanded=False):
    c_set1, c_set2, c_set3 = st.columns([1.2, 1.3, 1.0])
    with c_set1:
        selected_model = st.selectbox(
            "Gemini Model",
            options=SUPPORTED_GEMINI_MODELS,
            index=SUPPORTED_GEMINI_MODELS.index(DEFAULT_GEMINI_MODEL)
            if DEFAULT_GEMINI_MODEL in SUPPORTED_GEMINI_MODELS
            else 0,
        )
    with c_set2:
        key_input = st.text_input(
            "Session GEMINI_API_KEY (Optional Override)",
            value=st.session_state.get("session_api_key", ""),
            type="password",
            help="Stored only in session memory. Leave blank to use .streamlit/secrets.toml or environment GEMINI_API_KEY.",
        )
        st.session_state["session_api_key"] = key_input
        src_labels = {
            "session_input": "Session Input",
            "streamlit_secrets": "Streamlit Secrets",
            "environment_variable": "Environment Variable",
            "none": "Not Configured",
        }
        st.caption(f"Credential Source: **{src_labels.get(key_src, 'Not Configured')}**")
    with c_set3:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        if st.button("Verify Gemini Connection", use_container_width=True):
            with st.spinner(f"Checking {selected_model}..."):
                st.session_state["conn_status"] = verify_gemini_connection(
                    api_key=key_input,
                    model_name=selected_model,
                )

    if st.session_state.get("conn_status"):
        cs = st.session_state["conn_status"]
        if cs["ok"]:
            st.success(cs["message"])
        else:
            st.error(cs["message"])

in_col_left, in_col_right = st.columns([1.3, 1.0], gap="large")

with in_col_left:
    tab_pdf, tab_text = st.tabs(["Upload PDF Notice", "Direct Text Input"])

    with tab_pdf:
        uploaded_pdf = st.file_uploader(
            "Upload Academic Notice PDF (max 10 MB)",
            type=["pdf"],
            key="notice_pdf_uploader",
        )
        if uploaded_pdf is not None:
            if st.button("Extract Text from PDF", use_container_width=True):
                try:
                    processed = process_pdf_bytes(uploaded_pdf.read(), filename=uploaded_pdf.name)
                    st.session_state["processed_notice"] = processed
                    st.session_state["processing_error"] = None
                    st.session_state["analysis_bundle"] = None
                    st.session_state["qa_history"] = []
                except NoticeProcessingError as exc:
                    st.session_state["processed_notice"] = None
                    st.session_state["processing_error"] = exc.message

    with tab_text:
        pasted = st.text_area(
            "Paste Academic Notice Text",
            value=st.session_state.get("pasted_notice_text", ""),
            height=190,
            placeholder="Paste college circular, workshop notice, placement drive announcement, or scholarship details here...",
        )
        st.session_state["pasted_notice_text"] = pasted

        t_btn1, t_btn2 = st.columns(2)
        with t_btn1:
            if st.button("Load Sample Academic Notice", use_container_width=True):
                st.session_state["pasted_notice_text"] = SAMPLE_ACADEMIC_NOTICE
                try:
                    st.session_state["processed_notice"] = process_direct_text(SAMPLE_ACADEMIC_NOTICE)
                    st.session_state["processing_error"] = None
                    st.session_state["analysis_bundle"] = None
                    st.session_state["qa_history"] = []
                except NoticeProcessingError as exc:
                    st.session_state["processing_error"] = exc.message
                st.rerun()
        with t_btn2:
            if st.button("Prepare Pasted Text", use_container_width=True):
                try:
                    processed = process_direct_text(st.session_state["pasted_notice_text"])
                    st.session_state["processed_notice"] = processed
                    st.session_state["processing_error"] = None
                    st.session_state["analysis_bundle"] = None
                    st.session_state["qa_history"] = []
                except NoticeProcessingError as exc:
                    st.session_state["processed_notice"] = None
                    st.session_state["processing_error"] = exc.message

with in_col_right:
    with st.container(border=True):
        st.markdown("#### Optional Student Profile")
        st.caption("Used to check relevance and stated eligibility conditions.")
        dept = st.text_input(
            "Department / Branch",
            placeholder="e.g., Information Technology, Computer Science",
            key="student_dept",
        )
        acad_year = st.selectbox(
            "Academic Year",
            options=["", "1st Year", "2nd Year", "3rd Year", "4th Year", "Postgraduate"],
            key="student_year",
        )
        interests_raw = st.text_input(
            "Interests (comma-separated)",
            placeholder="e.g., AI, Machine Learning, Web Development",
            key="student_interests",
        )
        pref_cats = st.multiselect(
            "Preferred Opportunity Categories",
            options=[
                "Workshop",
                "Internship",
                "Hackathon",
                "Placement Drive",
                "Certification",
                "Seminar",
                "Scholarship",
                "Examination",
            ],
            key="student_categories",
        )

if st.session_state.get("processing_error"):
    st.error(st.session_state["processing_error"])

# Display Extracted Notice Preview BEFORE Analysis (Feature 1 requirement)
active_notice: Optional[ProcessedNotice] = st.session_state.get("processed_notice")
if active_notice is not None:
    with st.expander(
        f"Extracted Notice Preview — {active_notice.source_type.upper()} "
        f"({active_notice.total_pages} page(s), {active_notice.char_count:,} chars)",
        expanded=True,
    ):
        for w in active_notice.warnings:
            st.warning(w)
        st.text_area(
            "Extracted Source Text (Read-Only Preview)",
            value=active_notice.cleaned_text,
            height=170,
            disabled=True,
            label_visibility="collapsed",
        )

# Analyze CTA
analyze_clicked = st.button("Analyze Notice with Gemini AI", type="primary", use_container_width=True)
if analyze_clicked:
    # Auto-process pasted text if user typed directly and clicked Analyze without clicking Prepare
    if active_notice is None and st.session_state.get("pasted_notice_text", "").strip():
        try:
            active_notice = process_direct_text(st.session_state["pasted_notice_text"])
            st.session_state["processed_notice"] = active_notice
            st.session_state["processing_error"] = None
        except NoticeProcessingError as exc:
            st.session_state["processing_error"] = exc.message
            st.error(exc.message)

    if active_notice is None:
        st.error("Please upload a valid PDF or paste/load notice text before analyzing.")
    else:
        interests_list = [i.strip() for i in st.session_state.get("student_interests", "").split(",") if i.strip()]
        profile = StudentProfile(
            department=st.session_state.get("student_dept", "").strip(),
            academic_year=st.session_state.get("student_year", "").strip(),
            interests=interests_list,
            preferred_categories=list(st.session_state.get("student_categories", [])),
        )

        with st.spinner(f"Analyzing notice with {selected_model} (extracting evidence, checking integrity, planning actions)..."):
            gem_resp = analyze_notice_with_gemini(
                processed=active_notice,
                student_profile=profile,
                api_key=st.session_state.get("session_api_key", ""),
                model_name=selected_model,
            )

        if not gem_resp.success or gem_resp.data is None:
            st.session_state["analysis_bundle"] = None
            st.session_state["analysis_error"] = gem_resp.error_message
            st.error(gem_resp.error_message or "Gemini analysis failed.")
        else:
            intel: ExtractedNoticeIntelligence = gem_resp.data
            completeness = compute_completeness_report(intel)
            integrity_issues = validate_and_augment_integrity_issues(intel)
            relevance = evaluate_student_relevance(intel, student_profile=profile)
            action_plan = build_action_plan(intel, reference_date=date.today())

            bundle = NoticeAnalysisResult(
                intelligence=intel,
                completeness=completeness,
                integrity_issues=integrity_issues,
                relevance=relevance,
                action_plan=action_plan,
                model_used=gem_resp.model_used,
                cached=gem_resp.cached,
                analyzed_at_iso=datetime.now().isoformat(timespec="seconds"),
            )
            st.session_state["analysis_bundle"] = bundle
            st.session_state["analysis_error"] = None
            st.session_state["completed_tasks"] = {}
            cache_tag = " (served from cache)" if gem_resp.cached else ""
            st.success(f"Analysis complete using {gem_resp.model_used}{cache_tag}.")


# ---------------------------------------------------------------------------
# 3. INTELLIGENCE DASHBOARD & ANALYTICS
# ---------------------------------------------------------------------------

bundle: Optional[NoticeAnalysisResult] = st.session_state.get("analysis_bundle")

st.markdown(
    '<div id="dashboard" class="niq-section-head">'
    '<h2 class="niq-section-title">2. Notice Intelligence Dashboard</h2>'
    '<p class="niq-section-sub">Structured summary, extracted facts, information completeness, and chronological timeline.</p>'
    "</div>",
    unsafe_allow_html=True,
)

if bundle is None:
    st.info(
        "No active analysis yet. Load the sample notice or upload your own PDF above, then click **Analyze Notice with Gemini AI**."
    )
else:
    intel = bundle.intelligence
    comp = bundle.completeness

    # Summary Banner Card
    title_val = intel.notice_title.value or "Untitled Academic Notice"
    cache_note = "Cached" if bundle.cached else "Live Gemini API"
    st.markdown(
        f"""
<div class="niq-card">
  <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-bottom:8px;">
    <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
      <span class="niq-badge" style="background:#DBEAFE;color:#1E40AF;">{escape(intel.notice_category)}</span>
      <span style="font-size:1.25rem;font-weight:800;color:#0F2942;">{escape(title_val)}</span>
    </div>
    <span class="niq-badge" style="background:#F1F5F9;color:#334155;">Model: {escape(bundle.model_used)} · {cache_note}</span>
  </div>
  <p style="margin:0;color:#334155;font-size:0.95rem;line-height:1.6;">{escape(intel.summary)}</p>
</div>
""",
        unsafe_allow_html=True,
    )

    # Core Extracted KPI Grid
    st.markdown(
        f"""
<div class="niq-kpi-grid">
  <div class="niq-kpi-card">
    <div class="niq-kpi-label">Event Date</div>
    <div class="niq-kpi-value">{escape(intel.event_date.value or "Not specified")}</div>
    <div class="niq-kpi-sub">{_status_badge_html(intel.event_date.status)}</div>
  </div>
  <div class="niq-kpi-card">
    <div class="niq-kpi-label">Registration Deadline</div>
    <div class="niq-kpi-value">{escape(intel.registration_deadline.value or "Not specified")}</div>
    <div class="niq-kpi-sub">{_status_badge_html(intel.registration_deadline.status)}</div>
  </div>
  <div class="niq-kpi-card">
    <div class="niq-kpi-label">Venue</div>
    <div class="niq-kpi-value">{escape(intel.venue.value or "Not specified")}</div>
    <div class="niq-kpi-sub">{_status_badge_html(intel.venue.status)}</div>
  </div>
  <div class="niq-kpi-card">
    <div class="niq-kpi-label">Information Completeness</div>
    <div class="niq-kpi-value">{comp.extracted_count} / {comp.total_required_fields} ({comp.completeness_pct:.0f}%)</div>
    <div class="niq-kpi-sub">Required fields supported by source</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    # Charts Row: Evidence Status Breakdown + Timeline (when multiple dates present)
    timeline_fig = build_timeline_chart(intel)
    if timeline_fig is not None:
        ch_c1, ch_c2 = st.columns(2, gap="medium")
        with ch_c1:
            with st.container(border=True):
                st.plotly_chart(build_evidence_status_chart(intel), use_container_width=True)
        with ch_c2:
            with st.container(border=True):
                st.plotly_chart(timeline_fig, use_container_width=True)
    else:
        with st.container(border=True):
            st.plotly_chart(build_evidence_status_chart(intel), use_container_width=True)

    # -----------------------------------------------------------------
    # 4. EVIDENCE-BASED EXTRACTION PANEL
    # -----------------------------------------------------------------
    st.markdown(
        '<div id="evidence" class="niq-section-head">'
        '<h2 class="niq-section-title">3. Evidence-Based Extraction</h2>'
        '<p class="niq-section-sub">Every extracted detail is paired with its supporting sentence and page number (for PDFs) or marked Unavailable/Ambiguous.</p>'
        "</div>",
        unsafe_allow_html=True,
    )

    evidence_fields = [
        ("Notice Title", intel.notice_title),
        ("Organizing Body", intel.organizing_body),
        ("Event Date", intel.event_date),
        ("Registration Deadline", intel.registration_deadline),
        ("Event Duration", intel.event_duration),
        ("Venue", intel.venue),
        ("Eligibility Criteria", intel.eligibility),
        ("Registration Procedure", intel.registration_procedure),
        ("Registration Fee", intel.registration_fee),
        ("Required Materials", intel.required_materials),
        ("Contact Information", intel.contact_information),
    ]

    ev_rows = []
    for label, fobj in evidence_fields:
        ev_rows.append(
            {
                "Field": label,
                "Extracted Value": fobj.value or "Unavailable",
                "Evidence Excerpt": fobj.supporting_excerpt or "—",
                "PDF Page": fobj.page_number if fobj.page_number is not None else "N/A (Text)",
                "Evidence Status": fobj.status,
                "Notes": fobj.notes or "",
            }
        )
    st.dataframe(pd.DataFrame(ev_rows), use_container_width=True, hide_index=True)

    # -----------------------------------------------------------------
    # 5. NOTICE INTEGRITY CHECKER & STUDENT RELEVANCE INTELLIGENCE
    # -----------------------------------------------------------------
    col_int, col_rel = st.columns(2, gap="large")

    with col_int:
        st.markdown(
            '<div id="integrity" class="niq-section-head">'
            '<h2 class="niq-section-title">4. Notice Integrity Checker</h2>'
            '<p class="niq-section-sub">Flags incomplete, ambiguous, or conflicting details (checks content consistency, not official authenticity).</p>'
            "</div>",
            unsafe_allow_html=True,
        )
        if not bundle.integrity_issues:
            st.success("No content contradictions or missing operational details detected.")
        else:
            for issue in bundle.integrity_issues:
                excerpts_html = ""
                if issue.relevant_excerpts:
                    excerpts_str = " | ".join(f'"{escape(ex)}"' for ex in issue.relevant_excerpts)
                    excerpts_html = f'<div style="font-size:0.82rem;color:#475569;margin-top:6px;"><b>Evidence:</b> {excerpts_str}</div>'
                st.markdown(
                    f"""
<div class="niq-card">
  <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;">
    <span style="font-weight:700;color:#0F2942;">{escape(issue.issue_title)}</span>
    {_status_badge_html(issue.severity)}
  </div>
  <div style="font-size:0.78rem;color:#2563EB;font-weight:600;margin-bottom:4px;">{escape(issue.issue_category)}</div>
  <div style="font-size:0.88rem;color:#334155;">{escape(issue.explanation)}</div>
  {excerpts_html}
  <div style="font-size:0.82rem;color:#0F2942;margin-top:8px;background:#F8FAFC;padding:8px 10px;border-radius:8px;">
    <b>Suggested verification:</b> {escape(issue.suggested_verification_action)}
  </div>
</div>
""",
                    unsafe_allow_html=True,
                )

    with col_rel:
        st.markdown(
            '<div class="niq-section-head">'
            '<h2 class="niq-section-title">5. Student Relevance Intelligence</h2>'
            '<p class="niq-section-sub">Separates topical relevance from explicit eligibility confirmation.</p>'
            "</div>",
            unsafe_allow_html=True,
        )
        rel = bundle.relevance
        matching_li = "".join(f"<li>{escape(r)}</li>" for r in rel.matching_reasons)
        unmet_li = "".join(f"<li>{escape(u)}</li>" for u in rel.unmet_eligibility_conditions)
        needed_li = "".join(f"<li>{escape(n)}</li>" for n in rel.information_needed_for_confirmation)

        st.markdown(
            f"""
<div class="niq-card">
  <div style="margin-bottom:10px;">{_status_badge_html(rel.classification)}</div>
  <div style="font-size:0.9rem;color:#0F2942;margin-bottom:8px;"><b>Relevance Summary:</b> {escape(rel.relevance_summary)}</div>
  <div style="font-size:0.9rem;color:#334155;margin-bottom:8px;"><b>Eligibility Assessment:</b> {escape(rel.eligibility_assessment)}</div>
  {"<div style='font-size:0.86rem;color:#166534;'><b>Matching Reasons:</b><ul style='margin:4px 0 8px 0;'>" + matching_li + "</ul></div>" if matching_li else ""}
  {"<div style='font-size:0.86rem;color:#991B1B;'><b>Unmet Conditions:</b><ul style='margin:4px 0 8px 0;'>" + unmet_li + "</ul></div>" if unmet_li else ""}
  {"<div style='font-size:0.86rem;color:#92400E;'><b>Needed to Confirm:</b><ul style='margin:4px 0 0 0;'>" + needed_li + "</ul></div>" if needed_li else ""}
</div>
""",
            unsafe_allow_html=True,
        )

    # -----------------------------------------------------------------
    # 6. SMART ACTION PLANNER
    # -----------------------------------------------------------------
    st.markdown(
        '<div id="actions" class="niq-section-head">'
        '<h2 class="niq-section-title">6. Smart Action Planner</h2>'
        '<p class="niq-section-sub">Actionable tasks ranked by urgency with deadline statuses calculated against today\'s date ('
        f"{date.today().isoformat()}"
        ").</p></div>",
        unsafe_allow_html=True,
    )

    if not bundle.action_plan:
        st.info("No explicit student action items were extracted from this notice.")
    else:
        for idx, task in enumerate(bundle.action_plan):
            with st.container(border=True):
                t_c1, t_c2 = st.columns([0.06, 0.94])
                with t_c1:
                    checked = st.checkbox(
                        "Done",
                        value=st.session_state["completed_tasks"].get(str(idx), False),
                        key=f"task_done_{idx}",
                        label_visibility="collapsed",
                    )
                    st.session_state["completed_tasks"][str(idx)] = checked
                with t_c2:
                    st.markdown(
                        f"**{escape(task.task_title)}** &nbsp; {_status_badge_html(task.priority)} &nbsp; {_status_badge_html(task.deadline_status)}",
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        f"Deadline: **{task.deadline_text or 'Not specified'}**"
                        + (f" · Page {task.page_number}" if task.page_number else "")
                    )
                    st.write(task.task_description)
                    if task.required_materials:
                        st.markdown(f"- **Required Materials:** {', '.join(task.required_materials)}")
                    if task.prerequisites:
                        st.markdown(f"- **Prerequisites:** {', '.join(task.prerequisites)}")
                    if task.supporting_evidence:
                        st.caption(f'Supporting Evidence: "{task.supporting_evidence}"')

    # Export JSON Report
    with st.expander("Export Verified Analysis (JSON)", expanded=False):
        st.download_button(
            "Download NoticeIQ JSON Report",
            data=json.dumps(bundle.model_dump(), indent=2),
            file_name="noticeiq_analysis.json",
            mime="application/json",
        )


# ---------------------------------------------------------------------------
# 4. ASK YOUR NOTICE (CONTEXTUAL Q&A)
# ---------------------------------------------------------------------------

st.markdown(
    '<div id="qa" class="niq-section-head">'
    '<h2 class="niq-section-title">7. Ask Your Notice (Evidence-Grounded Q&amp;A)</h2>'
    '<p class="niq-section-sub">Ask specific questions answered strictly from the uploaded notice—never invented.</p>'
    "</div>",
    unsafe_allow_html=True,
)

quick_questions = [
    "What is the registration deadline?",
    "Who is eligible?",
    "Is there a registration fee?",
    "What documents should I bring?",
    "Where is the event?",
    "What should I do first?",
    "Am I eligible based on my profile?",
]

q_cols = st.columns(4)
chosen_quick_q = None
for idx, qq in enumerate(quick_questions):
    with q_cols[idx % 4]:
        if st.button(qq, key=f"quick_q_{idx}", use_container_width=True):
            chosen_quick_q = qq

user_question = st.text_input(
    "Ask a question about the notice",
    value=chosen_quick_q or "",
    placeholder="e.g., What is the registration deadline or required material?",
    key="qa_text_input",
)

if st.button("Ask NoticeIQ", use_container_width=False) or chosen_quick_q:
    q_to_run = (chosen_quick_q or user_question).strip()
    if active_notice is None:
        st.warning("Please upload a PDF or prepare/load notice text first before asking questions.")
    elif not q_to_run:
        st.warning("Please type a question.")
    else:
        interests_list = [i.strip() for i in st.session_state.get("student_interests", "").split(",") if i.strip()]
        qa_profile = StudentProfile(
            department=st.session_state.get("student_dept", "").strip(),
            academic_year=st.session_state.get("student_year", "").strip(),
            interests=interests_list,
            preferred_categories=list(st.session_state.get("student_categories", [])),
        )
        with st.spinner("Searching notice evidence with Gemini AI..."):
            qa_resp = ask_notice_with_gemini(
                processed=active_notice,
                question=q_to_run,
                student_profile=qa_profile,
                api_key=st.session_state.get("session_api_key", ""),
                model_name=selected_model,
            )
        if not qa_resp.success or qa_resp.data is None:
            st.error(qa_resp.error_message or "Failed to answer question.")
        else:
            st.session_state["qa_history"].insert(0, qa_resp.data)

for item in st.session_state.get("qa_history", []):
    with st.container(border=True):
        st.markdown(f"**Q:** {escape(item.question)}")
        st.write(item.answer)
        if item.supported_by_notice:
            pages_note = f" (PDF Page(s): {', '.join(map(str, item.page_numbers))})" if item.page_numbers else ""
            if item.evidence_excerpts:
                st.caption(f'Supported by notice{pages_note}: "' + '" | "'.join(item.evidence_excerpts) + '"')
        else:
            st.caption("Not explicitly stated in the notice." + (f" {item.missing_info_note}" if item.missing_info_note else ""))


# ---------------------------------------------------------------------------
# 5. SAMPLE DEMONSTRATION SECTION (Clearly Labeled Static Illustrative Example)
# ---------------------------------------------------------------------------

st.markdown(
    '<div id="demo" class="niq-section-head">'
    '<h2 class="niq-section-title">8. Sample Academic Notice Demonstration</h2>'
    '<p class="niq-section-sub">Illustrative example walkthrough (static demonstration only—live outputs come solely from your Gemini API key above).</p>'
    "</div>",
    unsafe_allow_html=True,
)

with st.expander("View Illustrative Demonstration Output for Sample AI & ML Workshop Notice", expanded=False):
    st.caption("STATIC DEMONSTRATION DATA — Use 'Load Sample Academic Notice' + 'Analyze Notice with Gemini AI' above to run the real Gemini API.")
    st.markdown(f'> **Sample Notice Text:** "{SAMPLE_ACADEMIC_NOTICE}"')
    d1, d2 = st.columns(2)
    with d1:
        st.markdown("**Extracted Facts & Evidence**")
        st.markdown("- **Event Date:** December 15 and 16, 2026 *(Supported)*")
        st.markdown("- **Registration Deadline:** December 10, 2026 *(Supported)*")
        st.markdown("- **Eligibility:** Second-year and third-year students *(Supported)*")
        st.markdown("- **Required Materials:** Laptops *(Supported)*")
        st.markdown("- **Venue:** Unavailable / TBA *(Ambiguous: 'The venue will be announced later.')*")
    with d2:
        st.markdown("**Integrity, Relevance & Sample Actions**")
        st.markdown("- **Warning [MEDIUM]:** Missing Event Venue — follow up with IT Department.")
        st.markdown("- **Student Relevance (2nd Yr IT, AI interest):** `HIGHLY RELEVANT`")
        st.markdown("- **Task 1 [High]:** Complete workshop registration (Deadline: December 10, 2026)")
        st.markdown("- **Task 2 [Medium]:** Prepare laptop (Deadline: Before the workshop)")
        st.markdown("- **Sample Q&A ('Is there a fee?'):** Not mentioned in the notice.")


# ---------------------------------------------------------------------------
# 6. FOOTER
# ---------------------------------------------------------------------------

st.markdown(
    """
<div class="niq-footer">
  <div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:12px;">
    <div>
      <strong style="color:#0F2942;">NoticeIQ — AI-Powered Academic Notice Intelligence &amp; Action Assistant</strong><br/>
      Understand. Verify. Prioritize. Act.
    </div>
    <div>
      <strong>Tech Stack:</strong> Python · Streamlit · Google Gemini API (<code>google-genai</code>) · PyMuPDF · Pydantic · Plotly · Pandas
    </div>
    <div>
      <strong>Academic Project:</strong> Model or API Integration Assignment
    </div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

