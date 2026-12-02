"""
Pydantic data models and validation schemas for NoticeIQ.

Defines strict contracts for:
- Document ingestion (`ProcessedNotice`, `PageContent`)
- Evidence-based extraction (`EvidenceField`, `ExtractedNoticeIntelligence`, `TimelineEvent`)
- Notice Integrity Checker (`IntegrityIssue`)
- Student Relevance Intelligence (`StudentProfile`, `RelevanceAssessment`)
- Smart Action Planner (`ActionTask`)
- Ask Your Notice Q&A (`NoticeQAResponse`)
- Completeness & composite analysis outputs (`NoticeCompletenessReport`, `NoticeAnalysisResult`)
"""

from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Document Processing Schemas
# ---------------------------------------------------------------------------


class PageContent(BaseModel):
    """Extracted text content for a single PDF page (or pasted text block)."""

    page_number: int = Field(ge=1, description="1-based page number.")
    text: str = Field(default="", description="Cleaned page text.")
    char_count: int = Field(default=0, ge=0, description="Character count of cleaned text.")


class ProcessedNotice(BaseModel):
    """Result of validating and extracting text from an uploaded PDF or pasted notice."""

    source_type: Literal["pdf", "text"]
    filename: Optional[str] = None
    file_size_bytes: int = Field(default=0, ge=0)
    total_pages: int = Field(default=1, ge=0)
    pages: List[PageContent] = Field(default_factory=list)
    cleaned_text: str = Field(default="")
    char_count: int = Field(default=0, ge=0)
    is_empty: bool = Field(default=False)
    is_scanned: bool = Field(default=False)
    warnings: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Evidence-Based Extraction Schemas (Feature 3)
# ---------------------------------------------------------------------------

EvidenceStatus = Literal["Supported by source", "Ambiguous in source", "Unavailable"]

NoticeCategory = Literal[
    "Examination",
    "Workshop",
    "Internship",
    "Hackathon",
    "Certification",
    "Placement Drive",
    "Seminar",
    "Assignment",
    "Scholarship",
    "College Event",
    "Other",
]


class EvidenceField(BaseModel):
    """Single extracted fact grounded with exact source excerpt, page number, and status."""

    field_name: str = Field(description="Name of the extracted notice attribute.")
    value: Optional[str] = Field(
        default=None,
        description="Extracted value, or None if unavailable in the source notice.",
    )
    supporting_excerpt: Optional[str] = Field(
        default=None,
        description="Verbatim sentence or short text excerpt supporting the extracted value.",
    )
    page_number: Optional[int] = Field(
        default=None,
        description="1-based PDF page number if source is a PDF; None for direct pasted text.",
    )
    status: EvidenceStatus = Field(
        default="Unavailable",
        description="Whether the value is supported by source, ambiguous, or unavailable.",
    )
    notes: Optional[str] = Field(
        default=None,
        description="Optional clarification if the field is ambiguous or partially stated.",
    )

    @field_validator("value", "supporting_excerpt", "notes", mode="before")
    @classmethod
    def _normalize_blank_strings(cls, val):
        if isinstance(val, str) and not val.strip():
            return None
        return val

    @field_validator("page_number", mode="before")
    @classmethod
    def _normalize_page(cls, val):
        if val is None or val == "":
            return None
        try:
            num = int(val)
            return num if num >= 1 else None
        except (TypeError, ValueError):
            return None


class TimelineEvent(BaseModel):
    """Normalized chronological event or deadline extracted from the notice."""

    label: str = Field(description="Short event milestone label (e.g., 'Registration Deadline', 'Workshop Day 1').")
    date_display: str = Field(description="Human-readable date string as stated or formatted.")
    date_iso: Optional[str] = Field(
        default=None,
        description="ISO date YYYY-MM-DD when unambiguously stated in the notice; otherwise None.",
    )
    event_type: Literal["Deadline", "Event", "Submission", "Other"] = "Event"
    page_number: Optional[int] = None
    supporting_excerpt: Optional[str] = None


# ---------------------------------------------------------------------------
# Integrity Checker Schemas (Feature 4)
# ---------------------------------------------------------------------------

IntegritySeverity = Literal["HIGH", "MEDIUM", "LOW"]

IntegrityCategory = Literal[
    "Conflicting Event Dates",
    "Conflicting Registration Deadlines",
    "Missing Event Venue",
    "Unclear Eligibility",
    "Missing Registration Procedure",
    "Incomplete Contact Information",
    "Ambiguous Event Duration",
    "Missing Required Materials",
    "Unclear Instructions",
]


class IntegrityIssue(BaseModel):
    """Detected inconsistency, ambiguity, or missing operational detail in a notice."""

    issue_title: str = Field(description="Concise title describing the detected notice issue.")
    issue_category: str = Field(description="Category such as 'Missing Event Venue' or 'Conflicting Event Dates'.")
    relevant_excerpts: List[str] = Field(
        default_factory=list,
        description="Verbatim excerpts from the notice illustrating the conflict or omission.",
    )
    explanation: str = Field(description="Clear explanation of why this issue matters for students.")
    severity: IntegritySeverity = Field(description="HIGH, MEDIUM, or LOW severity.")
    suggested_verification_action: str = Field(
        description="Practical verification step for the student (e.g., contact coordinator)."
    )


# ---------------------------------------------------------------------------
# Student Profile & Relevance Schemas (Feature 5)
# ---------------------------------------------------------------------------


class StudentProfile(BaseModel):
    """Optional student context used to evaluate opportunity relevance and eligibility."""

    department: str = Field(default="", description="Student's academic department or branch.")
    academic_year: str = Field(default="", description="Student's current year (e.g., '2nd Year', '3rd Year').")
    interests: List[str] = Field(default_factory=list, description="Technical or academic interests.")
    preferred_categories: List[str] = Field(
        default_factory=list,
        description="Preferred opportunity categories (e.g., Workshop, Internship).",
    )


RelevanceClassification = Literal[
    "HIGHLY RELEVANT",
    "PARTIALLY RELEVANT",
    "NOT CURRENTLY ELIGIBLE",
    "NEEDS VERIFICATION",
]


class RelevanceAssessment(BaseModel):
    """Distinguishes topical relevance from explicit eligibility verification."""

    classification: RelevanceClassification = Field(
        description="Overall relevance/eligibility status for the student profile."
    )
    relevance_summary: str = Field(
        description="Concise summary explaining how well the notice aligns with the student's interests and goals."
    )
    eligibility_assessment: str = Field(
        description="Objective assessment of stated eligibility conditions against the student's profile."
    )
    matching_reasons: List[str] = Field(default_factory=list)
    unmet_eligibility_conditions: List[str] = Field(default_factory=list)
    information_needed_for_confirmation: List[str] = Field(default_factory=list)
    evidence_excerpts: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Smart Action Planner Schemas (Feature 6)
# ---------------------------------------------------------------------------

ActionPriority = Literal["High", "Medium", "Low"]
DeadlineStatus = Literal["Upcoming", "Due soon", "Past deadline", "Date unavailable"]


class ActionTask(BaseModel):
    """Actionable student task derived strictly from notice content."""

    task_title: str = Field(description="Clear imperative action item.")
    task_description: str = Field(description="Detailed guidance grounded in the notice.")
    priority: ActionPriority = Field(description="High, Medium, or Low urgency/importance.")
    deadline_text: Optional[str] = Field(
        default=None,
        description="Deadline string stated in notice (e.g., '10 December 2026' or 'Before the workshop').",
    )
    deadline_iso: Optional[str] = Field(
        default=None,
        description="Exact ISO date YYYY-MM-DD if stated in the notice; otherwise None.",
    )
    deadline_status: DeadlineStatus = Field(
        default="Date unavailable",
        description="Computed locally against the actual current date.",
    )
    required_materials: List[str] = Field(default_factory=list)
    prerequisites: List[str] = Field(default_factory=list)
    supporting_evidence: Optional[str] = Field(
        default=None,
        description="Short verbatim sentence from the notice supporting this action.",
    )
    page_number: Optional[int] = None


# ---------------------------------------------------------------------------
# Gemini Unified Structured Output & Composite Result Schemas
# ---------------------------------------------------------------------------


class ExtractedNoticeIntelligence(BaseModel):
    """
    Structured JSON contract requested directly from the Gemini API.
    Covers evidence-based extraction, integrity issues, optional relevance, and actions.
    """

    notice_title: EvidenceField
    notice_category: NoticeCategory
    summary: str = Field(description="Concise 2-4 sentence student-friendly summary grounded in the notice.")
    organizing_body: EvidenceField
    event_date: EvidenceField
    registration_deadline: EvidenceField
    venue: EvidenceField
    eligibility: EvidenceField
    registration_procedure: EvidenceField
    registration_fee: EvidenceField
    required_materials: EvidenceField
    contact_information: EvidenceField
    event_duration: EvidenceField
    timeline_dates: List[TimelineEvent] = Field(default_factory=list)
    integrity_issues: List[IntegrityIssue] = Field(default_factory=list)
    relevance_assessment: Optional[RelevanceAssessment] = None
    action_tasks: List[ActionTask] = Field(default_factory=list)


class NoticeCompletenessReport(BaseModel):
    """Deterministic completeness calculation over core required notice fields."""

    extracted_count: int = Field(ge=0)
    total_required_fields: int = Field(ge=1)
    completeness_pct: float = Field(ge=0.0, le=100.0)
    supported_fields: List[str] = Field(default_factory=list)
    ambiguous_fields: List[str] = Field(default_factory=list)
    unavailable_fields: List[str] = Field(default_factory=list)


class NoticeQAResponse(BaseModel):
    """Evidence-grounded response for 'Ask Your Notice' Q&A."""

    question: str
    answer: str
    supported_by_notice: bool = Field(
        description="True if the notice explicitly supports the answer; False if missing."
    )
    evidence_excerpts: List[str] = Field(default_factory=list)
    page_numbers: List[int] = Field(default_factory=list)
    missing_info_note: Optional[str] = None


class NoticeAnalysisResult(BaseModel):
    """Full end-to-end NoticeIQ analysis bundle consumed by the Streamlit dashboard."""

    intelligence: ExtractedNoticeIntelligence
    completeness: NoticeCompletenessReport
    integrity_issues: List[IntegrityIssue] = Field(default_factory=list)
    relevance: RelevanceAssessment
    action_plan: List[ActionTask] = Field(default_factory=list)
    model_used: str
    cached: bool = False
    analyzed_at_iso: str

