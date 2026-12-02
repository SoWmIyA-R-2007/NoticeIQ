"""
Notice Completeness, Integrity Augmentation, and Student Relevance Engine for NoticeIQ.

Enforces clear separation between:
- Document completeness (which required attributes were supported by evidence)
- Content integrity warnings (contradictions, ambiguities, missing operational details)
- Student relevance vs. explicit eligibility verification
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from schemas import (
    EvidenceField,
    ExtractedNoticeIntelligence,
    IntegrityIssue,
    NoticeCompletenessReport,
    RelevanceAssessment,
    StudentProfile,
)

CORE_REQUIRED_FIELDS: List[Tuple[str, str]] = [
    ("notice_title", "Notice Title"),
    ("event_date", "Event Date"),
    ("registration_deadline", "Registration Deadline"),
    ("venue", "Venue"),
    ("eligibility", "Eligibility Criteria"),
    ("registration_procedure", "Registration Procedure"),
    ("required_materials", "Required Materials"),
    ("contact_information", "Contact Information"),
]


def compute_completeness_report(
    intelligence: ExtractedNoticeIntelligence,
) -> NoticeCompletenessReport:
    """
    Calculate deterministic completeness based strictly on core required fields
    that are explicitly 'Supported by source'. Ambiguous and Unavailable fields
    are tracked separately so evidence status is never conflated with certainty.
    """
    supported: List[str] = []
    ambiguous: List[str] = []
    unavailable: List[str] = []

    for attr_name, display_label in CORE_REQUIRED_FIELDS:
        field_obj: EvidenceField = getattr(intelligence, attr_name)
        if field_obj.status == "Supported by source" and field_obj.value:
            supported.append(display_label)
        elif field_obj.status == "Ambiguous in source":
            ambiguous.append(display_label)
        else:
            unavailable.append(display_label)

    total = len(CORE_REQUIRED_FIELDS)
    pct = round((len(supported) / total) * 100.0, 1) if total > 0 else 0.0
    return NoticeCompletenessReport(
        extracted_count=len(supported),
        total_required_fields=total,
        completeness_pct=pct,
        supported_fields=supported,
        ambiguous_fields=ambiguous,
        unavailable_fields=unavailable,
    )


def validate_and_augment_integrity_issues(
    intelligence: ExtractedNoticeIntelligence,
) -> List[IntegrityIssue]:
    """
    Preserve Gemini's semantic integrity checks (including conflicting dates/deadlines)
    and ensure critical missing or ambiguous operational fields are consistently surfaced
    without inflating optional details to HIGH severity.
    """
    issues = list(intelligence.integrity_issues)
    existing_categories = {iss.issue_category.strip().lower() for iss in issues}

    # Check missing/ambiguous venue
    venue_field = intelligence.venue
    if (
        venue_field.status != "Supported by source"
        and "missing event venue" not in existing_categories
    ):
        excerpt = [venue_field.supporting_excerpt] if venue_field.supporting_excerpt else []
        issues.append(
            IntegrityIssue(
                issue_title="Event Venue Not Confirmed",
                issue_category="Missing Event Venue",
                relevant_excerpts=excerpt,
                explanation=(
                    "The notice does not confirm a physical room, campus hall, or online link for the event."
                ),
                severity="MEDIUM",
                suggested_verification_action="Watch for a follow-up announcement or check with the organizing department before attending.",
            )
        )

    # Check unclear or missing eligibility
    elig_field = intelligence.eligibility
    if (
        elig_field.status != "Supported by source"
        and "unclear eligibility" not in existing_categories
    ):
        excerpt = [elig_field.supporting_excerpt] if elig_field.supporting_excerpt else []
        issues.append(
            IntegrityIssue(
                issue_title="Eligibility Criteria Unclear or Missing",
                issue_category="Unclear Eligibility",
                relevant_excerpts=excerpt,
                explanation="The announcement does not clearly define eligible departments, academic years, or prerequisites.",
                severity="MEDIUM",
                suggested_verification_action="Confirm with the organizer whether your department and year qualify before registering.",
            )
        )

    # Check missing registration procedure when a registration deadline exists
    reg_proc = intelligence.registration_procedure
    reg_dl = intelligence.registration_deadline
    if (
        reg_dl.status == "Supported by source"
        and reg_proc.status != "Supported by source"
        and "missing registration procedure" not in existing_categories
    ):
        excerpt = [reg_dl.supporting_excerpt] if reg_dl.supporting_excerpt else []
        issues.append(
            IntegrityIssue(
                issue_title="Registration Method / Link Not Specified",
                issue_category="Missing Registration Procedure",
                relevant_excerpts=excerpt,
                explanation="A registration deadline is mentioned, but the notice omits how or where students should submit their registration.",
                severity="HIGH",
                suggested_verification_action="Request the official registration link, Google Form, or office submission desk from the coordinator.",
            )
        )

    # Check incomplete contact information (LOW severity so optional details aren't inflated)
    contact_field = intelligence.contact_information
    if (
        contact_field.status != "Supported by source"
        and "incomplete contact information" not in existing_categories
    ):
        issues.append(
            IntegrityIssue(
                issue_title="Organizer Contact Details Not Listed",
                issue_category="Incomplete Contact Information",
                relevant_excerpts=[],
                explanation="No email, phone number, or coordinator office was provided for student queries.",
                severity="LOW",
                suggested_verification_action="Check the department noticeboard or student portal for coordinator contact information.",
            )
        )

    severity_rank = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    issues.sort(key=lambda i: severity_rank.get(i.severity, 3))
    return issues


def _has_profile_data(profile: Optional[StudentProfile]) -> bool:
    if profile is None:
        return False
    return bool(
        profile.department.strip()
        or profile.academic_year.strip()
        or profile.interests
        or profile.preferred_categories
    )


def _deterministic_year_mismatch(elig_text: str, student_year: str) -> Optional[str]:
    """Detect obvious explicit academic-year exclusions conservatively."""
    if not elig_text or not student_year:
        return None
    low_elig = elig_text.lower()
    low_year = student_year.lower()

    year_tokens = {
        "1st": ["1st year", "first year", "first-year", "1st-year"],
        "2nd": ["2nd year", "second year", "second-year", "2nd-year"],
        "3rd": ["3rd year", "third year", "third-year", "3rd-year"],
        "4th": ["4th year", "fourth year", "fourth-year", "final year", "final-year", "4th-year"],
    }

    student_bucket = None
    for key, forms in year_tokens.items():
        if any(f in low_year or key in low_year for f in forms):
            student_bucket = key
            break
    if not student_bucket:
        return None

    mentioned_buckets = [
        key for key, forms in year_tokens.items() if any(f in low_elig for f in forms)
    ]
    if mentioned_buckets and student_bucket not in mentioned_buckets:
        if not any(w in low_elig for w in ("all students", "all years", "everyone", "open to all")):
            return (
                f"Notice explicitly mentions {', '.join(mentioned_buckets)}-year students, "
                f"which appears to exclude {student_year}."
            )
    return None


def evaluate_student_relevance(
    intelligence: ExtractedNoticeIntelligence,
    student_profile: Optional[StudentProfile] = None,
) -> RelevanceAssessment:
    """
    Combine Gemini's semantic relevance evaluation with conservative safety checks
    so relevance is never conflated with guaranteed eligibility.
    """
    if not _has_profile_data(student_profile):
        return RelevanceAssessment(
            classification="NEEDS VERIFICATION",
            relevance_summary=(
                "No student profile was provided, so personalized topic relevance cannot be determined."
            ),
            eligibility_assessment=(
                f"Stated notice eligibility: {intelligence.eligibility.value or 'Not specified in notice'}."
            ),
            matching_reasons=[],
            unmet_eligibility_conditions=[],
            information_needed_for_confirmation=[
                "Your academic department and current year of study",
                "Your topic interests or preferred opportunity categories",
            ],
            evidence_excerpts=(
                [intelligence.eligibility.supporting_excerpt]
                if intelligence.eligibility.supporting_excerpt
                else []
            ),
        )

    assert student_profile is not None
    ai_rel = intelligence.relevance_assessment
    elig_text = intelligence.eligibility.value or ""
    year_mismatch = _deterministic_year_mismatch(elig_text, student_profile.academic_year)

    if ai_rel is not None:
        # Guardrail: never allow HIGHLY RELEVANT if an explicit year mismatch is detected
        if year_mismatch and ai_rel.classification == "HIGHLY RELEVANT":
            unmet = list(ai_rel.unmet_eligibility_conditions)
            if year_mismatch not in unmet:
                unmet.append(year_mismatch)
            return RelevanceAssessment(
                classification="NOT CURRENTLY ELIGIBLE",
                relevance_summary=ai_rel.relevance_summary,
                eligibility_assessment=f"{ai_rel.eligibility_assessment} ({year_mismatch})",
                matching_reasons=ai_rel.matching_reasons,
                unmet_eligibility_conditions=unmet,
                information_needed_for_confirmation=ai_rel.information_needed_for_confirmation,
                evidence_excerpts=ai_rel.evidence_excerpts,
            )

        # Guardrail: never claim HIGHLY RELEVANT when eligibility itself is Unavailable
        if (
            intelligence.eligibility.status == "Unavailable"
            and ai_rel.classification == "HIGHLY RELEVANT"
        ):
            needed = list(ai_rel.information_needed_for_confirmation)
            msg = "Explicit eligibility criteria were not stated in the notice."
            if msg not in needed:
                needed.append(msg)
            return RelevanceAssessment(
                classification="PARTIALLY RELEVANT",
                relevance_summary=ai_rel.relevance_summary,
                eligibility_assessment=(
                    "Topic aligns with your profile, but the notice does not explicitly state eligibility conditions."
                ),
                matching_reasons=ai_rel.matching_reasons,
                unmet_eligibility_conditions=ai_rel.unmet_eligibility_conditions,
                information_needed_for_confirmation=needed,
                evidence_excerpts=ai_rel.evidence_excerpts,
            )

        return ai_rel

    # Conservative deterministic fallback if AI omitted relevance_assessment
    matching: List[str] = []
    unmet: List[str] = []
    needed: List[str] = []

    if student_profile.preferred_categories and intelligence.notice_category in student_profile.preferred_categories:
        matching.append(f"Matches preferred category: {intelligence.notice_category}.")

    notice_blob = f"{intelligence.notice_title.value or ''} {intelligence.summary}".lower()
    matched_interests = [
        intr for intr in student_profile.interests if intr.strip() and intr.strip().lower() in notice_blob
    ]
    if matched_interests:
        matching.append(f"Matches interests: {', '.join(matched_interests)}.")

    if year_mismatch:
        unmet.append(year_mismatch)
        classification = "NOT CURRENTLY ELIGIBLE"
    elif intelligence.eligibility.status == "Unavailable":
        needed.append("Notice does not state explicit eligibility criteria.")
        classification = "NEEDS VERIFICATION" if not matching else "PARTIALLY RELEVANT"
    elif matching:
        needed.append("Verify department-level seat limits or prerequisites with the organizer.")
        classification = "PARTIALLY RELEVANT"
    else:
        classification = "NEEDS VERIFICATION"

    return RelevanceAssessment(
        classification=classification,
        relevance_summary=(
            " ".join(matching) if matching else "Limited profile overlap detected with the notice topic."
        ),
        eligibility_assessment=elig_text or "Eligibility not stated in the notice.",
        matching_reasons=matching,
        unmet_eligibility_conditions=unmet,
        information_needed_for_confirmation=needed,
        evidence_excerpts=(
            [intelligence.eligibility.supporting_excerpt]
            if intelligence.eligibility.supporting_excerpt
            else []
        ),
    )

