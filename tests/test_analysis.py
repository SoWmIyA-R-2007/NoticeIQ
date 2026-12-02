"""
Unit tests for Gemini error handling, evidence traceability, integrity checker,
student relevance intelligence, action planner, and contextual Q&A.
"""

import json
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from google.genai import errors as genai_errors

import gemini_service
from action_planner import build_action_plan, compute_deadline_status
from notice_processor import SAMPLE_ACADEMIC_NOTICE, process_direct_text
from relevance_engine import (
    compute_completeness_report,
    evaluate_student_relevance,
    validate_and_augment_integrity_issues,
)
from schemas import ExtractedNoticeIntelligence, NoticeQAResponse, StudentProfile
from tests.test_schemas import build_sample_intelligence_dict


def test_missing_api_key_handled_safely(monkeypatch):
    gemini_service.clear_caches()
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    processed = process_direct_text(SAMPLE_ACADEMIC_NOTICE)
    with patch("gemini_service.resolve_gemini_api_key", return_value=("", "none")):
        res = gemini_service.analyze_notice_with_gemini(processed, use_cache=False)
    assert res.success is False
    assert res.error_type == "missing_api_key"


def test_invalid_api_key_and_quota_error_classified_without_leak():
    gemini_service.clear_caches()
    processed = process_direct_text(SAMPLE_ACADEMIC_NOTICE)
    fake_secret = "AIzaSySecretKeyShouldNeverLeak12345"

    err_invalid = genai_errors.APIError(401, {"error": {"message": f"API_KEY_INVALID for {fake_secret}"}})
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = err_invalid

    with patch("gemini_service.resolve_gemini_api_key", return_value=(fake_secret, "env")), \
         patch("gemini_service._create_client", return_value=mock_client):
        res_bad_key = gemini_service.analyze_notice_with_gemini(processed, use_cache=False)

    assert res_bad_key.success is False
    assert res_bad_key.error_type == "invalid_api_key"
    assert fake_secret not in (res_bad_key.error_message or "")

    err_quota = genai_errors.APIError(429, {"error": {"message": "RESOURCE_EXHAUSTED quota exceeded"}})
    mock_client.models.generate_content.side_effect = err_quota
    with patch("gemini_service.resolve_gemini_api_key", return_value=(fake_secret, "env")), \
         patch("gemini_service._create_client", return_value=mock_client):
        res_quota = gemini_service.analyze_notice_with_gemini(processed, use_cache=False)

    assert res_quota.success is False
    assert res_quota.error_type == "quota_exceeded"


def test_malformed_ai_response_handled():
    gemini_service.clear_caches()
    processed = process_direct_text(SAMPLE_ACADEMIC_NOTICE)
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(parsed=None, text="{invalid")

    with patch("gemini_service.resolve_gemini_api_key", return_value=("AIzaValidFormat123456", "env")), \
         patch("gemini_service._create_client", return_value=mock_client):
        res = gemini_service.analyze_notice_with_gemini(processed, use_cache=False)

    assert res.success is False
    assert res.error_type == "invalid_response"


def test_pasted_text_clears_page_numbers_and_caches_calls():
    gemini_service.clear_caches()
    processed = process_direct_text(SAMPLE_ACADEMIC_NOTICE)
    payload = build_sample_intelligence_dict()
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        parsed=None,
        text=json.dumps(payload),
    )

    with patch("gemini_service.resolve_gemini_api_key", return_value=("AIzaValidFormat123456", "env")), \
         patch("gemini_service._create_client", return_value=mock_client):
        r1 = gemini_service.analyze_notice_with_gemini(processed, use_cache=True)
        r2 = gemini_service.analyze_notice_with_gemini(processed, use_cache=True)

    assert r1.success is True
    assert r1.cached is False
    assert r2.cached is True
    assert mock_client.models.generate_content.call_count == 1
    # Pasted text must have page_number cleared to None
    assert r1.data.registration_deadline.page_number is None


def test_completeness_and_integrity_checks():
    intel = ExtractedNoticeIntelligence.model_validate(build_sample_intelligence_dict())
    comp = compute_completeness_report(intel)
    # Supported: title, event_date, reg_deadline, eligibility, required_materials (5 of 8)
    assert comp.extracted_count == 5
    assert comp.total_required_fields == 8
    assert "Venue" in comp.ambiguous_fields
    assert "Registration Procedure" in comp.unavailable_fields

    issues = validate_and_augment_integrity_issues(intel)
    categories = {i.issue_category for i in issues}
    assert "Missing Event Venue" in categories
    assert "Missing Registration Procedure" in categories
    assert "Incomplete Contact Information" in categories


def test_conflicting_dates_preserved_in_integrity_issues():
    raw = build_sample_intelligence_dict()
    raw["event_date"]["status"] = "Ambiguous in source"
    raw["integrity_issues"].append(
        {
            "issue_title": "Conflicting Workshop Dates",
            "issue_category": "Conflicting Event Dates",
            "relevant_excerpts": ["Section A: Dec 15", "Section B: Dec 16"],
            "explanation": "Two sections cite different single-day dates.",
            "severity": "HIGH",
            "suggested_verification_action": "Confirm exact date with coordinator.",
        }
    )
    intel = ExtractedNoticeIntelligence.model_validate(raw)
    issues = validate_and_augment_integrity_issues(intel)
    assert issues[0].severity == "HIGH"
    assert issues[0].issue_category == "Conflicting Event Dates"


def test_student_relevance_guardrails_year_exclusion_and_missing_profile():
    intel = ExtractedNoticeIntelligence.model_validate(build_sample_intelligence_dict())

    # 1. Missing profile -> NEEDS VERIFICATION
    rel_empty = evaluate_student_relevance(intel, student_profile=None)
    assert rel_empty.classification == "NEEDS VERIFICATION"

    # 2. First-year student when notice is for 2nd/3rd year -> NOT CURRENTLY ELIGIBLE
    first_year = StudentProfile(
        department="Information Technology",
        academic_year="1st Year",
        interests=["AI", "Machine Learning"],
        preferred_categories=["Workshop"],
    )
    rel_first = evaluate_student_relevance(intel, student_profile=first_year)
    assert rel_first.classification == "NOT CURRENTLY ELIGIBLE"

    # 3. Missing eligibility in notice -> cannot claim HIGHLY RELEVANT
    raw_unclear = build_sample_intelligence_dict()
    raw_unclear["eligibility"]["value"] = None
    raw_unclear["eligibility"]["status"] = "Unavailable"
    intel_unclear = ExtractedNoticeIntelligence.model_validate(raw_unclear)
    second_year = StudentProfile(
        department="Information Technology",
        academic_year="2nd Year",
        interests=["AI"],
    )
    rel_unclear = evaluate_student_relevance(intel_unclear, student_profile=second_year)
    assert rel_unclear.classification != "HIGHLY RELEVANT"


def test_action_planner_deadline_statuses():
    assert compute_deadline_status(deadline_iso="2026-12-10", reference_date=date(2026, 12, 2)) == "Upcoming"
    assert compute_deadline_status(deadline_iso="2026-12-10", reference_date=date(2026, 12, 8)) == "Due soon"
    assert compute_deadline_status(deadline_iso="2026-12-10", reference_date=date(2026, 12, 11)) == "Past deadline"
    assert compute_deadline_status(deadline_text="Before the workshop", reference_date=date(2026, 12, 2)) == "Date unavailable"

    intel = ExtractedNoticeIntelligence.model_validate(build_sample_intelligence_dict())
    tasks = build_action_plan(intel, reference_date=date(2026, 12, 8))
    assert tasks[0].priority == "High"
    assert tasks[0].deadline_status == "Due soon"
    assert tasks[1].deadline_status == "Date unavailable"


def test_contextual_qa_grounded_and_handles_missing_info():
    gemini_service.clear_caches()
    processed = process_direct_text(SAMPLE_ACADEMIC_NOTICE)
    qa_payload = NoticeQAResponse(
        question="Is there a registration fee?",
        answer="The notice does not mention any registration fee.",
        supported_by_notice=False,
        evidence_excerpts=[],
        page_numbers=[],
        missing_info_note="Fee details were omitted from the announcement.",
    )
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        parsed=qa_payload,
        text=qa_payload.model_dump_json(),
    )

    with patch("gemini_service.resolve_gemini_api_key", return_value=("AIzaValidFormat123456", "env")), \
         patch("gemini_service._create_client", return_value=mock_client):
        res = gemini_service.ask_notice_with_gemini(processed, "Is there a registration fee?", use_cache=False)

    assert res.success is True
    assert res.data.supported_by_notice is False
    assert res.data.page_numbers == []

