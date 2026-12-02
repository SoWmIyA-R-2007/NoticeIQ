"""
Unit tests for `schemas.py` Pydantic validation and JSON parsing in `gemini_service.py`.
"""

import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gemini_service import parse_structured_json
from schemas import EvidenceField, ExtractedNoticeIntelligence, NoticeQAResponse


def build_sample_intelligence_dict() -> dict:
    return {
        "notice_title": {
            "field_name": "notice_title",
            "value": "Two-Day AI and Machine Learning Workshop",
            "supporting_excerpt": "The Department of Information Technology is organizing a two-day AI and Machine Learning workshop on December 15 and 16, 2026.",
            "page_number": 1,
            "status": "Supported by source",
            "notes": None,
        },
        "notice_category": "Workshop",
        "summary": "The Department of Information Technology is hosting a two-day AI & ML workshop on Dec 15-16, 2026 for 2nd and 3rd year students.",
        "organizing_body": {
            "field_name": "organizing_body",
            "value": "Department of Information Technology",
            "supporting_excerpt": "The Department of Information Technology is organizing a two-day AI and Machine Learning workshop",
            "page_number": 1,
            "status": "Supported by source",
            "notes": None,
        },
        "event_date": {
            "field_name": "event_date",
            "value": "December 15 and 16, 2026",
            "supporting_excerpt": "organizing a two-day AI and Machine Learning workshop on December 15 and 16, 2026.",
            "page_number": 1,
            "status": "Supported by source",
            "notes": None,
        },
        "registration_deadline": {
            "field_name": "registration_deadline",
            "value": "December 10, 2026",
            "supporting_excerpt": "Interested participants must register before December 10, 2026.",
            "page_number": 1,
            "status": "Supported by source",
            "notes": None,
        },
        "venue": {
            "field_name": "venue",
            "value": None,
            "supporting_excerpt": "The venue will be announced later.",
            "page_number": 1,
            "status": "Ambiguous in source",
            "notes": "Venue is explicitly marked TBA.",
        },
        "eligibility": {
            "field_name": "eligibility",
            "value": "Second-year and third-year students",
            "supporting_excerpt": "Second-year and third-year students are eligible.",
            "page_number": 1,
            "status": "Supported by source",
            "notes": None,
        },
        "registration_procedure": {
            "field_name": "registration_procedure",
            "value": None,
            "supporting_excerpt": None,
            "page_number": None,
            "status": "Unavailable",
            "notes": None,
        },
        "registration_fee": {
            "field_name": "registration_fee",
            "value": None,
            "supporting_excerpt": None,
            "page_number": None,
            "status": "Unavailable",
            "notes": None,
        },
        "required_materials": {
            "field_name": "required_materials",
            "value": "Laptops",
            "supporting_excerpt": "Participants must bring their laptops.",
            "page_number": 1,
            "status": "Supported by source",
            "notes": None,
        },
        "contact_information": {
            "field_name": "contact_information",
            "value": None,
            "supporting_excerpt": None,
            "page_number": None,
            "status": "Unavailable",
            "notes": None,
        },
        "event_duration": {
            "field_name": "event_duration",
            "value": "Two days",
            "supporting_excerpt": "a two-day AI and Machine Learning workshop",
            "page_number": 1,
            "status": "Supported by source",
            "notes": None,
        },
        "timeline_dates": [
            {
                "label": "Registration Deadline",
                "date_display": "December 10, 2026",
                "date_iso": "2026-12-10",
                "event_type": "Deadline",
                "page_number": 1,
                "supporting_excerpt": "Interested participants must register before December 10, 2026.",
            },
            {
                "label": "AI & ML Workshop",
                "date_display": "December 15-16, 2026",
                "date_iso": "2026-12-15",
                "event_type": "Event",
                "page_number": 1,
                "supporting_excerpt": "workshop on December 15 and 16, 2026.",
            },
        ],
        "integrity_issues": [
            {
                "issue_title": "Venue To Be Announced",
                "issue_category": "Missing Event Venue",
                "relevant_excerpts": ["The venue will be announced later."],
                "explanation": "The physical room or online platform has not been disclosed yet.",
                "severity": "MEDIUM",
                "suggested_verification_action": "Monitor department announcements for venue updates.",
            }
        ],
        "relevance_assessment": {
            "classification": "HIGHLY RELEVANT",
            "relevance_summary": "Matches IT department, 2nd year eligibility, and AI/ML workshop interest.",
            "eligibility_assessment": "2nd-year status meets the stated 'Second-year and third-year students' criterion.",
            "matching_reasons": ["Matches AI interest", "Eligible academic year (2nd Year)"],
            "unmet_eligibility_conditions": [],
            "information_needed_for_confirmation": [],
            "evidence_excerpts": ["Second-year and third-year students are eligible."],
        },
        "action_tasks": [
            {
                "task_title": "Complete workshop registration",
                "task_description": "Register before the deadline.",
                "priority": "High",
                "deadline_text": "December 10, 2026",
                "deadline_iso": "2026-12-10",
                "deadline_status": "Upcoming",
                "required_materials": [],
                "prerequisites": ["Confirm registration link with department"],
                "supporting_evidence": "Interested participants must register before December 10, 2026.",
                "page_number": 1,
            },
            {
                "task_title": "Prepare laptop",
                "task_description": "Bring your laptop to the workshop.",
                "priority": "Medium",
                "deadline_text": "Before the workshop",
                "deadline_iso": None,
                "deadline_status": "Date unavailable",
                "required_materials": ["Laptop"],
                "prerequisites": [],
                "supporting_evidence": "Participants must bring their laptops.",
                "page_number": 1,
            },
        ],
    }


def test_evidence_field_normalizes_blank_values():
    field = EvidenceField(field_name="venue", value="   ", supporting_excerpt="", page_number="0")
    assert field.value is None
    assert field.supporting_excerpt is None
    assert field.page_number is None


def test_parse_structured_json_accepts_fenced_valid_payload():
    payload = build_sample_intelligence_dict()
    fenced = f"```json\n{json.dumps(payload)}\n```"
    parsed = parse_structured_json(fenced, ExtractedNoticeIntelligence)
    assert parsed.notice_category == "Workshop"
    assert parsed.registration_deadline.value == "December 10, 2026"


def test_parse_structured_json_rejects_malformed_json():
    with pytest.raises((ValueError, json.JSONDecodeError, ValidationError)):
        parse_structured_json("{bad json", ExtractedNoticeIntelligence)

    with pytest.raises((ValueError, json.JSONDecodeError, ValidationError)):
        parse_structured_json(json.dumps({"unexpected": 1}), NoticeQAResponse)

