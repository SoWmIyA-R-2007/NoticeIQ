"""
Gemini API Service Module for NoticeIQ.

Integrates Google's Gemini API using the official `google-genai` Python SDK.
Provides secure key resolution, structured Pydantic JSON validation, caching,
timeout/error classification, and contextual Q&A without any fabricated outputs.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from pydantic import ValidationError

from prompts import (
    SYSTEM_INSTRUCTION_ANALYSIS,
    SYSTEM_INSTRUCTION_QA,
    build_notice_analysis_prompt,
    build_qa_prompt,
)
from schemas import (
    ExtractedNoticeIntelligence,
    NoticeQAResponse,
    ProcessedNotice,
    StudentProfile,
)

DEFAULT_GEMINI_MODEL = os.getenv("NOTICEIQ_GEMINI_MODEL", "gemini-3.8-flash")
SUPPORTED_GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
]
REQUEST_TIMEOUT_SECONDS = 45.0


@dataclass
class GeminiCallResult:
    """Generic result wrapper for Gemini API calls with explicit error reporting."""

    success: bool
    data: Optional[Any] = None
    model_used: str = DEFAULT_GEMINI_MODEL
    cached: bool = False
    error_type: Optional[str] = None
    error_message: Optional[str] = None


# In-memory response caches to avoid redundant API calls on UI reruns
_ANALYSIS_CACHE: Dict[str, ExtractedNoticeIntelligence] = {}
_QA_CACHE: Dict[str, NoticeQAResponse] = {}


def clear_caches() -> None:
    """Clear in-memory Gemini analysis and Q&A caches."""
    _ANALYSIS_CACHE.clear()
    _QA_CACHE.clear()


def resolve_gemini_api_key(explicit_key: Optional[str] = None) -> Tuple[str, str]:
    """
    Securely resolve GEMINI_API_KEY without hardcoding or logging secrets.

    Order:
    1. Explicit session key passed at runtime.
    2. Streamlit secrets (`st.secrets["gemini"]["api_key"]` or `st.secrets["GEMINI_API_KEY"]`).
    3. Environment variable (`GEMINI_API_KEY`).
    """
    if explicit_key and explicit_key.strip():
        return explicit_key.strip(), "session_input"

    try:
        import streamlit as st

        secrets = getattr(st, "secrets", None)
        if secrets is not None:
            try:
                if "gemini" in secrets and "api_key" in secrets["gemini"]:
                    val = str(secrets["gemini"]["api_key"]).strip()
                    if val and val != "YOUR_GEMINI_API_KEY":
                        return val, "streamlit_secrets"
            except Exception:
                pass
            try:
                if "GEMINI_API_KEY" in secrets:
                    val = str(secrets["GEMINI_API_KEY"]).strip()
                    if val and val != "YOUR_GEMINI_API_KEY":
                        return val, "streamlit_secrets"
            except Exception:
                pass
    except Exception:
        pass

    env_val = os.getenv("GEMINI_API_KEY", "").strip()
    if env_val and env_val not in ("YOUR_GEMINI_API_KEY", "your_gemini_api_key_here"):
        return env_val, "environment_variable"

    return "", "none"


def sanitize_error_message(raw_message: Any, secret_key: str = "") -> str:
    """Redact API keys or credential substrings before displaying or logging errors."""
    text = str(raw_message)
    if secret_key and len(secret_key) > 6:
        text = text.replace(secret_key, "[REDACTED_KEY]")
    text = re.sub(r"AIza[0-9A-Za-z_\-]{10,}", "[REDACTED_KEY]", text)
    return text


def _create_client(api_key: str):
    """Initialize official google.genai.Client with safe HTTP timeout."""
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=int(REQUEST_TIMEOUT_SECONDS * 1000)),
    )


def _classify_api_exception(exc: Exception, secret_key: str, model_name: str) -> Tuple[str, str]:
    """Map SDK, HTTP, timeout, and validation errors into clean diagnostic messages."""
    from google.genai import errors as genai_errors

    safe_msg = sanitize_error_message(exc, secret_key)
    lower = safe_msg.lower()

    if isinstance(exc, (json.JSONDecodeError, ValidationError, ValueError)):
        return (
            "invalid_response",
            "Gemini returned an invalid or malformed structured JSON response. Please retry.",
        )

    if isinstance(exc, TimeoutError) or "timeout" in lower or "timed out" in lower:
        return (
            "timeout",
            "The Gemini API request timed out. Please check your connection and try again.",
        )

    if isinstance(exc, ConnectionError):
        return (
            "network_error",
            "Unable to connect to the Gemini API due to a network error.",
        )

    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in (401, 403) or "api_key_invalid" in lower or "api key not valid" in lower or "permission_denied" in lower:
            return (
                "invalid_api_key",
                "Invalid Gemini API key or insufficient API permissions. Verify your key in Google AI Studio.",
            )
        if code == 429 or "resource_exhausted" in lower or "quota" in lower or "rate limit" in lower:
            return (
                "quota_exceeded",
                "Gemini API quota or rate limit exceeded. Wait briefly or switch to a lighter model like gemini-3.5-flash-lite.",
            )
        if code == 404 or "not found" in lower or "not supported" in lower:
            return (
                "model_unavailable",
                f"Gemini model '{model_name}' is unavailable for this key/endpoint.",
            )
        if code and int(code) >= 500:
            return (
                "network_error",
                "Gemini API encountered a temporary server error. Please retry shortly.",
            )

    if any(tok in lower for tok in ("api_key_invalid", "invalid api key", "api key not valid")):
        return (
            "invalid_api_key",
            "Invalid Gemini API key. Please check your credential configuration.",
        )
    if any(tok in lower for tok in ("quota", "resource_exhausted", "429", "rate limit")):
        return (
            "quota_exceeded",
            "Gemini API quota or rate limit exceeded.",
        )
    if any(tok in lower for tok in ("connect", "dns", "ssl", "network", "httpx")):
        return (
            "network_error",
            "Network error communicating with the Gemini API.",
        )

    return ("api_error", f"Gemini API error: {safe_msg[:220]}")


def verify_gemini_connection(
    api_key: Optional[str] = None,
    model_name: str = DEFAULT_GEMINI_MODEL,
) -> Dict[str, Any]:
    """Check whether the configured API key can reach the requested Gemini model."""
    resolved_key, source = resolve_gemini_api_key(api_key)
    if not resolved_key:
        return {
            "ok": False,
            "error_type": "missing_api_key",
            "source": source,
            "model": model_name,
            "message": "GEMINI_API_KEY is not configured. Add it via .streamlit/secrets.toml, environment variable, or session settings.",
        }

    try:
        client = _create_client(resolved_key)
        info = client.models.get(model=model_name)
        resolved_model = getattr(info, "name", model_name)
        return {
            "ok": True,
            "error_type": None,
            "source": source,
            "model": resolved_model,
            "message": f"Connected successfully to Gemini API ({resolved_model}).",
        }
    except Exception as exc:
        err_type, msg = _classify_api_exception(exc, resolved_key, model_name)
        return {
            "ok": False,
            "error_type": err_type,
            "source": source,
            "model": model_name,
            "message": msg,
        }


def parse_structured_json(raw_text: str, schema_cls):
    """Strip markdown fences if present and validate JSON text against a Pydantic schema."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Empty response text returned by Gemini.")
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    data = json.loads(cleaned)
    return schema_cls.model_validate(data)


def _analysis_cache_key(
    processed: ProcessedNotice,
    student_profile: Optional[StudentProfile],
    model_name: str,
) -> str:
    payload = {
        "source_type": processed.source_type,
        "text": processed.cleaned_text,
        "profile": student_profile.model_dump() if student_profile else None,
        "model": model_name,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def analyze_notice_with_gemini(
    processed: ProcessedNotice,
    student_profile: Optional[StudentProfile] = None,
    api_key: Optional[str] = None,
    model_name: str = DEFAULT_GEMINI_MODEL,
    use_cache: bool = True,
) -> GeminiCallResult:
    """
    Send a processed notice to the Gemini API and return validated `ExtractedNoticeIntelligence`.
    Never fabricates results if the API is unavailable.
    """
    if processed.is_empty or not processed.cleaned_text.strip():
        return GeminiCallResult(
            success=False,
            model_used=model_name,
            error_type="empty_input",
            error_message="Cannot analyze an empty notice. Provide readable PDF or text content.",
        )

    cache_key = _analysis_cache_key(processed, student_profile, model_name)
    if use_cache and cache_key in _ANALYSIS_CACHE:
        return GeminiCallResult(
            success=True,
            data=_ANALYSIS_CACHE[cache_key],
            model_used=model_name,
            cached=True,
        )

    resolved_key, _ = resolve_gemini_api_key(api_key)
    if not resolved_key:
        return GeminiCallResult(
            success=False,
            model_used=model_name,
            error_type="missing_api_key",
            error_message=(
                "Gemini API key is missing. Configure GEMINI_API_KEY in your environment, "
                ".streamlit/secrets.toml, or the session API key field."
            ),
        )

    prompt = build_notice_analysis_prompt(processed=processed, student_profile=student_profile)

    try:
        from google.genai import types

        client = _create_client(resolved_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION_ANALYSIS,
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=ExtractedNoticeIntelligence,
            ),
        )

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, ExtractedNoticeIntelligence):
            validated = parsed
        elif isinstance(parsed, dict):
            validated = ExtractedNoticeIntelligence.model_validate(parsed)
        else:
            raw_text = getattr(response, "text", "") or ""
            validated = parse_structured_json(raw_text, ExtractedNoticeIntelligence)

        # Enforce null page_number for pasted text inputs (Feature 3 rule)
        if processed.source_type == "text":
            for attr in (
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
            ):
                field_obj = getattr(validated, attr, None)
                if field_obj is not None:
                    field_obj.page_number = None
            for ev in validated.timeline_dates:
                ev.page_number = None
            for task in validated.action_tasks:
                task.page_number = None

        if use_cache:
            _ANALYSIS_CACHE[cache_key] = validated

        return GeminiCallResult(
            success=True,
            data=validated,
            model_used=model_name,
            cached=False,
        )
    except Exception as exc:
        err_type, err_msg = _classify_api_exception(exc, resolved_key, model_name)
        return GeminiCallResult(
            success=False,
            model_used=model_name,
            error_type=err_type,
            error_message=err_msg,
        )


def ask_notice_with_gemini(
    processed: ProcessedNotice,
    question: str,
    student_profile: Optional[StudentProfile] = None,
    api_key: Optional[str] = None,
    model_name: str = DEFAULT_GEMINI_MODEL,
    use_cache: bool = True,
) -> GeminiCallResult:
    """
    Answer a student's question grounded strictly in the uploaded notice via Gemini API.
    """
    clean_q = (question or "").strip()
    if not clean_q:
        return GeminiCallResult(
            success=False,
            model_used=model_name,
            error_type="invalid_input",
            error_message="Please enter a question about the notice.",
        )

    if processed.is_empty or not processed.cleaned_text.strip():
        return GeminiCallResult(
            success=False,
            model_used=model_name,
            error_type="empty_input",
            error_message="Please upload or paste a notice before asking questions.",
        )

    q_payload = {
        "text_hash": hashlib.sha256(processed.cleaned_text.encode("utf-8")).hexdigest(),
        "question": clean_q.lower(),
        "profile": student_profile.model_dump() if student_profile else None,
        "model": model_name,
    }
    cache_key = hashlib.sha256(json.dumps(q_payload, sort_keys=True).encode("utf-8")).hexdigest()

    if use_cache and cache_key in _QA_CACHE:
        return GeminiCallResult(
            success=True,
            data=_QA_CACHE[cache_key],
            model_used=model_name,
            cached=True,
        )

    resolved_key, _ = resolve_gemini_api_key(api_key)
    if not resolved_key:
        return GeminiCallResult(
            success=False,
            model_used=model_name,
            error_type="missing_api_key",
            error_message="Gemini API key is missing. Configure GEMINI_API_KEY to use Ask Your Notice.",
        )

    prompt = build_qa_prompt(processed=processed, question=clean_q, student_profile=student_profile)

    try:
        from google.genai import types

        client = _create_client(resolved_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION_QA,
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=NoticeQAResponse,
            ),
        )

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, NoticeQAResponse):
            validated = parsed
        elif isinstance(parsed, dict):
            validated = NoticeQAResponse.model_validate(parsed)
        else:
            raw_text = getattr(response, "text", "") or ""
            validated = parse_structured_json(raw_text, NoticeQAResponse)

        if processed.source_type == "text":
            validated.page_numbers = []

        if use_cache:
            _QA_CACHE[cache_key] = validated

        return GeminiCallResult(
            success=True,
            data=validated,
            model_used=model_name,
            cached=False,
        )
    except Exception as exc:
        err_type, err_msg = _classify_api_exception(exc, resolved_key, model_name)
        return GeminiCallResult(
            success=False,
            model_used=model_name,
            error_type=err_type,
            error_message=err_msg,
        )

