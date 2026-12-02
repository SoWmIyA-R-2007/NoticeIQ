"""
Smart Action Planner for NoticeIQ.

Converts extracted notice facts into prioritized student action tasks and computes
accurate deadline statuses (`Upcoming`, `Due soon`, `Past deadline`, `Date unavailable`)
relative to the actual current date—without inventing deadlines.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import List, Optional

from schemas import (
    ActionTask,
    DeadlineStatus,
    ExtractedNoticeIntelligence,
)

DUE_SOON_DAYS = 3

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%d %B %Y",
    "%d %b %Y",
    "%B %d, %Y",
    "%b %d, %Y",
    "%B %d %Y",
    "%b %d %Y",
    "%d/%m/%Y",
    "%d-%m-%Y",
)


def parse_explicit_date(
    deadline_iso: Optional[str] = None,
    deadline_text: Optional[str] = None,
) -> Optional[date]:
    """
    Parse an explicitly stated date string into a `date` object.
    Returns None for relative phrases (e.g., 'Before the workshop') or missing dates.
    """
    for candidate in (deadline_iso, deadline_text):
        if not candidate or not candidate.strip():
            continue
        text = candidate.strip()
        # Strip ordinal suffixes like 10th, 1st, 2nd, 3rd
        cleaned = re.sub(r"\b(\d{1,2})(st|nd|rd|th)\b", r"\1", text, flags=re.IGNORECASE)
        cleaned = re.sub(r"^(before|by|on|until)\s+", "", cleaned, flags=re.IGNORECASE).strip()
        for fmt in _DATE_FORMATS:
            try:
                return datetime.strptime(cleaned, fmt).date()
            except ValueError:
                continue
    return None


def compute_deadline_status(
    deadline_iso: Optional[str] = None,
    deadline_text: Optional[str] = None,
    reference_date: Optional[date] = None,
) -> DeadlineStatus:
    """
    Compute deadline urgency status relative to `reference_date` (defaults to `date.today()`).
    """
    parsed = parse_explicit_date(deadline_iso=deadline_iso, deadline_text=deadline_text)
    if parsed is None:
        return "Date unavailable"

    today = reference_date or date.today()
    delta_days = (parsed - today).days
    if delta_days < 0:
        return "Past deadline"
    if delta_days <= DUE_SOON_DAYS:
        return "Due soon"
    return "Upcoming"


def build_action_plan(
    intelligence: ExtractedNoticeIntelligence,
    reference_date: Optional[date] = None,
) -> List[ActionTask]:
    """
    Normalize AI-extracted tasks with deterministic deadline status calculations,
    and ensure core registration/attendance steps are represented when supported by the notice.
    """
    today = reference_date or date.today()
    tasks: List[ActionTask] = []

    for raw_task in intelligence.action_tasks:
        status = compute_deadline_status(
            deadline_iso=raw_task.deadline_iso,
            deadline_text=raw_task.deadline_text,
            reference_date=today,
        )
        tasks.append(
            raw_task.model_copy(update={"deadline_status": status})
        )

    # Ensure key registration task exists if registration_deadline was explicitly extracted
    reg_dl = intelligence.registration_deadline
    if reg_dl.status == "Supported by source" and reg_dl.value:
        has_reg_task = any("regist" in t.task_title.lower() or "apply" in t.task_title.lower() for t in tasks)
        if not has_reg_task:
            dl_status = compute_deadline_status(deadline_text=reg_dl.value, reference_date=today)
            tasks.insert(
                0,
                ActionTask(
                    task_title="Complete registration",
                    task_description=intelligence.registration_procedure.value or "Complete event registration as specified in the notice.",
                    priority="High",
                    deadline_text=reg_dl.value,
                    deadline_iso=None,
                    deadline_status=dl_status,
                    required_materials=[],
                    prerequisites=[],
                    supporting_evidence=reg_dl.supporting_excerpt,
                    page_number=reg_dl.page_number,
                ),
            )

    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    tasks.sort(key=lambda t: priority_order.get(t.priority, 3))
    return tasks

