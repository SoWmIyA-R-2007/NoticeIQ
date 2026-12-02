# NoticeIQ — AI-Powered Academic Notice Intelligence & Action Assistant

**Tagline:** *Understand. Verify. Prioritize. Act.*

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-0F2942.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-2563EB.svg)](https://streamlit.io/)
[![Google GenAI](https://img.shields.io/badge/google--genai-Gemini%20API-4285F4.svg)](https://ai.google.dev/)
[![Pydantic](https://img.shields.io/badge/Pydantic-v2-16A34A.svg)](https://docs.pydantic.dev/)

---

## 1. Project Introduction

**NoticeIQ** is an AI-powered academic notice intelligence and action assistant built for the **Model or API Integration** assignment. Rather than acting as a generic PDF summarizer or open-ended chatbot, NoticeIQ combines Google's Gemini API (`google-genai` SDK) with strict Pydantic validation, evidence-linked extraction, notice integrity checking, student eligibility intelligence, and deadline-aware action planning.

---

## 2. Problem Statement

College students regularly receive dense announcements regarding examinations, workshops, internships, hackathons, certifications, placement drives, seminars, assignments, scholarships, and campus events. Critical operational facts—registration deadlines, eligibility criteria, required materials, and venues—are frequently buried inside lengthy prose or ambiguous multi-page circulars. Generic summarizers neither verify whether an opportunity actually fits an individual student's department/year nor surface missing or contradictory details.

---

## 3. Objectives

1. Ingest academic notices cleanly from both uploaded PDFs (with page preservation via PyMuPDF) and direct pasted text.
2. Integrate Google's **Gemini API** via the official `google-genai` Python SDK to produce structured, Pydantic-validated intelligence.
3. Ground every extracted field in verbatim source excerpts, PDF page numbers, and explicit evidence statuses.
4. Detect incomplete, ambiguous, or contradictory notice content through an automated **Notice Integrity Checker**.
5. Distinguish topical relevance from confirmed eligibility using an optional **Student Profile**.
6. Convert announcements into prioritized action tasks with live date-relative deadline statuses.
7. Enable evidence-grounded **Ask Your Notice** Q&A protected against embedded prompt-injection instructions.

---

## 4. Proposed Solution

NoticeIQ processes untrusted PDF or text notices through a multi-stage pipeline:
1. **Document Validation & Extraction (`notice_processor.py`)**: Uses PyMuPDF to validate size/length, reject corrupted or encrypted PDFs, detect scanned image-only PDFs, and preserve `[Page N]` markers.
2. **Structured Gemini Reasoning (`gemini_service.py` + `prompts.py`)**: Sends sanitized notice content to Gemini (`gemini-3.8-flash` default) with `response_mime_type="application/json"` and `response_schema=ExtractedNoticeIntelligence`.
3. **Deterministic Guardrails (`relevance_engine.py` + `action_planner.py`)**: Computes information completeness separately from evidence status, augments integrity warnings, enforces conservative eligibility guardrails, and calculates deadline urgency (`Upcoming`, `Due soon`, `Past deadline`, `Date unavailable`) against `date.today()`.

---

## 5. Novelty & Differentiating Features

- **Evidence-Based Extraction**: Every attribute cites its verbatim sentence, PDF page number (when applicable), and status (`Supported by source`, `Ambiguous in source`, `Unavailable`).
- **Notice Integrity Checker**: Flags contradictions (e.g., conflicting event dates or deadlines), missing venues, unclear eligibility, missing registration procedures, and incomplete contact details across `HIGH`, `MEDIUM`, and `LOW` severities without claiming document authenticity.
- **Student Relevance vs. Eligibility Separation**: Explicitly separates whether an event matches student interests from whether stated eligibility criteria are met (`HIGHLY RELEVANT`, `PARTIALLY RELEVANT`, `NOT CURRENTLY ELIGIBLE`, `NEEDS VERIFICATION`).
- **Smart Action Planner**: Converts notices into prioritized checklists using real-time deadline calculations without inventing missing dates.
- **Prompt-Injection Hardening**: Wraps notice text in `<UNTRUSTED_NOTICE_CONTENT>` delimiters with strict system instructions prohibiting execution of instructions inside uploaded documents.

---

## 6. Technology Stack

| Layer | Technology |
|---|---|
| **Frontend UI** | Streamlit |
| **Backend Language** | Python 3.10+ |
| **AI Model & SDK** | Google Gemini API via official `google-genai` SDK (`gemini-3.8-flash`) |
| **PDF Processing** | PyMuPDF (`pymupdf`) |
| **Schema Validation** | Pydantic v2 (`schemas.py`) |
| **Data & Charts** | Pandas, Plotly |
| **Testing** | Pytest |
| **Version Control & Hosting** | Git, GitHub, Streamlit Community Cloud |

---

## 7. Architecture Diagram

```
┌───────────────────────────────────────────────────────────────────┐
│                    Streamlit Dashboard (app.py)                   │
│  PDF / Text Input • Student Profile • Charts • Action Checklist   │
└──────────────┬────────────────────────────────────┬───────────────┘
               │                                    │
               ▼                                    ▼
┌──────────────────────────────┐     ┌──────────────────────────────┐
│  Notice Processor            │     │  Gemini Service              │
│  (notice_processor.py)       │────▶│  (gemini_service.py)         │
│  • PyMuPDF page extraction   │     │  • Secure key resolution     │
│  • Scanned / encrypted check │     │  • google-genai Client       │
└──────────────────────────────┘     │  • Pydantic JSON validation  │
                                     │  • Response SHA-256 caching  │
                                     └──────────────┬───────────────┘
                                                    │
                       ┌────────────────────────────┴────────────────────┐
                       ▼                                                 ▼
        ┌──────────────────────────────┐                  ┌──────────────────────────────┐
        │ Relevance & Integrity Engine │                  │ Smart Action Planner         │
        │ (relevance_engine.py)        │                  │ (action_planner.py)          │
        │ • Completeness indicator     │                  │ • Real-date deadline status  │
        │ • Integrity augmentation     │                  │ • Priority-ordered tasks     │
        │ • Eligibility guardrails     │                  └──────────────────────────────┘
        └──────────────────────────────┘
```

---

## 8. Workflow

1. **Input**: Student uploads a PDF or pastes announcement text and optionally fills Department, Academic Year, Interests, and Preferred Categories.
2. **Preview**: NoticeIQ displays extracted text (with page numbers) and any structural warnings before calling Gemini.
3. **AI Analysis**: Clicking **Analyze Notice with Gemini AI** invokes `analyze_notice_with_gemini`, validates JSON into `ExtractedNoticeIntelligence`, runs deterministic integrity/completeness/relevance/action engines, and updates the dashboard.
4. **Interactive Q&A**: Students ask targeted questions in **Ask Your Notice**, receiving answers backed solely by verbatim excerpts and PDF page numbers.

---

## 9. Gemini API Integration Explanation

`gemini_service.py` uses the official `google-genai` SDK (`from google import genai`):
- **Credential Security**: Reads `GEMINI_API_KEY` from session input, `st.secrets["gemini"]["api_key"]`, or environment variables, and redacts key patterns (`AIza...`) from all error messages.
- **Structured Outputs**: Configures `types.GenerateContentConfig(response_mime_type="application/json", response_schema=...)` for both `ExtractedNoticeIntelligence` and `NoticeQAResponse`.
- **Caching**: Stores SHA-256 keyed results in `_ANALYSIS_CACHE` and `_QA_CACHE` to prevent duplicate API calls during Streamlit reruns.
- **Error Handling**: Explicitly classifies `missing_api_key`, `invalid_api_key`, `quota_exceeded`, `model_unavailable`, `timeout`, `network_error`, and `invalid_response` without ever substituting fake AI responses.

---

## 10. Folder Structure

```
NoticeIQ/
├── app.py                     # Streamlit dashboard & user workflow
├── gemini_service.py          # Official google-genai integration, caching & error handling
├── notice_processor.py        # PyMuPDF PDF extraction, validation & text cleaning
├── prompts.py                 # Grounded system/user prompts & injection guards
├── schemas.py                 # Pydantic models for evidence, integrity, relevance, actions & Q&A
├── relevance_engine.py        # Completeness indicator, integrity checks & eligibility guardrails
├── action_planner.py          # Action task builder & current-date deadline status computation
├── requirements.txt           # Project dependencies
├── README.md                  # Full project documentation
├── .gitignore                 # Excludes secrets, .env, caches
├── .env.example               # Sample environment variable template
├── .streamlit/
│   ├── config.toml            # White, navy & electric blue Streamlit theme
│   └── secrets.toml.example   # Sample Streamlit secrets template
├── tests/
│   ├── test_processor.py      # PDF/text ingestion & edge-case tests
│   ├── test_schemas.py        # Pydantic schema & JSON parsing tests
│   └── test_analysis.py       # Integrity, relevance, action planner, Q&A & error-handling tests
└── assets/
    └── logo.png               # NoticeIQ brand icon
```

---

## 11. Installation Instructions

```bash
cd NoticeIQ
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## 12. API Key Configuration

> **Never commit `.streamlit/secrets.toml` or `.env` containing real API keys.**

### Local Streamlit Secrets (Recommended)
Create `.streamlit/secrets.toml` from `.streamlit/secrets.toml.example`:
```toml
[gemini]
api_key = "YOUR_GEMINI_API_KEY"
```

### Environment Variable
```powershell
# Windows PowerShell
$env:GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
```
```bash
# macOS / Linux
export GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
```

### Streamlit Community Cloud
Add the `[gemini]` `api_key` block under **App Settings → Secrets**.

---

## 13. Execution Instructions

```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## 14. Example Inputs and Outputs

> **Note:** The output below is an illustrative demonstration for the sample notice. In the live app, all outputs are generated dynamically by the Gemini API.

### Sample Input Notice
> *"The Department of Information Technology is organizing a two-day AI and Machine Learning workshop on December 15 and 16, 2026. Second-year and third-year students are eligible. Interested participants must register before December 10, 2026. Participants must bring their laptops. The venue will be announced later."*

### Expected Structured Output Highlights
- **Category:** `Workshop`
- **Event Date:** `December 15 and 16, 2026` *(Supported by source)*
- **Registration Deadline:** `December 10, 2026` *(Supported by source)*
- **Eligibility:** `Second-year and third-year students` *(Supported by source)*
- **Required Materials:** `Laptops` *(Supported by source)*
- **Venue:** `Unavailable` *(Ambiguous in source: "The venue will be announced later.")*
- **Integrity Warning (`MEDIUM`):** *Missing Event Venue* — Confirm venue announcement from IT Department before attending.
- **Student Relevance (2nd Year IT, Interest: AI):** `HIGHLY RELEVANT`
- **Action Checklist:**
  1. **Complete workshop registration** (`High`, Deadline: `December 10, 2026`)
  2. **Prepare laptop** (`Medium`, Deadline: `Before the workshop` → `Date unavailable`)
- **Sample Q&A ("Is there a registration fee?"):** *"The notice does not mention any registration fee."* (`supported_by_notice: false`)

---

## 15. Testing Methodology

NoticeIQ separates offline deterministic unit tests (which mock external network calls and require no API credentials) from live Gemini API integration verification:

```bash
pytest tests/ -v
```

Test coverage includes:
- Valid multi-page PDF page preservation & pasted text processing (`test_processor.py`)
- Empty inputs, oversized PDFs, corrupted PDFs, password-protected PDFs, and scanned image-only PDF detection (`test_processor.py`)
- Pydantic schema validation and malformed JSON rejection (`test_schemas.py`)
- Missing key, invalid key, quota error classification, API key redaction, response caching, integrity checks, conflicting dates, student relevance guardrails, action deadline status calculations, and grounded Q&A (`test_analysis.py`)

---

## 16. Limitations

- **No OCR in Initial Prototype**: Scanned/image-only PDFs are detected and rejected cleanly with a prompt to paste text instead.
- **Content Consistency vs. Authenticity**: The Integrity Checker inspects internal contradictions and missing operational details—it does not cryptographically verify official college signatures.
- **API & Quota Dependency**: Live notice intelligence and Q&A require network access and a valid Gemini API key within quota limits.

---

## 17. Future Enhancements

- Optional OCR pipeline for scanned circular images.
- Multi-notice comparison and conflict detection across an entire semester calendar.
- ICS calendar export after user confirmation of extracted dates.

---

## 18. Screenshots

*(Capture screenshots of the NoticeIQ Dashboard, Evidence Extraction Table, Integrity Checker, Student Relevance Card, Smart Action Planner, and Ask Your Notice panel after running locally.)*

---

## 19. GitHub Repository Information

- **Project Name:** NoticeIQ – AI-Powered Academic Notice Intelligence & Action Assistant
- **GitHub Repository URL:** [https://github.com/SoWmIyA-R-2007/NoticeIQ](https://github.com/SoWmIyA-R-2007/NoticeIQ)

