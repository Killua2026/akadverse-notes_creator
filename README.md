# AkadVerse: Notes Creator AI

**Tier 5 LLM / RAG-powered | Microservice Port: `8008`**

Transforms raw academic content from documents, images, and URLs into structured, high-retention study notes using intelligent multi-stage extraction.

## Table of Contents
- [What This Microservice Does](#what-this-microservice-does)
- [Architecture Overview](#architecture-overview)
- [Prerequisites](#prerequisites)
- [Getting Your API Key](#getting-your-api-key)
- [Installation](#installation)
- [Running the Server](#running-the-server)
- [Visual Demo Console](#visual-demo-console)
- [API Endpoints](#api-endpoints)
- [Testing with Swagger UI](#testing-with-swagger-ui)
- [Example Test Inputs](#example-test-inputs)
- [Understanding the Responses](#understanding-the-responses)
- [Generated Files](#generated-files)
- [Common Errors and Fixes](#common-errors-and-fixes)
- [Project Structure](#project-structure)

## What This Microservice Does

This service is a Tier 5 component of the AkadVerse AI-first e-learning platform. It resides in the My Learning module and is primarily accessed by students and the Study Virtual Assistant (StVA).

**Core Workflow:**

1.  **Input Ingestion:** Accepts raw text/PPTX files, and images of handwritten or printed notes.
2.  **Resilient Extraction:** Uses a "Switching Logic" pipeline: attempts local Tesseract OCR first, evaluates quality, and falls back to Gemini Vision for complex or messy handwriting.
3.  **Intelligent Summarization:** Leverages Gemini 1.5 Flash to compress content into three specific ratios (35%, 50%, or 75%) based on pedagogical requirements.
4.:** Produces Markdown-formatted notes including Key Concepts, Core Points, and Glossary terms.

**Key Design Decisions:**

*   **UUID Temporary Storage:** All file uploads are assigned a UUID4 filename to prevent concurrent user collisions.
*   **Size Guard:** Implements a 10MB `MAX_UPLOAD_SIZE_MB` limit to protect API quotas.
*   **OCR Quality Scoring:** Uses an alpha-ratio and confidence-based router to determine when to trigger advanced AI vision.

## Architecture Overview

```
Input Source (PDF, Image, URL)
    |
    v
[Stage 1: Extractor Router] (Tesseract / Gemini Vision)
    |
    v
[Stage 2: Note Synthesizer] (Gemini 1.5 Flash)
    |
    + Kafka Event 'notes.generated'
```

| Component      | Technology             | Purpose                      |
| :------------- | :--------------------- | :--------------------------- |
| API Layer      | FastAPI (Python 3.12)  | Async REST endpoints         |
| Core AI        | Gemini 1.5 Flash       | Note synthesis and summary   |
| OCR Engine     | Tesseract OCR          | Local printed text extraction |
| Vision AI      | Gemini Vision          | Handwritten text extraction (fallback) |
| Parsers        | PyPDF / Unstructured   | Document structure analysis  |

## Prerequisites

*   Python 3.12 or higher
*   Tesseract OCR Engine: Must be installed on the host OS.
    *   **Windows:** Download from UB Mannheim GitHub.
    *   **Path:** Ensure `C:\Program Files\Tesseract-OCR` is in your System PATH.
*   Google Gemini API Key

## Getting Your API Key

1.  Go to [https://aistudio.google.com/apikey](https://aistudio.google.com/apikey)
2.  Sign in with a Google account.
3.  Click Create API Key.
4.  Copy the key: you will paste it into the `.env` file.

## Installation

**Step 1 -- Set up your project folder**

```bash
mkdir akadverse-notes-creator
cd akadverse-notes-creator
```

**Step 2 -- Create and activate a virtual environment**

```bash
python -m venv venv
# Windows activation:
venv\Scripts\activate
```

**Step 3 -- Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 4 -- Configure `.env` file in the root directory:

```env
GOOGLE_API_KEY=your_gemini_key_here
```

## Running the Server

```bash
uvicorn notes_creator:app --host 127.0.0.1 --port 8008 --reload
```

Expected Terminal Output:

```
[Startup] AkadVerse Notes Creator initialising...
✅ Gemini LLM ready: gemini-1.5-flash
✅ Document loaders ready (PDF, PPTX, URL)
✅ OCR ready for image inputs
INFO:     Uvicorn running on http://127.0.0.1:8008
```

## Visual Demo Console

This service integrates with the AkadVerse Global Demo.

1.  Ensure the server is running on port 8008.
2.  Open `http://127.0.0.1:3000/akadverse_demo.html` in your browser.
3.  Use the "Notes Creator" tool in the right panel to test text, document, and image inputs.

## API Endpoints

### 1. `POST /notes/from-text`

**What it does:** Generates notes from raw string input.

**Request Body:**

| Field | Required | Default | Description |
|---|---|---|---|
| `content` | Yes | - | Raw text to summarize |
| `length` | No | medium | short, medium, or long |

### 2. `POST /notes/from-document`

**What it does:** Extracts and summarizes content from PDF or PPTX.

**Constraints:** Max file size 10MB.

### 3. `GET /health`

**What it does:** Confirms LLM availability and OCR configuration.

## Testing with Swagger UI

With the server running, open:
[http://127.0.0.1:8008/docs](http://127.0.0.1:8008/docs)

## Example Test Inputs

**Test 1 -- Basic Summary**

`POST /notes/from-text` with `content`: "The Nigerian grading system uses a 5.0 CGPA scale where 70% is an A."
Expected: Structured Markdown summary.

**Test 2 -- Document Guard**

Upload a file > 10MB to `POST /notes/from-document`.
Expected: `413 Request Entity Too Large`.

## Understanding the Responses

*   **Why use UUID naming?**
    Every upload is assigned a unique UUID to ensure that if multiple students upload "Lecture1.pdf" simultaneously, the files are isolated in the system temporary directory.

*   **The `[KAFKA MOCK]` line**
    In production, this service publishes to the `notes.generated` topic. Locally, this is logged to the terminal to confirm the logic would trigger downstream events.

## Generated Files

| File / Folder | What it is | Gitignore? |
| :------------ | :--------- | :--------- |
| `.env`        | API Credentials | Yes -- NEVER COMMIT |
| `*.pdf`       | Temporary uploads | Yes (auto-deleted) |

## Common Errors and Fixes

*   **Error: `tesseract` is not installed**
    Tesseract engine is missing from the OS. Download the installer and update your System PATH environment variable.

*   **Error: 429 Resource Exhausted**
    Gemini API quota exceeded. Wait 60 seconds or switch to a paid tier key.

## Project Structure

```
akadverse-notes-creator/
|-- notes_creator.py         # Main microservice logic
|-- requirements.txt         # Dependencies
|-- .env                     # API Key (Local)
|-- README.md                # Documentation
|-- .gitignore               # Exclusions
```

## Part of the AkadVerse Platform

This microservice is Tier 5 in the AkadVerse AI architecture, operating within the My Learning module alongside:

*   Orchestrator (Port 8000)
*   Note to Audio (Port 8006)
*   Slide Generator (Port 8004)

The `notes.generated` Kafka event published by this service is consumed by the Insight Engine.

---

AkadVerse AI Architecture -- v1.0