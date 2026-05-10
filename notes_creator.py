"""
Akadverse - Notes Creator AI v2.1
=================================
Accepts: plain text, images of text, URLs, PDF/PPTX documents
Outputs: structured notes at SHORT (35%), MEDIUM (50%), or LONG (75%) length

Upgrades in v2.1:
  ✅ Gemini API integration (replaces Ollama)
  ✅ UUID-based temporary file naming (prevents collisions)
  ✅ MAX_UPLOAD_SIZE_MB guard (prevents API quota exhaustion)
"""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Any, Optional
import uvicorn
import json
import os
import logging
import re
import tempfile
import shutil
import uuid
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Identify this app for web/document loaders that honor USER_AGENT.
os.environ.setdefault("USER_AGENT", "AkadVerseBot/1.0")

# Reduce noise
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# ─────────────────────────────────────────────
# CONFIGURATION & GUARDS
# ─────────────────────────────────────────────
MAX_UPLOAD_SIZE_MB = 10 
LLM_QUOTA_BACKOFF_UNTIL = 0.0
MODEL_DISCOVERY_CACHE_TTL_SEC = 300
MODEL_DISCOVERY_CACHE_PATH = os.path.join(tempfile.gettempdir(), "akadverse_model_cache.json")

# ─────────────────────────────────────────────
# LLM - Google Gemini API Integration
# ─────────────────────────────────────────────
def _is_target_text_model(model_name: str) -> bool:
    """Allow only text-generation model families and skip non-target variants."""
    normalized = model_name.lower()
    if not (normalized.startswith("gemini") or normalized.startswith("gemma")):
        return False

    blocked_tokens = ["tts", "embedding", "image", "vision", "audio", "speech", "transcribe"]
    return not any(token in normalized for token in blocked_tokens)


def _load_model_cache(api_key_str: str) -> Optional[str]:
    try:
        if not os.path.exists(MODEL_DISCOVERY_CACHE_PATH):
            return None

        with open(MODEL_DISCOVERY_CACHE_PATH, "r", encoding="utf-8") as f:
            payload = json.load(f)

        cached_key = payload.get("api_key_hint")
        cached_model = payload.get("model")
        cached_at = float(payload.get("cached_at", 0))
        age = datetime.now().timestamp() - cached_at

        # Keep cache key lightweight without storing full secrets.
        key_hint = f"{len(api_key_str)}:{api_key_str[-4:] if len(api_key_str) >= 4 else api_key_str}"
        if cached_key != key_hint:
            return None

        if age > MODEL_DISCOVERY_CACHE_TTL_SEC:
            return None

        if not cached_model or not _is_target_text_model(cached_model):
            return None

        print(f"[Model] Using cached model: {cached_model}")
        return cached_model
    except Exception as e:
        print(f"[Model WARNING] Cache read failed ({e}).")
        return None


def _save_model_cache(api_key_str: str, model_name: str) -> None:
    try:
        key_hint = f"{len(api_key_str)}:{api_key_str[-4:] if len(api_key_str) >= 4 else api_key_str}"
        payload = {
            "api_key_hint": key_hint,
            "model": model_name,
            "cached_at": datetime.now().timestamp(),
        }
        with open(MODEL_DISCOVERY_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(payload, f)
    except Exception as e:
        print(f"[Model WARNING] Cache write failed ({e}).")


def get_valid_model_name(api_key_str: str, llm_class: Any) -> str:
    """Discover and validate a Gemini model dynamically to avoid 404 model errors."""
    default_model = "gemini-1.5-flash"
    cached_model = _load_model_cache(api_key_str)
    if cached_model:
        return cached_model

    priority_order = [
        "gemini-2.5-flash",
        "gemini-2.0-flash",
        "gemini-1.5-flash",
        "gemini-pro",
        "gemma-3-1b-it",
    ]
    priority_order = [m for m in priority_order if _is_target_text_model(m)]

    discovered_models = []
    try:
        from google import genai

        client = genai.Client(api_key=api_key_str)

        for model in client.models.list():
            model_name = getattr(model, "name", "")
            if not model_name:
                continue

            # Keep models that explicitly support content generation when exposed.
            supported_methods = getattr(model, "supported_generation_methods", None)
            if supported_methods and "generateContent" not in supported_methods:
                continue

            cleaned_name = model_name.replace("models/", "")
            if _is_target_text_model(cleaned_name):
                discovered_models.append(cleaned_name)
    except Exception as e:
        print(f"[Model WARNING] Listing failed ({e}). Trying fallback probes.")

    # Keep preferred models first, then try any additional discovered models.
    candidate_models = [m for m in priority_order if m in discovered_models]
    for model_name in discovered_models:
        if model_name not in candidate_models:
            candidate_models.append(model_name)

    # If nothing was discovered, probe the priority list directly.
    if not candidate_models:
        candidate_models = priority_order.copy()

    for candidate in candidate_models:
        try:
            probe_llm = llm_class(
                model=candidate,
                temperature=0.0,
                google_api_key=api_key_str,
                max_retries=0,
            )
            probe_llm.invoke("Reply with OK")
            print(f"[Model] Selected AI model dynamically: {candidate}")
            _save_model_cache(api_key_str, candidate)
            return candidate
        except Exception as probe_error:
            print(f"[Model WARNING] Candidate '{candidate}' failed probe: {probe_error}")

    print(f"[Model WARNING] No probed model worked. Defaulting to '{default_model}'.")
    return default_model


try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    api_key = os.getenv("GOOGLE_API_KEY")
    
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found")

    resolved_model = get_valid_model_name(api_key, ChatGoogleGenerativeAI)

    llm = ChatGoogleGenerativeAI(
        model=resolved_model,
        temperature=0.3, 
        google_api_key=api_key,
        max_retries=1
    )
    LLM_MODEL = resolved_model
    LLM_AVAILABLE = True
    print(f"✅ Gemini LLM ready: {LLM_MODEL}")
except Exception as e:
    llm = None
    LLM_AVAILABLE = False
    LLM_MODEL = "mock"
    print(f"⚠️  Gemini not available - running in MOCK mode: {e}")

# ─────────────────────────────────────────────
# DOCUMENT LOADERS
# ─────────────────────────────────────────────
try:
    from langchain_community.document_loaders import (
        PyPDFLoader,
        UnstructuredPowerPointLoader,
        WebBaseLoader,
    )
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    LOADERS_AVAILABLE = True
    print("✅ Document loaders ready (PDF, PPTX, URL)")
except ImportError:
    LOADERS_AVAILABLE = False
    print("⚠️  Document loaders not available (pip install langchain-community pypdf unstructured)")

# ─────────────────────────────────────────────
# OCR for images of text
# ─────────────────────────────────────────────
try:
    import pytesseract
    from PIL import Image
    OCR_AVAILABLE = True
    print("✅ OCR ready for image inputs")
except ImportError:
    OCR_AVAILABLE = False
    print("⚠️  Tesseract not available")

# ─────────────────────────────────────────────
# GEMINI VISION — fallback for weak OCR results
# ─────────────────────────────────────────────
try:
    from google import genai
    from google.genai import types
    GEMINI_VISION_AVAILABLE = True
    print("✅ Gemini Vision ready for image fallback")
except ImportError:
    genai = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]
    GEMINI_VISION_AVAILABLE = False
    print("⚠️  Gemini Vision not available")


# ─────────────────────────────────────────────
# NOTE LENGTH SETTINGS
# ─────────────────────────────────────────────
LENGTH_RATIOS = {
    "short":  0.35,
    "medium": 0.50,
    "long":   0.75,
}

NOTE_PROMPTS = {
    "short": """You are an expert academic note-taker. Create CONCISE structured notes from the content below.
Output format:
## [Topic Title]
**Key Concept:** [one-line definition]
**Core Points:**
- [Point 1]
- [Point 2]
- [Point 3]
**Remember:** [1 sentence summary]

Keep notes to roughly 35% of the original content length. Focus only on the most critical information.
Content:
{content}""",

    "medium": """You are an expert academic note-taker. Create MEDIUM-LENGTH structured notes from the content below.
Output format:
## [Topic Title]
**Key Concept:** [brief definition with context]
**Core Points:**
- [Point 1 with brief explanation]
- [Point 2 with brief explanation]
- [Point 3 with brief explanation]
**Examples/Applications:** [1-2 examples]
**Remember:** [2-3 sentence summary]

Keep notes to roughly 50% of the original content length. Balance detail with conciseness.
Content:
{content}""",

    "long": """You are an expert academic note-taker. Create COMPREHENSIVE structured notes from the content below.
Output format:
## [Topic Title]
**Key Concept:** [detailed definition]
**Background:** [context and why it matters]
**Core Points:**
- [Point 1 with full explanation]
- [Point 2 with full explanation]
- [Point 3 with full explanation]
**Examples/Applications:** [2-3 detailed examples]
**Common Mistakes:** [what students often get wrong]
**Remember:** [comprehensive summary paragraph]
## Glossary
- **[Term]:** [definition]
[repeat for all key terms]

Keep notes to roughly 75% of the original content length. Be thorough and detailed.
Content:
{content}""",
}


# ─────────────────────────────────────────────
# CORE FUNCTIONS
# ─────────────────────────────────────────────

def load_from_pdf(file_path: str) -> str:
    if not LOADERS_AVAILABLE:
        return f"[MOCK PDF CONTENT] Extraction from {os.path.basename(file_path)} skipped."
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    return "\n\n".join([p.page_content for p in pages])


def load_from_pptx(file_path: str) -> str:
    if not LOADERS_AVAILABLE:
        return f"[MOCK PPTX CONTENT] Extraction from {os.path.basename(file_path)} skipped."
    loader = UnstructuredPowerPointLoader(file_path)
    docs = loader.load()
    return "\n\n".join([d.page_content for d in docs])


def load_from_url(url: str) -> str:
    if not LOADERS_AVAILABLE:
        return f"[MOCK URL CONTENT] Scraping from {url} skipped."
    try:
        loader = WebBaseLoader(url)
        docs = loader.load()
        return "\n\n".join([d.page_content for d in docs])
    except Exception as e:
        raise RuntimeError(f"Could not load URL: {str(e)}") from e


def load_from_image(image_path: str) -> str:
    if not OCR_AVAILABLE:
        return "[MOCK IMAGE TEXT] OCR skipped."
    try:
        img = Image.open(image_path)
        text = pytesseract.image_to_string(img, config="--psm 6")
        return text.strip()
    except Exception as e:
        raise RuntimeError(f"Could not extract text from image: {str(e)}") from e


def _normalize_extracted_text(text: str) -> str:
    """Clean OCR or vision output before routing it into note generation."""
    return re.sub(r"\n{3,}", "\n\n", text or "").strip()


def _score_ocr_output(text: str, word_confidences: list[float]) -> dict[str, float | int]:
    """Score OCR quality so weak scans can be routed to Gemini Vision."""
    normalized = _normalize_extracted_text(text)
    words = re.findall(r"[A-Za-z0-9']+", normalized)
    alpha_count = sum(1 for char in normalized if char.isalpha())
    total_count = max(len(normalized), 1)
    alpha_ratio = alpha_count / total_count
    mean_confidence = sum(word_confidences) / len(word_confidences) if word_confidences else 0.0

    return {
        "characters": len(normalized),
        "words": len(words),
        "alpha_ratio": round(alpha_ratio, 3),
        "mean_confidence": round(mean_confidence, 2),
    }


def _should_use_gemini_vision(text: str, quality: dict[str, float | int]) -> bool:
    """Return True when Tesseract output is too thin or too noisy to trust."""
    normalized = _normalize_extracted_text(text)
    word_count = int(quality.get("words", 0))
    character_count = int(quality.get("characters", 0))
    alpha_ratio = float(quality.get("alpha_ratio", 0.0))
    mean_confidence = float(quality.get("mean_confidence", 0.0))

    # Very short, symbol-heavy, or low-confidence results usually mean Tesseract
    # saw shapes instead of readable content. That is the point where Gemini Vision
    # is a better fit because it can use image context rather than shapes alone.
    if not normalized:
        return True
    if word_count < 5:
        return True
    if character_count < 35:
        return True
    if alpha_ratio < 0.55:
        return True
    if mean_confidence and mean_confidence < 55:
        return True
    return False


def _extract_text_with_tesseract(image_path: str) -> tuple[str, dict[str, float | int]]:
    """Run Tesseract and return text plus a quality summary."""
    if not OCR_AVAILABLE:
        return "", {"characters": 0, "words": 0, "alpha_ratio": 0.0, "mean_confidence": 0.0}

    img = Image.open(image_path)
    grayscale = img.convert("L")
    raw_text = pytesseract.image_to_string(grayscale, config="--psm 6")

    try:
        data = pytesseract.image_to_data(grayscale, output_type=pytesseract.Output.DICT, config="--psm 6")
        confidences = [float(value) for value in data.get("conf", []) if str(value).strip() not in {"", "-1"}]
    except Exception:
        confidences = []

    cleaned_text = _normalize_extracted_text(raw_text)
    return cleaned_text, _score_ocr_output(cleaned_text, confidences)


def _extract_text_with_gemini_vision(image_path: str) -> str:
    """Use Gemini Vision to recover text when OCR confidence is too weak."""
    if not GEMINI_VISION_AVAILABLE or genai is None or types is None:
        raise RuntimeError("Gemini Vision is not available in this environment")

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is required for Gemini Vision fallback")

    with open(image_path, "rb") as image_file:
        image_bytes = image_file.read()

    image_extension = os.path.splitext(image_path)[1].lower()
    mime_type = {
        ".png": "image/png",
        ".webp": "image/webp",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".heic": "image/heic",
        ".heif": "image/heif",
    }.get(image_extension, "image/jpeg")

    client = genai.Client(api_key=api_key)
    prompt = (
        "Extract all readable text from this image. Preserve line breaks, names, "
        "headings, and obvious structure. If the image contains handwriting or a "
        "low-quality scan, infer the most likely text from context and return only "
        "the extracted text without commentary."
    )

    response = client.models.generate_content(
        model=LLM_MODEL if LLM_AVAILABLE and LLM_MODEL.startswith("gemini") else "gemini-2.5-flash",
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
    )

    vision_text = _normalize_extracted_text(response.text or "")
    if not vision_text:
        raise RuntimeError("Gemini Vision returned no extractable text")
    return vision_text


def extract_text_from_image(image_path: str) -> tuple[str, str, dict[str, float | int]]:
    """Route image text extraction through Tesseract first, then Gemini Vision."""
    if not OCR_AVAILABLE and not GEMINI_VISION_AVAILABLE:
        return "[MOCK IMAGE TEXT] OCR skipped.", "mock", {"characters": 0, "words": 0, "alpha_ratio": 0.0, "mean_confidence": 0.0}

    if not OCR_AVAILABLE:
        vision_text = _extract_text_with_gemini_vision(image_path)
        quality = _score_ocr_output(vision_text, [])
        return vision_text, "gemini_vision", quality

    tesseract_text, quality = _extract_text_with_tesseract(image_path)
    if tesseract_text and not _should_use_gemini_vision(tesseract_text, quality):
        return tesseract_text, "tesseract", quality

    if GEMINI_VISION_AVAILABLE:
        try:
            vision_text = _extract_text_with_gemini_vision(image_path)
            vision_quality = _score_ocr_output(vision_text, [])
            return vision_text, "gemini_vision", vision_quality
        except Exception as vision_error:
            logger.warning("Gemini Vision fallback failed: %s", vision_error)
            if tesseract_text:
                return tesseract_text, "tesseract_fallback", quality
            raise RuntimeError(f"Image extraction failed: {vision_error}") from vision_error

    if tesseract_text:
        return tesseract_text, "tesseract", quality

    raise RuntimeError("Image extraction failed: no usable OCR text found")


def chunk_content(content: str, chunk_size: int = 6000, overlap: int = 400) -> list:
    """Split long content into chunks. Gemini handles larger windows than Qwen."""
    if not LOADERS_AVAILABLE:
        words = content.split()
        chunks = []
        chunk_words = chunk_size // 5
        for i in range(0, len(words), chunk_words - overlap // 5):
            chunk = " ".join(words[i:i + chunk_words])
            if chunk: chunks.append(chunk)
        return chunks

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap
    )
    return splitter.split_text(content)


def _normalize_llm_content(content: Any) -> str:
    if isinstance(content, str): return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str): parts.append(item)
            elif isinstance(item, dict): parts.append(item.get("text", ""))
        return "\n".join([p for p in parts if p]).strip()
    if isinstance(content, dict): return content.get("text", str(content))
    return str(content)


def _invoke_llm(active_llm: Any, prompt: str) -> str:
    response = active_llm.invoke(prompt)
    normalized = _normalize_llm_content(getattr(response, "content", response)).strip()
    if not normalized:
        raise RuntimeError("LLM returned empty content")
    return normalized


def generate_notes(content: str, length: str = "medium", subject: str = "") -> str:
    length = length.lower()
    if length not in LENGTH_RATIOS: length = "medium"

    if not LLM_AVAILABLE or llm is None:
        return f"""## {subject or 'Study Notes'} ({length.upper()})
**Key Concept:** This is a mock note. 
**Core Points:**
- Gemini API is not active
- Running in MOCK mode
**Remember:** Add GOOGLE_API_KEY to generate real notes."""

    prompt_template = NOTE_PROMPTS[length]
    
    try:
        # Increase single-pass threshold for Gemini (it handles 1M tokens)
        if len(content) < 20000:
            prompt = prompt_template.format(
                content=f"{f'Subject: {subject}' + chr(10) if subject else ''}{content}"
            )
            return _invoke_llm(llm, prompt)

        # Chunk logic for extremely large documents
        chunks = chunk_content(content)
        all_notes = []

        # Process first 10 chunks (expanded from 5)
        for i, chunk in enumerate(chunks[:10]):
            prompt = prompt_template.format(
                content=f"{'Subject: ' + subject + chr(10) if subject else ''}Section {i+1}/{min(len(chunks),10)}:\n{chunk}"
            )
            all_notes.append(_invoke_llm(llm, prompt))

        if len(all_notes) == 1: return all_notes[0]

        combine_prompt = f"""Combine these {len(all_notes)} notes sections into one coherent set of {length} notes.
Remove duplicates and maintain the structure:
## headings, **bold** labels, and bullet points.

Sections:
{'---'.join(all_notes)}"""

        return _invoke_llm(llm, combine_prompt)
    except Exception as e:
        return f"## Error\nNotes generation failed: {str(e)}"


def count_words(text: str) -> int:
    return len(text.split())


# ─────────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────────

app = FastAPI(
    title="Akadverse Notes Creator AI",
    version="2.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class TextNoteRequest(BaseModel):
    content: str
    length: str = "medium"
    subject: str = ""
    user_id: str = ""
    tenant_id: str = "akadverse"

@app.post("/notes/from-text")
async def notes_from_text(req: TextNoteRequest):
    if not req.content.strip():
        raise HTTPException(status_code=400, detail="Content is empty")

    notes = generate_notes(req.content, req.length, req.subject)
    return {
        "status": "success",
        "notes": notes,
        "llm_model": LLM_MODEL,
        "timestamp": datetime.now().isoformat()
    }

@app.post("/notes/from-url")
async def notes_from_url(
    url: str = Form(...),
    length: str = Form("medium"),
    subject: str = Form(""),
    user_id: str = Form("")
):
    try:
        content = load_from_url(url)
        if not content.strip():
            raise HTTPException(status_code=400, detail="URL content extraction failed")

        notes = generate_notes(content, length, subject)
        return {"status": "success", "notes": notes}
    except HTTPException:
        raise
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Unexpected error in /notes/from-url")
        raise HTTPException(status_code=500, detail="Unexpected server error while processing URL") from e

@app.post("/notes/from-document")
async def notes_from_document(
    file: UploadFile = File(...),
    length: str = Form("medium"),
    subject: str = Form(""),
    user_id: str = Form("")
):
    # Fix 3: Size Guard
    file_size = 0
    file.file.seek(0, os.SEEK_END)
    file_size = file.file.tell()
    file.file.seek(0)
    
    if file_size > MAX_UPLOAD_SIZE_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File too large. Max {MAX_UPLOAD_SIZE_MB}MB allowed.")

    filename = (file.filename or "").lower()
    suffix = ".pdf" if filename.endswith(".pdf") else ".pptx" if filename.endswith(".pptx") else ".txt"

    # Fix 2: UUID naming to prevent collision
    unique_filename = f"{uuid.uuid4()}{suffix}"
    tmp_path = os.path.join(tempfile.gettempdir(), unique_filename)

    try:
        with open(tmp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        if suffix == ".pdf":
            content = load_from_pdf(tmp_path)
        elif suffix == ".pptx":
            content = load_from_pptx(tmp_path)
        else:
            with open(tmp_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
                
        if not content.strip():
            raise HTTPException(status_code=400, detail="Extraction failed")

        # Ensure subject is always a string for strict type-checkers.
        resolved_subject = subject or file.filename or ""
        notes = generate_notes(content, length, resolved_subject)
        return {"status": "success", "notes": notes, "llm_model": LLM_MODEL}
    except HTTPException:
        raise
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Unexpected error in /notes/from-document")
        raise HTTPException(status_code=500, detail="Unexpected server error while processing document") from e
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

@app.post("/notes/from-image")
async def notes_from_image(
    image: UploadFile = File(...),
    length: str = Form("medium"),
    subject: str = Form(""),
    user_id: str = Form("")
):
    unique_filename = f"{uuid.uuid4()}.jpg"
    tmp_path = os.path.join(tempfile.gettempdir(), unique_filename)
    try:
        with open(tmp_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)
        content, extraction_source, extraction_quality = extract_text_from_image(tmp_path)
        if not content.strip():
            raise HTTPException(status_code=400, detail="OCR failed")
        notes = generate_notes(content, length, subject)
        return {
            "status": "success",
            "notes": notes,
            "extraction_source": extraction_source,
            "extraction_quality": extraction_quality,
        }
    except HTTPException:
        raise
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Unexpected error in /notes/from-image")
        raise HTTPException(status_code=500, detail="Unexpected server error while processing image") from e
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
            
@app.get("/notes/length-modes")
def get_length_modes():
    """Get available note length modes and their ratios."""
    return {
        "modes": {
            "short":  {"ratio": "35%", "description": "Key concepts and bullet points only"},
            "medium": {"ratio": "50%", "description": "Balanced: concepts, points, and examples"},
            "long":   {"ratio": "75%", "description": "Comprehensive: full detail with glossary"},
        }
    }

@app.get("/health")
def health():
    return {"status": "ok", "llm": LLM_MODEL, "max_size_mb": MAX_UPLOAD_SIZE_MB}


@app.get("/health/llm")
def health_llm():
    return {
        "status": "ok",
        "llm_available": LLM_AVAILABLE,
        "discovered_model": LLM_MODEL,
        "timestamp": datetime.now().isoformat(),
    }

if __name__ == "__main__":
    uvicorn.run("notes_creator:app", host="127.0.0.1", port=8008, reload=True)