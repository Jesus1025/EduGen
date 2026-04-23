"""
Rutas para endpoints de generación de evaluaciones desde documentos.
Incluye taxonomía de Bloom, reroll, y manejo de PDF/DOCX.
"""

from fastapi import APIRouter, HTTPException, Request, UploadFile, File, Form
from fastapi.responses import JSONResponse
import json
import os
import io
import secrets
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta, timezone

from backend.models.guide_schema import (
    EvaluationRequest,
    RerollRequest,
    EvaluationItem,
    BLOOM_LEVELS,
    EVALUATION_JSON_SCHEMA,
)
from backend.services.guide_llm import (
    gemini_rest_generate_json,
    openai_rest_generate_json,
    GUIDE_CREATIVE_TEMP,
    GUIDE_TOP_P,
    GEMINI_API_KEY,
    OPENAI_API_KEY,
    GUIDE_LLM_PROVIDER,
    GeminiUsageBlockedError,
)

router = APIRouter(prefix="/evaluation", tags=["evaluations"])

# Constantes de configuración (desde .env)
MAX_DOCUMENT_CHARS = int(os.getenv("MAX_DOCUMENT_CHARS", "50000"))
MAX_UPLOAD_SIZE_BYTES = int(os.getenv("MAX_UPLOAD_SIZE_BYTES", "10485760"))
ALLOWED_DOCUMENT_FORMATS = os.getenv("ALLOWED_DOCUMENT_FORMATS", "pdf,docx,txt").split(",")
MAX_EVALUATION_ITEMS = int(os.getenv("MAX_EVALUATION_ITEMS", "15"))
MAX_REROLLS_PER_ITEM = int(os.getenv("MAX_REROLLS_PER_ITEM", "3"))

# Almacenamiento temporal de evaluaciones (en producción usar base de datos)
_EVALUATIONS_CACHE: Dict[str, Any] = {}

def _cleanup_old_cache(max_age_hours: int = 24):
    """Limpia evaluaciones en caché más antiguas que max_age_hours."""
    now = datetime.now(timezone.utc)
    to_delete = [
        k for k, v in _EVALUATIONS_CACHE.items()
        if (now - v.get("created_at", now)).total_seconds() > max_age_hours * 3600
    ]
    for k in to_delete:
        del _EVALUATIONS_CACHE[k]


def _extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extrae texto de PDF usando pypdf."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(file_bytes))
        text_parts = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                text_parts.append(text)
        return "\n".join(text_parts)
    except Exception as exc:
        raise RuntimeError(f"Error al procesar PDF: {exc}") from exc


def _extract_text_from_docx(file_bytes: bytes) -> str:
    """Extrae texto de DOCX usando python-docx."""
    try:
        from docx import Document
        doc = Document(io.BytesIO(file_bytes))
        text_parts = []
        for para in doc.paragraphs:
            if para.text.strip():
                text_parts.append(para.text)
        return "\n".join(text_parts)
    except Exception as exc:
        raise RuntimeError(f"Error al procesar DOCX: {exc}") from exc


def _extract_text_from_txt(file_bytes: bytes) -> str:
    """Extrae texto de archivo TXT."""
    try:
        return file_bytes.decode("utf-8", errors="replace")
    except Exception as exc:
        raise RuntimeError(f"Error al procesar TXT: {exc}") from exc


def _extract_document_text(file_bytes: bytes, filename: str) -> str:
    """Detecta formato y extrae texto del documento."""
    ext = filename.lower().split(".")[-1] if "." in filename else ""
    if ext == "pdf":
        return _extract_text_from_pdf(file_bytes)
    elif ext == "docx":
        return _extract_text_from_docx(file_bytes)
    elif ext == "txt":
        return _extract_text_from_txt(file_bytes)
    else:
        raise ValueError(f"Formato no soportado: {ext}")


def _truncate_text(text: str, max_chars: int = MAX_DOCUMENT_CHARS) -> str:
    """Trunca texto de forma prudente (por párrafos)."""
    if len(text) <= max_chars:
        return text
    lines = text.split("\n")
    result = []
    for line in lines:
        if len("\n".join(result)) + len(line) + 1 > max_chars:
            break
        result.append(line)
    return "\n".join(result)


def _build_evaluation_prompt(document_text: str, num_items: int, difficulty: str) -> str:
    """Construye prompt para generar evaluación."""
    return f"""Eres un docente experto creando una evaluación educativa basada en el siguiente documento.

DOCUMENTO:
{document_text}

INSTRUCCIONES:
- Genera exactamente {num_items} preguntas de opción múltiple.
- Cada pregunta debe corresponder a UN nivel de Bloom: recognize, understand, apply, analyze, evaluate, create.
- Distribuye de forma inteligente los niveles según el contenido y dificultad "{difficulty}".
- Para cada pregunta, proporciona 4 opciones (una correcta, tres distractores plausibles).
- El enunciado debe ser coherente con el nivel Bloom asignado.
- Incluye un fragmento del documento (source_snippet) que sustenta la respuesta.

Devuelve un JSON con esta estructura exacta (sin markdown):
{{
  "items": [
    {{
      "id": "item-1",
      "bloom_level": "recognize",
      "enunciation": "¿Cuál de los siguientes es...?",
      "options": ["Opción A", "Opción B (CORRECTA)", "Opción C", "Opción D"],
      "correct_option": 1,
      "item_type": "multiple_choice",
      "source_snippet": "Fragmento del documento que sustenta la pregunta"
    }},
    ...
  ]
}}
"""


def _build_reroll_prompt(document_context: str, bloom_level: str, theme_hint: Optional[str]) -> str:
    """Construye prompt para regenerar un item individual."""
    theme = theme_hint or "tema general del documento"
    return f"""Eres un docente regenerando UNA pregunta de evaluación.

NIVEL BLOOM: {bloom_level} ({BLOOM_LEVELS[bloom_level]['description']})
CONTEXTO TEMÁTICO: {theme}
DOCUMENTO:
{document_context}

Genera UNA NUEVA pregunta de opción múltiple que:
- Esté en el nivel Bloom '{bloom_level}'
- Se relacione con el tema "{theme}"
- Sea coherente con el documento proporcionado
- Tenga 4 opciones (una correcta, tres distractores)
- No repita preguntas típicas; varía enfoques y perspectivas

Devuelve solo JSON (sin markdown):
{{
  "items": [
    {{
      "id": "item-reroll",
      "bloom_level": "{bloom_level}",
      "enunciation": "Pregunta nueva aquí",
      "options": ["A", "B (CORRECTA)", "C", "D"],
      "correct_option": 1,
      "item_type": "multiple_choice",
      "source_snippet": "Fragmento del documento"
    }}
  ]
}}
"""


@router.post("/generate-from-document")
async def generate_evaluation_from_document(
    request: Request,
    file: UploadFile = File(...),
    num_items: int = Form(10),
    difficulty: str = Form("mixed"),
):
    """
    Sube un documento (PDF, DOCX o TXT), extrae texto, y genera evaluación con Bloom.
    
    - file: Archivo a subir (PDF, DOCX, TXT)
    - num_items: Número de preguntas a generar (máx MAX_EVALUATION_ITEMS)
    - difficulty: "easy", "medium", "hard", "mixed"
    """
    user = request.session.get("user")
    if not user:
        raise HTTPException(status_code=401, detail="No autenticado")

    # Validar archivo
    if file.size > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Archivo muy grande. Máximo: {MAX_UPLOAD_SIZE_BYTES} bytes",
        )

    filename = file.filename or "document"
    ext = filename.split(".")[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_DOCUMENT_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Formato no permitido. Soportados: {', '.join(ALLOWED_DOCUMENT_FORMATS)}",
        )

    # Leer archivo
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Archivo vacío")

    # Extraer texto
    try:
        text = _extract_document_text(file_bytes, filename)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"No se pudo procesar documento: {exc}")

    # Truncar
    text = _truncate_text(text, MAX_DOCUMENT_CHARS)

    # Validar número de items
    num_items = max(1, min(num_items, MAX_EVALUATION_ITEMS))
    if difficulty not in ("easy", "medium", "hard", "mixed"):
        difficulty = "mixed"

    # Generar evaluación con LLM
    prompt = _build_evaluation_prompt(text, num_items, difficulty)
    
    try:
        if GUIDE_LLM_PROVIDER == "openai" and OPENAI_API_KEY:
            try:
                parsed = await openai_rest_generate_json(
                    prompt,
                    "Eres experto en pedagogía. Genera evaluaciones estructuradas en JSON.",
                    temperature=GUIDE_CREATIVE_TEMP,
                    top_p=GUIDE_TOP_P,
                )
            except Exception as oa_exc:
                print(f"OpenAI evaluación falló ({oa_exc}); probando Gemini")
                if not GEMINI_API_KEY:
                    raise HTTPException(status_code=502, detail="No se pudo generar evaluación") from oa_exc
                try:
                    parsed = await gemini_rest_generate_json(
                        prompt,
                        EVALUATION_JSON_SCHEMA,
                        "Eres experto en pedagogía. Genera evaluaciones estructuradas en JSON.",
                        temperature=GUIDE_CREATIVE_TEMP,
                        top_p=GUIDE_TOP_P,
                    )
                except GeminiUsageBlockedError as gq:
                    raise HTTPException(
                        status_code=503,
                        detail=(
                            "OpenAI no generó la evaluación y Gemini está sin cuota o facturación (429). "
                            "Revisa OPENAI_API_KEY o recarga créditos en https://aistudio.google.com"
                        ),
                    ) from gq
        else:
            if not GEMINI_API_KEY:
                raise HTTPException(
                    status_code=500,
                    detail="Falta GEMINI_API_KEY en backend/.env",
                )
            try:
                parsed = await gemini_rest_generate_json(
                    prompt,
                    EVALUATION_JSON_SCHEMA,
                    "Eres experto en pedagogía. Genera evaluaciones estructuradas en JSON.",
                    temperature=GUIDE_CREATIVE_TEMP,
                    top_p=GUIDE_TOP_P,
                )
            except GeminiUsageBlockedError:
                if not OPENAI_API_KEY:
                    raise HTTPException(
                        status_code=503,
                        detail=(
                            "Gemini sin saldo o cuota (429 / facturación). "
                            "Recarga en https://aistudio.google.com o configura OPENAI_API_KEY en backend/.env."
                        ),
                    )
                parsed = await openai_rest_generate_json(
                    prompt,
                    "Eres experto en pedagogía. Genera evaluaciones estructuradas en JSON.",
                    temperature=GUIDE_CREATIVE_TEMP,
                    top_p=GUIDE_TOP_P,
                )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Error LLM: {exc}")

    # Validar y normalizar respuesta
    items = parsed.get("items", []) if isinstance(parsed, dict) else []
    if not items:
        raise HTTPException(status_code=502, detail="La IA no generó evaluación válida")

    # Normalizar items
    normalized_items = []
    for i, item in enumerate(items[:MAX_EVALUATION_ITEMS]):
        if not isinstance(item, dict):
            continue
        bloom = item.get("bloom_level", "recognize").lower()
        if bloom not in BLOOM_LEVELS:
            bloom = "recognize"
        normalized_items.append({
            "id": item.get("id", f"item-{i+1}"),
            "bloom_level": bloom,
            "bloom_label": BLOOM_LEVELS[bloom]["label"],
            "enunciation": item.get("enunciation", ""),
            "options": item.get("options", []),
            "correct_option": item.get("correct_option", 0),
            "item_type": item.get("item_type", "multiple_choice"),
            "source_snippet": item.get("source_snippet", ""),
            "rerolls_used": 0,
        })

    # Almacenar en caché
    eval_id = f"eval-{secrets.token_hex(8)}"
    _EVALUATIONS_CACHE[eval_id] = {
        "created_at": datetime.now(timezone.utc),
        "user_email": user.get("email", "unknown"),
        "filename": filename,
        "document_text": text,  # Para reroll
        "items": normalized_items,
    }

    # Limpiar caché antiguo
    _cleanup_old_cache()

    return {
        "evaluation_id": eval_id,
        "items_count": len(normalized_items),
        "items": normalized_items,
        "source_document": filename,
    }


@router.post("/reroll-item")
async def reroll_evaluation_item(
    request: Request,
    payload: RerollRequest,
):
    """
    Regenera un item individual de evaluación en el mismo nivel Bloom.
    
    - item_id: ID del item a regenerar
    - bloom_level: Nivel Bloom a mantener
    - document_context: Fragmento del documento para contexto
    - theme_hint: Opcional, pista temática
    """
    user = request.session.get("user")
    if not user:
        raise HTTPException(status_code=401, detail="No autenticado")

    # Por ahora, el document_context se pasa directamente en la solicitud
    # En un sistema más avanzado, se recuperaría de la caché
    if not payload.document_context:
        raise HTTPException(status_code=400, detail="document_context es requerido")

    if payload.bloom_level not in BLOOM_LEVELS:
        raise HTTPException(status_code=400, detail=f"Bloom level no válido: {payload.bloom_level}")

    # Generar nuevo item
    prompt = _build_reroll_prompt(
        payload.document_context,
        payload.bloom_level,
        payload.theme_hint,
    )

    try:
        if GUIDE_LLM_PROVIDER == "openai" and OPENAI_API_KEY:
            try:
                parsed = await openai_rest_generate_json(
                    prompt,
                    "Eres experto en pedagogía. Genera UN único item de evaluación en JSON.",
                    temperature=GUIDE_CREATIVE_TEMP + 0.1,  # Más variado
                    top_p=GUIDE_TOP_P,
                )
            except Exception:
                if not GEMINI_API_KEY:
                    raise
                try:
                    parsed = await gemini_rest_generate_json(
                        prompt,
                        EVALUATION_JSON_SCHEMA,
                        "Eres experto en pedagogía. Genera UN único item de evaluación en JSON.",
                        temperature=GUIDE_CREATIVE_TEMP + 0.1,
                        top_p=GUIDE_TOP_P,
                    )
                except GeminiUsageBlockedError as gq:
                    raise HTTPException(
                        status_code=503,
                        detail=(
                            "OpenAI falló y Gemini está sin cuota (429). "
                            "Revisa claves o facturación en AI Studio."
                        ),
                    ) from gq
        else:
            if not GEMINI_API_KEY:
                raise HTTPException(
                    status_code=500,
                    detail="Falta GEMINI_API_KEY en backend/.env",
                )
            try:
                parsed = await gemini_rest_generate_json(
                    prompt,
                    EVALUATION_JSON_SCHEMA,
                    "Eres experto en pedagogía. Genera UN único item de evaluación en JSON.",
                    temperature=GUIDE_CREATIVE_TEMP + 0.1,
                    top_p=GUIDE_TOP_P,
                )
            except GeminiUsageBlockedError:
                if not OPENAI_API_KEY:
                    raise HTTPException(
                        status_code=503,
                        detail=(
                            "Gemini sin saldo o cuota. "
                            "Recarga en https://aistudio.google.com o configura OPENAI_API_KEY en backend/.env."
                        ),
                    )
                parsed = await openai_rest_generate_json(
                    prompt,
                    "Eres experto en pedagogía. Genera UN único item de evaluación en JSON.",
                    temperature=GUIDE_CREATIVE_TEMP + 0.1,
                    top_p=GUIDE_TOP_P,
                )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Error LLM en reroll: {exc}")

    # Validar respuesta
    items = parsed.get("items", []) if isinstance(parsed, dict) else []
    if not items:
        raise HTTPException(status_code=502, detail="No se generó item válido en reroll")

    item = items[0]
    bloom = item.get("bloom_level", payload.bloom_level).lower()
    if bloom not in BLOOM_LEVELS:
        bloom = payload.bloom_level

    return {
        "id": item.get("id", payload.item_id),
        "bloom_level": bloom,
        "bloom_label": BLOOM_LEVELS[bloom]["label"],
        "enunciation": item.get("enunciation", ""),
        "options": item.get("options", []),
        "correct_option": item.get("correct_option", 0),
        "item_type": item.get("item_type", "multiple_choice"),
        "source_snippet": item.get("source_snippet", ""),
    }


@router.get("/bloom-levels")
async def get_bloom_levels():
    """Devuelve definiciones de los 6 niveles de Bloom."""
    return {
        "levels": [
            {
                "key": k,
                "label": v["label"],
                "description": v["description"],
                "keywords": v["keywords"],
            }
            for k, v in BLOOM_LEVELS.items()
        ]
    }
