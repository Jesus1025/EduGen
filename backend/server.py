from fastapi import FastAPI, HTTPException, Request, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.sessions import SessionMiddleware
from pydantic import BaseModel
import google.generativeai as genai
from google.oauth2 import id_token
from google.auth.transport import requests as google_requests
from google.auth import default as google_auth_default
from google.oauth2 import service_account
import os
import re
import json
import base64
import hashlib
import random
import secrets
import httpx
import urllib.parse
import time
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv
from typing import Any, Optional

# Import new modular components
from backend.routes.guides import router as guides_router
from backend.routes.evaluations import router as evaluations_router
from backend.models.guide_schema import GuideRequest, EvaluationRequest, BLOOM_LEVELS
from backend.services.guide_llm import GeminiUsageBlockedError, gemini_http_usage_blocked

load_dotenv()

app = FastAPI()

frontend_url = os.getenv("FRONTEND_URL", "http://localhost:8000")
session_secret = os.getenv("SESSION_SECRET", "change-this-in-production")
cookie_secure = os.getenv("COOKIE_SECURE", "false").lower() == "true"


def _loopback_canonical_origin(host_header: str, canonical_base_url: str) -> Optional[str]:
    """Si FRONTEND_URL es localhost o 127.0.0.1 y el Host actual es el otro (mismo puerto), devuelve el origen canónico."""
    host_header = (host_header or "").strip()
    if not host_header:
        return None
    try:
        canon = urllib.parse.urlparse((canonical_base_url or "").strip())
        if canon.scheme not in ("http", "https") or not canon.hostname:
            return None
    except Exception:
        return None
    ch = canon.hostname.lower()
    if ch not in ("localhost", "127.0.0.1"):
        return None
    cp = canon.port or (443 if canon.scheme == "https" else 80)
    try:
        incoming = urllib.parse.urlparse(f"http://{host_header}")
    except Exception:
        return None
    if not incoming.hostname:
        return None
    ih = incoming.hostname.lower()
    if ih not in ("localhost", "127.0.0.1"):
        return None
    ip = incoming.port or (443 if canon.scheme == "https" else 80)
    if ip != cp or ih == ch:
        return None
    return f"{canon.scheme}://{canon.netloc}"


class LoopbackCanonicalHostMiddleware(BaseHTTPMiddleware):
    """Evita mezclar localhost y 127.0.0.1: las cookies de sesión no se comparten y rompe OAuth (state/PKCE)."""

    async def dispatch(self, request: Request, call_next):
        target_origin = _loopback_canonical_origin(request.headers.get("host", ""), frontend_url)
        if target_origin:
            path = request.url.path or "/"
            query = request.url.query
            location = f"{target_origin.rstrip('/')}{path}"
            if query:
                location = f"{location}?{query}"
            return RedirectResponse(location, status_code=302)
        return await call_next(request)


app.add_middleware(
    SessionMiddleware,
    secret_key=session_secret,
    same_site="lax",
    https_only=cookie_secure,
    max_age=60 * 60 * 8,
)

allowed_origins = [frontend_url, "http://127.0.0.1:8000", "http://localhost:8000"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-EduGen-Guide-Source",
        "X-EduGen-Layout-Variant",
        "X-EduGen-Levels-Applied",
        "X-EduGen-Levels-Keys",
    ],
)

app.add_middleware(LoopbackCanonicalHostMiddleware)

# Register new modular routers
app.include_router(guides_router)
app.include_router(evaluations_router)

@app.get("/")
async def serve_frontend():
    # Busca el archivo en la carpeta frontend que está un nivel arriba
    index_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html")
    if os.path.exists(index_path):
        return FileResponse(
            index_path,
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
            },
        )
    return {"status": "online", "message": "Backend listo, pero no se encontró index.html"}

GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

GUIDE_LLM_PROVIDER = os.getenv("GUIDE_LLM_PROVIDER", "gemini").strip().lower()
# markdown = guía en líneas EDUGEN (sin JSON); json = salida JSON estructurada (modo antiguo)
GUIDE_OUTPUT_FORMAT = os.getenv("GUIDE_OUTPUT_FORMAT", "markdown").strip().lower()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_GUIDE_MODEL = os.getenv("OPENAI_GUIDE_MODEL", "gpt-4o").strip()
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1").strip().rstrip("/")
OPENAI_REST_READ_TIMEOUT = float(os.getenv("OPENAI_REST_READ_TIMEOUT", "120"))

GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "")
GOOGLE_REDIRECT_URI = os.getenv("GOOGLE_REDIRECT_URI", "http://localhost:8000/auth/google/callback")
# false (por defecto) = siempre GOOGLE_REDIRECT_URI, igual que antes (misma URL en navegador que en Google Cloud).
# true = redirect según el Host de la petición; registra en Google Cloud cada variante (localhost y 127.0.0.1).
OAUTH_USE_REQUEST_ORIGIN = os.getenv("OAUTH_USE_REQUEST_ORIGIN", "false").lower() in ("1", "true", "yes")
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_SCOPES = [
    "openid",
    "email",
    "profile",
    "https://www.googleapis.com/auth/drive.file",
    "https://www.googleapis.com/auth/drive.readonly",
]
GOOGLE_DRIVE_FILES_URL = "https://www.googleapis.com/drive/v3/files"
VERTEX_PROJECT_ID = os.getenv("VERTEX_PROJECT_ID", os.getenv("GOOGLE_CLOUD_PROJECT", "")).strip()
VERTEX_LOCATION = os.getenv("VERTEX_LOCATION", "us-central1").strip()
VERTEX_IMAGE_MODEL = os.getenv("VERTEX_IMAGE_MODEL", "imagen-3.0-fast-generate-001").strip()
VERTEX_SERVICE_ACCOUNT_PATH = os.getenv("VERTEX_SERVICE_ACCOUNT_PATH", "").strip()
VERTEX_SERVICE_ACCOUNT_JSON = os.getenv("VERTEX_SERVICE_ACCOUNT_JSON", "").strip()
GEMINI_IMAGE_MODEL = os.getenv("GEMINI_IMAGE_MODEL", "imagen-3.0-fast-generate-001").strip()
IMAGE_PROVIDER = os.getenv("IMAGE_PROVIDER", "auto").strip().lower()
GUIDE_CREATIVE_TEMP = float(os.getenv("GUIDE_CREATIVE_TEMP", "1.05"))
GUIDE_TOP_P = float(os.getenv("GUIDE_TOP_P", "0.95"))
# Gemini 3.1 primero (más capaz; gemini-3-pro-preview está apagado por Google). Fallback 2.5.
_DEFAULT_GEMINI_TEXT_MODELS = (
    "gemini-3.1-pro-preview,gemini-3-flash-preview,gemini-3.1-flash-lite-preview,"
    "gemini-2.5-pro,gemini-2.5-flash,gemini-2.0-flash"
)
# SDK legacy si REST falla (evitar gemini-1.5-pro: suele dar 404 en v1beta con claves AI Studio actuales)
_LEGACY_GENAI_MODELS = [
    "gemini-3.1-pro-preview",
    "gemini-3-flash-preview",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
]
GEMINI_REST_CONNECT_TIMEOUT = float(os.getenv("GEMINI_REST_CONNECT_TIMEOUT", "15"))
GEMINI_REST_READ_TIMEOUT = float(os.getenv("GEMINI_REST_READ_TIMEOUT", "120"))
GEMINI_REST_MAX_OUTPUT_TOKENS = int(os.getenv("GEMINI_REST_MAX_OUTPUT_TOKENS", "8192"))
# Solo modelos gemini-3*: high|medium|low|minimal (vacío = default de la API, suele ser high)
GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "").strip()

# Suffix para prompts de imagen educativo
IMAGE_STYLE = "Minimalist children's educational illustration, flat vector art, thick black outlines, pure white background, no shading, high contrast, subject centered, no labels, no text."

GUIDE_SYSTEM_INSTRUCTION = """Eres experto en pedagogía NEEP y diseño instruccional.
Cada guía que generas debe sentirse distinta: títulos, ejemplos, metáforas, tipo de pares, frase para copiar, taller y escenas de imagen deben variar de verdad entre una solicitud y otra.
Prohibido reutilizar plantillas genéricas (p. ej. nombres literales "PARTE 1/2/3", "CONCEPTO A/B", "Opción A/B", "LA BASE/EL CENTRO/EL BORDE", "X ES VIDA") salvo que estén fuertemente contextualizados al tema y suenen naturales.
Inventa nombres propios al concepto y al nivel; respeta el esquema JSON exacto y los tipos de datos.
Incluye el objeto visualTheme en cada guía: elige preset, densidad y patrón de fondo acordes al tema (colores hex opcionales solo si son legibles en papel).
Los campos "prompt" son solo para generador de imágenes: inglés, cortos, sin texto ni letras dentro de la imagen."""

GUIDE_SYSTEM_INSTRUCTION_MD = """Eres experto en pedagogía NEEP y diseño instruccional.
Cada guía debe sentirse distinta entre solicitudes: títulos, ejemplos, metáforas, pares, frase para copiar, taller e ilustraciones deben cambiar de verdad.
No uses JSON. Sigue exactamente el formato de líneas que pide el usuario (marcadores EDUGEN y prefijos A1|… A7|…).
Incluye siempre las líneas V|… del tema visual (preset, densidad, patrón) alineadas al tono del concepto.
Los prompts de imagen van en inglés, cortos, sin texto dibujado dentro de la escena."""

GUIDE_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "learningObjectives": {
            "type": "array",
            "minItems": 2,
            "maxItems": 4,
            "items": {"type": "string"},
        },
        "oa": {"type": "string"},
        "neep": {"type": "string"},
        "concept": {"type": "string"},
        "layoutVariant": {
            "type": "string",
            "description": "Plantilla de disposición en el cliente: standard | compact | visual_heavy | spread",
        },
        "visualTheme": {
            "type": "object",
            "description": "Tema visual por guía (molde de color y ritmo en el cliente).",
            "properties": {
                "preset": {
                    "type": "string",
                    "description": "indigo | ocean | forest | sunset | lavender | slate | paper | berry",
                },
                "density": {"type": "string", "description": "comfortable | compact"},
                "pattern": {"type": "string", "description": "dots | plain | lines"},
                "cardRadius": {"type": "string", "description": "rounded | sharp"},
                "primaryHex": {"type": "string"},
                "secondaryHex": {"type": "string"},
            },
        },
        "levels": {
            "type": "object",
            "properties": {
                "act1_intro": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "description": {"type": "string"},
                        "items": {
                            "type": "array",
                            "minItems": 3,
                            "maxItems": 5,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"},
                                    "info": {"type": "string"},
                                    "prompt": {"type": "string"},
                                },
                                "required": ["name", "info", "prompt"],
                            },
                        },
                    },
                    "required": ["title", "description", "items"],
                },
                "act2_matching": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "description": {"type": "string"},
                        "pairs": {
                            "type": "array",
                            "minItems": 3,
                            "maxItems": 5,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "left": {"type": "string"},
                                    "right": {"type": "string"},
                                    "emoji": {"type": "string"},
                                },
                                "required": ["left", "right", "emoji"],
                            },
                        },
                    },
                    "required": ["title", "description", "pairs"],
                },
                "act3_visual_selection": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "description": {"type": "string"},
                        "instruction": {"type": "string"},
                        "options": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": 3,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "label": {"type": "string"},
                                    "prompt": {"type": "string"},
                                },
                                "required": ["label", "prompt"],
                            },
                        },
                    },
                    "required": ["title", "description", "instruction", "options"],
                },
                "act4_word_copy": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "description": {"type": "string"},
                        "phrase": {"type": "string"},
                    },
                    "required": ["title", "description", "phrase"],
                },
                "act5_tracing": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "description": {"type": "string"},
                        "words": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": 4,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "word": {"type": "string"},
                                    "emoji": {"type": "string"},
                                },
                                "required": ["word", "emoji"],
                            },
                        },
                    },
                    "required": ["title", "description", "words"],
                },
                "act6_workshop_3d": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "description": {"type": "string"},
                        "steps": {
                            "type": "array",
                            "minItems": 3,
                            "maxItems": 5,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "step": {"type": "string"},
                                    "name": {"type": "string"},
                                    "desc": {"type": "string"},
                                    "color": {"type": "string"},
                                },
                                "required": ["step", "name", "desc", "color"],
                            },
                        },
                    },
                    "required": ["title", "description", "steps"],
                },
                "act7_coloring": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "description": {"type": "string"},
                        "instruction": {"type": "string"},
                        "prompt": {"type": "string"},
                    },
                    "required": ["title", "description", "instruction", "prompt"],
                },
            },
            "required": [
                "act1_intro",
                "act2_matching",
                "act3_visual_selection",
                "act4_word_copy",
                "act5_tracing",
                "act6_workshop_3d",
                "act7_coloring",
            ],
        },
    },
    "required": ["learningObjectives", "oa", "neep", "concept", "levels"],
}

GUIDE_LEVEL_KEYS: tuple[str, ...] = (
    "act1_intro",
    "act2_matching",
    "act3_visual_selection",
    "act4_word_copy",
    "act5_tracing",
    "act6_workshop_3d",
    "act7_coloring",
)

# Cada POST elige una al azar; el cliente cambia columnas, tamaños de imagen y bloques (no solo colores).
GUIDE_LAYOUT_VARIANTS_ALLOWED: tuple[str, ...] = (
    "standard",
    "compact",
    "visual_heavy",
    "spread",
)
GUIDE_LAYOUT_VARIANTS_SET = frozenset(GUIDE_LAYOUT_VARIANTS_ALLOWED)

_LEVEL_KEY_ALIASES: dict[str, str] = {
    "act1": "act1_intro",
    "act1intro": "act1_intro",
    "act2": "act2_matching",
    "act2matching": "act2_matching",
    "act3": "act3_visual_selection",
    "act3visual_selection": "act3_visual_selection",
    "act4": "act4_word_copy",
    "act4word_copy": "act4_word_copy",
    "act5": "act5_tracing",
    "act5tracing": "act5_tracing",
    "act6": "act6_workshop_3d",
    "act6workshop_3d": "act6_workshop_3d",
    "act7": "act7_coloring",
    "act7coloring": "act7_coloring",
}

EXTRA_PAGE_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "subtitle": {"type": "string"},
        "instructions": {"type": "string"},
        "blocks": {
            "type": "array",
            "minItems": 2,
            "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {
                    "heading": {"type": "string"},
                    "content": {"type": "string"},
                    "prompt": {"type": "string"},
                },
                "required": ["heading", "content", "prompt"],
            },
        },
    },
    "required": ["title", "subtitle", "instructions", "blocks"],
}

PLANIFICACION_USER_PROMPT = """Concepto principal: {concept}
Nivel educativo: {gradeLevel}
Asignatura: {subject}

Diseña una guía NEEP de 4 páginas con 7 actividades progresivas ancladas al concepto. Prioriza originalidad: esta versión no debe parecer un clon de guías anteriores.
En JSON, el objeto "levels" es obligatorio y debe traer exactamente estas claves en snake_case: act1_intro, act2_matching, act3_visual_selection, act4_word_copy, act5_tracing, act6_workshop_3d, act7_coloring (no uses otro nombre ni otro contenedor en su lugar).
- learningObjectives: 2–3 objetivos medibles y breves en español (redáctalos de forma nueva).
- oa: una línea curricular realista (asignatura + nivel + idea del concepto).
- neep: una línea sobre apoyo visual, táctil o multisensorial (concreta al tema).
- concept: debe ser "{concept}" (exacto).
- act1_intro: 3 ítems con nombres cortos en MAYÚSCULAS contextualizados (pueden ser partes, etapas, tipos, roles o piezas clave — lo que mejor encaje; no uses etiquetas genéricas repetibles).
- act2_matching: 3 pares left/right con lenguaje propio del tema; emojis distintos entre sí y no siempre los mismos de siempre.
- act3_visual_selection: exactamente 2 opciones; etiquetas label con nombres propios (no "Opción A/B" si puedes evitarlo); prompts en inglés con escenas distintas.
- act4_word_copy: phrase en MAYÚSCULAS, 3 a 7 palabras separadas por un espacio, original y memorizable (evita fórmulas gastadas como "{concept_upper} ES VIDA" salvo que sea la mejor opción para este tema).
- act5_tracing: 2 palabras distintas para trazar; al menos una ligada al concepto; emojis variados.
- act6_workshop_3d: 3 pasos de taller manipulativo coherente con UNA vía de material (plastilina, papel/recortes, reciclaje u otro simple); nombres de pasos creativos; color en inglés por paso: blue, red o yellow.
- act7_coloring: prompt en inglés para página para colorear: líneas gruesas, sin relleno sólido, sin texto, escena distinta a las otras actividades.
- visualTheme (obligatorio en JSON; en formato líneas usa V|…): elige un aspecto visual distinto por guía. preset: indigo | ocean | forest | sunset | lavender | slate | paper | berry (elige según clima del tema: agua→ocean, naturaleza→forest, historia→paper, etc.). density: comfortable | compact. pattern: dots | plain | lines. cardRadius: rounded | sharp. Opcional primaryHex/secondaryHex (#RRGGBB) solo si mejoran contraste en impresión.
- layoutVariant (obligatorio en JSON / M| en EDUGEN): el servidor te dirá el valor exacto en un bloque aparte; cópialo literal. Valores posibles: standard | compact | visual_heavy | spread (cambia la disposición en pantalla e impresión; no generes HTML)."""

# Fallback SDK legacy: NO incluir un JSON de ejemplo casi idéntico a la plantilla por defecto (el modelo lo copiaba literal).
LEGACY_PLANIFICACION_PROMPT = (
    PLANIFICACION_USER_PROMPT
    + """

Responde con un único objeto JSON válido (raíz = objeto), sin markdown, sin ```, sin texto antes ni después.
Claves obligatorias en la raíz: learningObjectives, oa, neep, concept, levels.
El objeto "levels" debe tener exactamente estas claves: act1_intro, act2_matching, act3_visual_selection, act4_word_copy, act5_tracing, act6_workshop_3d, act7_coloring.
Cumple los requisitos de cada actividad descritos arriba; inventa contenido nuevo y específico al tema (no rellenes con etiquetas genéricas de ejemplo)."""
)

EDUGEN_GUIDE_FORMAT_SPEC = """### Formato obligatorio (texto plano, NO JSON)
Pon solo el bloque entre las dos marcas siguientes (sin explicaciones fuera del bloque):

<<<EDUGEN_GUIA>>>
M|concept|{concept}
M|gradeLevel|{gradeLevel}
M|subject|{subject}
M|layoutVariant|{layout_variant}
O|primer objetivo medible en español
O|segundo objetivo medible en español
O|opcional: tercer objetivo
OA|una línea OA curricular realista
NEEP|una línea NEEP multisensorial concreta al tema

V|preset|ocean
V|density|comfortable
V|pattern|dots
V|cards|rounded
V|primaryHex|#0f766e
V|secondaryHex|#99f6e4

A1|T|título actividad 1 (original, en mayúsculas si encaja)
A1|D|descripción breve actividad 1
A1|I|NOMBRE_PARTE_1|||info breve en español|||prompt imagen en inglés
A1|I|NOMBRE_PARTE_2|||info breve|||prompt inglés
A1|I|NOMBRE_PARTE_3|||info breve|||prompt inglés

A2|T|título actividad 2
A2|D|descripción
A2|P|texto izquierda|||texto derecha|||emoji
A2|P|...|||...|||emoji
A2|P|...|||...|||emoji

A3|T|título actividad 3
A3|D|descripción
A3|G|instrucción para el niño (una línea)
A3|O|etiqueta opción 1|||prompt imagen inglés
A3|O|etiqueta opción 2|||prompt imagen inglés

A4|T|título actividad 4
A4|D|descripción
A4|F|FRASE EN MAYÚSCULAS PARA COPIAR TRES A SIETE PALABRAS

A5|T|título actividad 5
A5|D|descripción
A5|W|PALABRA1|||emoji
A5|W|PALABRA2|||emoji

A6|T|título actividad 6
A6|D|descripción
A6|S|1|||nombre paso|||qué hace el niño|||blue
A6|S|2|||nombre paso|||qué hace|||red
A6|S|3|||nombre paso|||qué hace|||yellow
(color solo: blue, red o yellow)

A7|T|título actividad 7
A7|D|descripción
A7|G|instrucción de colores para pintar
A7|P|prompt inglés: página para colorear, líneas gruesas, sin texto en la imagen
<<<EDUGEN_FIN>>>

Reglas: una línea = un registro. Dentro de una línea, los subcampos van separados por ||| (tres pipes). No uses la marca ||| dentro de los textos libres (usa comas o guiones).
Las líneas V| (tema visual) son obligatorias: elige un preset distinto cuando tenga sentido para el tema; primaryHex/secondaryHex son opcionales (#RRGGBB)."""


LEGACY_PLANIFICACION_PROMPT_MD = (
    PLANIFICACION_USER_PROMPT
    + "\n\n"
    + EDUGEN_GUIDE_FORMAT_SPEC
    + "\n\nGenera ahora la guía completa en ese formato de líneas. Sin JSON, sin bloques ```."
)


class GuideRequest(BaseModel):
    concept: str
    gradeLevel: str
    subject: str = "Ciencias Naturales"

class DriveExportRequest(BaseModel):
    content: dict
    filename: str = "guia-edugen.json"


class DriveImportRequest(BaseModel):
    fileId: str


class ExtraPageRequest(BaseModel):
    guide: dict
    userHint: str = ""


_VISUAL_PRESET_NAMES = frozenset(
    {"indigo", "ocean", "forest", "sunset", "lavender", "slate", "paper", "berry"}
)


def _sanitize_visual_theme(raw: Any) -> dict:
    """Tema visual por guía: lo aplica el cliente (CSS); aquí solo validamos."""
    base = {
        "preset": "indigo",
        "density": "comfortable",
        "pattern": "dots",
        "cardRadius": "rounded",
    }
    if not isinstance(raw, dict):
        return dict(base)
    src = {**base, **{k: v for k, v in raw.items() if isinstance(k, str)}}
    out = dict(base)
    p = str(src.get("preset", "indigo")).strip().lower()
    out["preset"] = p if p in _VISUAL_PRESET_NAMES else "indigo"
    d = str(src.get("density", "comfortable")).strip().lower()
    out["density"] = d if d in ("comfortable", "compact") else "comfortable"
    pat = str(src.get("pattern", "dots")).strip().lower()
    out["pattern"] = pat if pat in ("dots", "plain", "lines") else "dots"
    cr = str(src.get("cardRadius", "rounded")).strip().lower()
    out["cardRadius"] = cr if cr in ("rounded", "sharp") else "rounded"
    for hx_key in ("primaryHex", "secondaryHex"):
        v = src.get(hx_key)
        if isinstance(v, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", v.strip()):
            out[hx_key] = v.strip()
    return out


def _default_guide_payload(concept: str, grade_level: str, subject: str) -> dict:
    concept_upper = concept.upper()
    return {
        "learningObjectives": [f"Reconocer {concept}", f"Aplicar conceptos básicos de {concept}"],
        "oa": f"Asignatura: {subject} | OA: Comprender y aplicar contenidos de {concept}.",
        "neep": f"Identificar y reconocer {concept} mediante estímulos visuales y táctiles.",
        "concept": concept,
        "gradeLevel": grade_level,
        "subject": subject,
        "layoutVariant": "standard",
        "visualTheme": _sanitize_visual_theme({}),
        "levels": {
            "act1_intro": {
                "title": f"LAS PARTES DE {concept_upper}",
                "description": f"El/La {concept} es fundamental. Repasa sus partes principales:",
                "items": [
                    {"name": "PARTE 1", "info": "Descripción simple", "prompt": f"Educational illustration of {concept} part 1"},
                    {"name": "PARTE 2", "info": "Descripción simple", "prompt": f"Educational illustration of {concept} part 2"},
                    {"name": "PARTE 3", "info": "Descripción simple", "prompt": f"Educational illustration of {concept} part 3"},
                ],
            },
            "act2_matching": {
                "title": "UNIR CON SU FUNCIÓN",
                "description": "Une con una línea cada parte con el objeto o acción representativa.",
                "pairs": [
                    {"left": "CONCEPTO A", "right": "FUNCIÓN A", "emoji": "🧠"},
                    {"left": "CONCEPTO B", "right": "FUNCIÓN B", "emoji": "🛡️"},
                    {"left": "CONCEPTO C", "right": "FUNCIÓN C", "emoji": "🍮"},
                ],
            },
            "act3_visual_selection": {
                "title": "IDENTIFICAR EL ELEMENTO",
                "description": "Encierra en un círculo la opción correcta según se indica:",
                "instruction": "Marca la opción que muestra el elemento clave.",
                "options": [
                    {"label": "Opción A", "prompt": f"Wrong distractor educational drawing about {concept}"},
                    {"label": "Opción B", "prompt": f"Correct educational drawing about {concept}"},
                ],
            },
            "act4_word_copy": {
                "title": "COPIAR LA ORACIÓN",
                "description": "Copia las letras en las cajas de abajo para formar la frase:",
                "phrase": f"{concept_upper} ES VIDA",
            },
            "act5_tracing": {
                "title": "TRAZAR NOMBRES",
                "description": "Usa tu lápiz para trazar las palabras importantes:",
                "words": [
                    {"word": concept_upper, "emoji": "📘"},
                    {"word": "APRENDER", "emoji": "📖"},
                ],
            },
            "act6_workshop_3d": {
                "title": f"TALLER: MI {concept_upper} EN 3D",
                "description": "¡Vamos a construir! Sigue los pasos usando plasticina u otros materiales:",
                "steps": [
                    {"step": "1", "name": "LA BASE", "desc": "Haz una forma base con color azul.", "color": "blue"},
                    {"step": "2", "name": "EL CENTRO", "desc": "Agrega una bolita roja al centro.", "color": "red"},
                    {"step": "3", "name": "EL BORDE", "desc": "Rodea todo con un cordón amarillo.", "color": "yellow"},
                ],
            },
            "act7_coloring": {
                "title": "PINTAR EL MODELO",
                "description": "Pinta el dibujo siguiendo las instrucciones de colores:",
                "instruction": "Pinta de rojo el centro, de azul el borde y de amarillo el fondo.",
                "prompt": f"Black and white coloring page, bold outlines, large simple shapes, theme {concept}, no text, no gray fill",
            },
        },
        "extraPages": [],
    }


def _normalize_level_key_name(k: str) -> Optional[str]:
    if not isinstance(k, str):
        return None
    s = k.strip().lower().replace(" ", "_").replace("-", "_")
    if s in GUIDE_LEVEL_KEYS:
        return s
    alias = _LEVEL_KEY_ALIASES.get(s)
    if alias:
        return alias
    m_act = re.match(r"^actividad[_\s]?([1-7])$", s)
    if m_act:
        return GUIDE_LEVEL_KEYS[int(m_act.group(1)) - 1]
    m_en = re.match(r"^activity[_\s]?([1-7])$", s)
    if m_en:
        return GUIDE_LEVEL_KEYS[int(m_en.group(1)) - 1]
    return None


def _normalize_level_aliases(d: dict) -> dict:
    out: dict[str, dict] = {}
    for key, v in d.items():
        if not isinstance(key, str) or not isinstance(v, dict):
            continue
        nk = _normalize_level_key_name(key)
        if nk:
            out[nk] = v
    return out


def _coerce_levels_to_act_dict(raw_levels: Any) -> dict:
    """Acepta levels como objeto, lista ordenada de 7 actividades, JSON string o contenedor activities."""
    if raw_levels is None:
        return {}
    if isinstance(raw_levels, str):
        t = raw_levels.strip()
        if not t:
            return {}
        try:
            raw_levels = json.loads(t)
        except json.JSONDecodeError:
            return {}
    if isinstance(raw_levels, list):
        out: dict[str, dict] = {}
        for i, key in enumerate(GUIDE_LEVEL_KEYS):
            if i < len(raw_levels) and isinstance(raw_levels[i], dict):
                out[key] = raw_levels[i]
        return out
    if not isinstance(raw_levels, dict):
        return {}
    keys_norm = [str(k).strip() for k in raw_levels.keys()]
    if keys_norm and all(k.isdigit() for k in keys_norm):
        ordered = [raw_levels[k] for k in sorted(raw_levels.keys(), key=lambda x: int(str(x).strip()))]
        out_num: dict[str, dict] = {}
        for i, key in enumerate(GUIDE_LEVEL_KEYS):
            if i < len(ordered) and isinstance(ordered[i], dict):
                out_num[key] = ordered[i]
        if out_num:
            return out_num
    direct = _normalize_level_aliases(raw_levels)
    if direct:
        return direct
    inner = raw_levels.get("activities")
    if isinstance(inner, list):
        return _coerce_levels_to_act_dict(inner)
    for _k, v in raw_levels.items():
        if isinstance(v, dict):
            cand = _normalize_level_aliases(v)
            if cand:
                return cand
    return {}


def _coerce_llm_root_dict(parsed: Any, max_depth: int = 6) -> dict:
    """La API a veces devuelve lista, string JSON anidado u objeto vacío; evita descartar la respuesta."""
    cur: Any = parsed
    for _ in range(max_depth):
        if isinstance(cur, dict):
            return cur
        if isinstance(cur, str):
            t = cur.strip()
            if not t:
                return {}
            try:
                cur = json.loads(t)
                continue
            except json.JSONDecodeError:
                return {}
        if isinstance(cur, list):
            chosen: Optional[dict] = None
            for el in cur:
                if not isinstance(el, dict):
                    continue
                if isinstance(el.get("levels"), (dict, list)):
                    return el
                if any(isinstance(x, str) and x.startswith("act") for x in el.keys()):
                    return el
                if chosen is None:
                    chosen = el
            return dict(chosen) if chosen else {}
        return {}
    return {}


def _levels_value_useful(v: Any) -> bool:
    if v is None or v == "":
        return False
    if isinstance(v, dict) and v:
        return True
    if isinstance(v, list) and v:
        return True
    return isinstance(v, str) and bool(v.strip())


def _canonicalize_root_levels_key(d: dict) -> None:
    """Algunos modelos devuelven 'Levels' / 'activities' en vez de 'levels' → sin esto se cae a la plantilla fija."""
    if not isinstance(d, dict) or _levels_value_useful(d.get("levels")):
        return
    for alt in ("Levels", "LEVELS", "Niveles", "niveles", "activities", "Activities", "ACTIVITIES"):
        v = d.get(alt)
        if _levels_value_useful(v):
            d["levels"] = v
            if alt in d:
                del d[alt]
            return


def _unwrap_guide_payload(raw: Optional[dict]) -> dict:
    """Algunos modelos envuelven la guía en una clave (guide, data, …) o devuelven levels vacío."""
    if not isinstance(raw, dict):
        return {}
    work = dict(raw)
    _canonicalize_root_levels_key(work)
    levels = work.get("levels")
    if isinstance(levels, dict) and any(
        isinstance(k, str) and k.strip().lower().replace(" ", "_").startswith("act")
        for k in levels.keys()
    ):
        return work
    if isinstance(levels, list) and levels:
        return work
    for key in ("guide", "guia", "response", "data", "output", "result", "payload"):
        inner = work.get(key)
        if not isinstance(inner, dict):
            continue
        inner_work = dict(inner)
        _canonicalize_root_levels_key(inner_work)
        il = inner_work.get("levels")
        if isinstance(il, dict) or isinstance(il, list):
            out = dict(work)
            out.update(inner_work)
            out["levels"] = il
            _canonicalize_root_levels_key(out)
            return out
    if len(work) == 1:
        sole = next(iter(work.values()))
        if isinstance(sole, dict):
            sole_work = dict(sole)
            _canonicalize_root_levels_key(sole_work)
            sl = sole_work.get("levels")
            if isinstance(sl, dict) or isinstance(sl, list):
                return sole_work
    return work


def _coerce_list_field(val: Any, default_list: list) -> list:
    """El modelo a veces devuelve un solo objeto en lugar de lista; normalizamos sin tirar al default entero."""
    if isinstance(val, list):
        return val if val else list(default_list)
    if isinstance(val, dict) and val:
        return [val]
    return list(default_list)


def _normalize_generated_guide(
    raw: Any,
    concept: str,
    grade_level: str,
    subject: str,
    forced_layout_variant: Optional[str] = None,
    diag_out: Optional[dict] = None,
) -> dict:
    raw_dict = _coerce_llm_root_dict(raw)
    raw_dict = _unwrap_guide_payload(raw_dict)
    _canonicalize_root_levels_key(raw_dict)
    orig_levels = raw_dict.get("levels")
    coerced_levels = _coerce_levels_to_act_dict(orig_levels)
    if not coerced_levels and orig_levels not in (None, {}, []):
        sample = orig_levels if isinstance(orig_levels, dict) else str(orig_levels)[:200]
        print(
            "WARN guía: 'levels' no se pudo mapear a act1_intro…act7; tipo=",
            type(orig_levels).__name__,
            "claves raíz=",
            list(raw_dict.keys()),
            "muestra=",
            sample,
        )
    raw_dict["levels"] = coerced_levels
    base = _default_guide_payload(concept, grade_level, subject)
    merged = dict(base)
    merged.update({k: v for k, v in (raw_dict or {}).items() if k != "levels"})
    merged["concept"] = merged.get("concept") or concept
    merged["gradeLevel"] = merged.get("gradeLevel") or grade_level
    merged["subject"] = merged.get("subject") or subject
    lv_raw = forced_layout_variant if forced_layout_variant else (merged.get("layoutVariant") or "standard")
    lv = (lv_raw.strip().lower() if isinstance(lv_raw, str) else "standard") or "standard"
    merged["layoutVariant"] = lv if lv in GUIDE_LAYOUT_VARIANTS_SET else "standard"
    # Importante: antes se ignoraba raw["levels"] al excluir "levels" del update → siempre plantilla fija.
    merged["levels"] = dict(base["levels"])
    raw_levels = (raw_dict or {}).get("levels")
    if isinstance(raw_levels, dict):
        for lk, lv_act in raw_levels.items():
            if lk in merged["levels"] and isinstance(lv_act, dict):
                merged["levels"][lk] = lv_act

    for level_key, level_defaults in base["levels"].items():
        incoming_level = merged["levels"].get(level_key, {})
        if not isinstance(incoming_level, dict):
            incoming_level = {}
        level_merged = dict(level_defaults)
        level_merged.update(incoming_level)

        # Listas: coerción dict→[dict] y solo entonces default si sigue vacío o inválido.
        if level_key == "act1_intro":
            level_merged["items"] = _coerce_list_field(level_merged.get("items"), level_defaults["items"])
        if level_key == "act2_matching":
            level_merged["pairs"] = _coerce_list_field(level_merged.get("pairs"), level_defaults["pairs"])
        if level_key == "act3_visual_selection":
            level_merged["options"] = _coerce_list_field(level_merged.get("options"), level_defaults["options"])
        if level_key == "act5_tracing":
            level_merged["words"] = _coerce_list_field(level_merged.get("words"), level_defaults["words"])
        if level_key == "act6_workshop_3d":
            level_merged["steps"] = _coerce_list_field(level_merged.get("steps"), level_defaults["steps"])
        if level_key == "act7_coloring":
            if not (level_merged.get("prompt") or "").strip():
                level_merged["prompt"] = level_defaults.get("prompt", "")
        merged["levels"][level_key] = level_merged

    if not isinstance(merged.get("extraPages"), list):
        merged["extraPages"] = []

    merged["visualTheme"] = _sanitize_visual_theme(
        merged.get("visualTheme") if isinstance(merged.get("visualTheme"), dict) else {}
    )

    if diag_out is not None:
        diag_out["had_llm_levels"] = bool(coerced_levels)
        diag_out["coerced_keys"] = list(coerced_levels.keys()) if isinstance(coerced_levels, dict) else []
        if isinstance(orig_levels, dict):
            diag_out["orig_level_keys"] = [str(k) for k in list(orig_levels.keys())[:14]]
        else:
            diag_out["orig_level_keys"] = []

    return merged


def _default_extra_page(concept: str, grade_level: str) -> dict:
    return {
        "title": f"ACTIVIDAD EXTRA: {concept.upper()}",
        "subtitle": f"Refuerzo para {grade_level}",
        "instructions": "Desarrolla esta actividad con apoyo visual y explicación breve.",
        "blocks": [
            {
                "heading": "OBSERVA Y DESCRIBE",
                "content": f"Observa una imagen de {concept} y describe 3 elementos importantes.",
                "prompt": f"Educational illustration about {concept}, clear and simple for children",
            },
            {
                "heading": "APLICA LO APRENDIDO",
                "content": f"Escribe una oración con el concepto {concept} y un ejemplo práctico.",
                "prompt": f"Classroom scene showing students learning about {concept}",
            },
        ],
    }


def _build_guide_uniqueness_directives() -> str:
    """Directivas distintas en cada POST para empujar variedad real sin cambiar el JSON schema."""
    session_id = secrets.token_hex(4)
    narrative = random.choice(
        [
            "Misión breve en equipo: el grupo resuelve un desafío concreto relacionado al concepto.",
            "Diario de explorador: el estudiante “registra” lo que descubre con dibujos y palabras.",
            "Taller de inventos sencillos: se propone crear algo pequeño ligado al tema.",
            "Día de campo o patio: se conecta el concepto con observación al aire libre o ventana.",
            "Juego de roles suave (guía / compañero / observador) sin sobrecargar instrucciones.",
            "Historia corta con 3 momentos: inicio, conflicto sencillo y solución vinculada al concepto.",
            "Equipo de científicos niños: hipótesis sencilla y comprobación guiada.",
            "Mercado o feria escolar: cada ítem de la actividad 1 es un “puesto” con idea distinta.",
            "Viaje en metro/mapas: el concepto se explica como si recorrieras estaciones de ideas.",
            "Cocina o merienda segura: metáfora ligada al tema sin usar fuego ni riesgos.",
        ]
    )
    emphasis = random.choice(
        [
            "Prioriza vocabulario nuevo con apoyo visual y una acción con las manos.",
            "Prioriza comparar y clasificar (¿igual o distinto?) con ejemplos del entorno.",
            "Prioriza secuencia temporal (primero / luego / al final) si encaja con el concepto.",
            "Prioriza causa y efecto en una sola frase clara por actividad clave.",
            "Prioriza emoción y logro pequeño celebrable al cerrar la guía.",
            "Prioriza rutina paso a paso con pictogramas mentales (1-2-3).",
            "Prioriza conexión con familia o comunidad de forma breve y respetuosa.",
        ]
    )
    act1_angle = random.choice(
        [
            "Actividad 1: enfócate en partes o piezas con nombres propios al tema.",
            "Actividad 1: enfócate en funciones o qué hace cada elemento.",
            "Actividad 1: enfócate en etapas o fases del concepto.",
            "Actividad 1: enfócate en tipos o variedades dentro del concepto.",
            "Actividad 1: enfócate en un “equipo” de elementos que trabajan juntos.",
        ]
    )
    act2_spin = random.choice(
        [
            "Actividad 2: los pares pueden ser objeto–uso, nombre–ejemplo o situación–solución.",
            "Actividad 2: incluye al menos un par sorprendente pero correcto para el nivel.",
            "Actividad 2: usa lenguaje cotidiano en un par y más técnico en otro (sin intimidar).",
        ]
    )
    act4_spin = random.choice(
        [
            "Actividad 4: frase tipo lema, pregunta retórica corta o deseo colectivo (siempre MAYÚSCULAS y 3–7 palabras).",
            "Actividad 4: frase que nombre una acción concreta que el estudiante puede hacer hoy.",
            "Actividad 4: frase que conecte el concepto con cuidado o respeto (sin clichés repetidos).",
        ]
    )
    act6_spin = random.choice(
        [
            "Actividad 6: material principal plastilina o masa moldeable.",
            "Actividad 6: material principal papel, tijera segura y pegamento (pasos sin riesgo).",
            "Actividad 6: material principal objetos reciclados limpios y seguros.",
            "Actividad 6: material principal armado con fichas o bloques si encaja con el concepto.",
        ]
    )
    image_spin = random.choice(
        [
            "Cada prompt de imagen debe mostrar escenas, ángulos o personajes distintos (no 3 variantes del mismo dibujo).",
            "Incluye al menos una imagen “de contexto” y otra “de detalle” del concepto.",
            "Evita fondos idénticos: alterna interior/exterior o primer plano/lejano cuando tenga sentido.",
        ]
    )
    return f"""### Pedido creativo #{session_id} (obligatorio)
- {narrative}
- {emphasis}
- {act1_angle}
- {act2_spin}
- {act4_spin}
- {act6_spin}
- {image_spin}
- Los títulos (title) de cada actividad deben sonar a material nuevo, no a encabezados de plantilla."""


def _guide_request_nonce_line() -> str:
    """Fuerza entropía en el prompt para evitar respuestas idénticas entre solicitudes."""
    return (
        f"\n\n[Variación obligatoria — no copies guías anteriores] "
        f"id={secrets.token_hex(8)} t={time.time_ns()}"
    )


def _build_extra_page_uniqueness_directives() -> str:
    rid = secrets.token_hex(3)
    flavor = random.choice(
        [
            "Formato: mini-proyecto de 2 pasos con cierre creativo.",
            "Formato: rúbrica sencilla en lenguaje niño (sin tabla compleja).",
            "Formato: juego de pistas breves con una sola imagen fuerte por bloque.",
            "Formato: comparación visual A vs B con pregunta guía.",
            "Formato: “retos del día” con vocabulario del concepto.",
            "Formato: conexión con hogar o patio en un bloque y escuela en el otro.",
        ]
    )
    return f"""### Variación hoja extra #{rid}
- {flavor}
- Títulos y bloques distintos a guías típicas; prompts de imagen en inglés únicos y concretos."""


# Modelos que suelen responder 404 en generativelanguage v1beta con claves AI Studio (abril 2026).
_GEMINI_TEXT_MODELS_SKIP = frozenset(
    {
        "gemini-1.5-pro",
        "gemini-1.5-flash",
        "gemini-1.5-flash-8b",
        "gemini-pro",
    }
)


def _gemini_text_models() -> list[str]:
    raw = os.getenv("GEMINI_TEXT_MODELS", _DEFAULT_GEMINI_TEXT_MODELS)
    seen: set[str] = set()
    out: list[str] = []
    for part in str(raw).split(","):
        m = part.strip()
        if not m or m in seen:
            continue
        if m in _GEMINI_TEXT_MODELS_SKIP:
            print(
                f"WARN: GEMINI_TEXT_MODELS omite '{m}' (no disponible o 404 en v1beta). "
                f"Sustituye por gemini-2.5-flash o gemini-2.0-flash en backend/.env."
            )
            continue
        seen.add(m)
        out.append(m)
    if not out:
        return [x.strip() for x in _DEFAULT_GEMINI_TEXT_MODELS.split(",") if x.strip()]
    return out


def _parse_json_object_from_llm_text(text: str) -> dict:
    t = (text or "").strip()
    if "```json" in t:
        t = t.split("```json")[1].split("```")[0]
    elif "```" in t:
        t = t.split("```")[1].split("```")[0]
    parsed: Any = json.loads(t.strip())
    depth = 0
    while isinstance(parsed, str) and depth < 4:
        parsed = json.loads(parsed.strip())
        depth += 1
    return _coerce_llm_root_dict(parsed, max_depth=3)


def _apply_gemini_thinking_if_gemini3(cfg: dict, model: str) -> None:
    if not GEMINI_THINKING_LEVEL:
        return
    m = model.lower()
    if not m.startswith("gemini-3"):
        return
    cfg["thinkingConfig"] = {"thinkingLevel": GEMINI_THINKING_LEVEL}


async def _openai_rest_generate_json(
    user_text: str,
    system_instruction: Optional[str] = None,
    temperature: float = 1.0,
    top_p: Optional[float] = None,
) -> dict:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY no configurado")
    url = f"{OPENAI_API_BASE}/chat/completions"
    messages: list[dict] = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": user_text})
    body: dict = {
        "model": OPENAI_GUIDE_MODEL,
        "messages": messages,
        "temperature": max(0.0, min(2.0, float(temperature))),
        "response_format": {"type": "json_object"},
    }
    if top_p is not None:
        body["top_p"] = top_p
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }
    timeout = httpx.Timeout(
        connect=15.0,
        read=OPENAI_REST_READ_TIMEOUT,
        write=30.0,
        pool=10.0,
    )
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            r = await client.post(url, headers=headers, json=body)
        except httpx.TimeoutException as exc:
            raise RuntimeError(f"OpenAI: tiempo agotado ({OPENAI_REST_READ_TIMEOUT}s)") from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"OpenAI: error de red ({exc})") from exc
    if r.status_code != 200:
        raise RuntimeError(f"OpenAI HTTP {r.status_code}: {r.text[:500]}")
    data = r.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("OpenAI sin choices")
    content = (choices[0].get("message") or {}).get("content") or ""
    if not content.strip():
        raise RuntimeError("OpenAI respuesta vacía")
    try:
        return _parse_json_object_from_llm_text(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"OpenAI JSON inválido: {exc}") from exc


async def _gemini_rest_generate_json(
    user_text: str,
    response_schema: Optional[dict],
    system_instruction: Optional[str] = None,
    temperature: float = 0.95,
    top_p: Optional[float] = 0.95,
) -> dict:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY no configurado")

    url_base = "https://generativelanguage.googleapis.com/v1beta/models"
    base_contents = {"contents": [{"role": "user", "parts": [{"text": user_text}]}]}
    if system_instruction:
        base_contents["systemInstruction"] = {"parts": [{"text": system_instruction}]}

    schema_attempts = [True, False] if response_schema is not None else [False]
    last_detail = ""
    timeout = httpx.Timeout(
        connect=GEMINI_REST_CONNECT_TIMEOUT,
        read=GEMINI_REST_READ_TIMEOUT,
        write=30.0,
        pool=10.0,
    )
    async with httpx.AsyncClient(timeout=timeout) as client:
        for model in _gemini_text_models():
            for with_schema in schema_attempts:
                cfg: dict = {
                    "temperature": temperature,
                    "responseMimeType": "application/json",
                    "maxOutputTokens": GEMINI_REST_MAX_OUTPUT_TOKENS,
                }
                if top_p is not None:
                    cfg["topP"] = top_p
                if with_schema and response_schema is not None:
                    cfg["responseJsonSchema"] = response_schema
                _apply_gemini_thinking_if_gemini3(cfg, model)
                attempt = {**base_contents, "generationConfig": cfg}
                try:
                    r = await client.post(
                        f"{url_base}/{model}:generateContent",
                        params={"key": GEMINI_API_KEY},
                        json=attempt,
                    )
                except httpx.TimeoutException:
                    last_detail = f"{model}: tiempo agotado ({GEMINI_REST_READ_TIMEOUT}s)"
                    continue
                except httpx.RequestError as req_err:
                    last_detail = f"{model}: red ({req_err})"
                    continue
                if r.status_code == 404:
                    last_detail = f"{model}: no disponible (404)"
                    break
                if r.status_code != 200:
                    if gemini_http_usage_blocked(r.status_code, r.text):
                        raise GeminiUsageBlockedError(
                            "Gemini sin cuota o facturación (p. ej. HTTP 429). "
                            "Recarga en https://aistudio.google.com o configura OPENAI_API_KEY en backend/.env."
                        )
                    last_detail = f"{model}: HTTP {r.status_code} {r.text[:480]}"
                    continue
                data = r.json()
                feedback = data.get("promptFeedback")
                if feedback and feedback.get("blockReason"):
                    last_detail = f"{model}: bloqueado {feedback.get('blockReason')}"
                    continue
                candidates = data.get("candidates") or []
                if not candidates:
                    last_detail = f"{model}: sin candidates"
                    continue
                cand = candidates[0]
                reason = cand.get("finishReason", "")
                if reason and reason not in ("STOP", "MAX_TOKENS"):
                    last_detail = f"{model}: finishReason={reason}"
                    continue
                parts = (cand.get("content") or {}).get("parts") or []
                text = "".join(
                    p.get("text", "") for p in parts if isinstance(p, dict)
                )
                if not text.strip():
                    last_detail = f"{model}: texto vacío"
                    continue
                try:
                    parsed = json.loads(text)
                    depth = 0
                    while isinstance(parsed, str) and depth < 4:
                        parsed = json.loads(parsed.strip())
                        depth += 1
                    return parsed
                except json.JSONDecodeError as exc:
                    last_detail = f"{model}: JSON inválido ({exc})"
                    continue
    raise RuntimeError(last_detail or "Gemini REST no devolvió JSON válido")


async def _gemini_rest_generate_plaintext(
    user_text: str,
    system_instruction: Optional[str] = None,
    temperature: float = 0.95,
    top_p: Optional[float] = 0.95,
) -> str:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY no configurado")
    url_base = "https://generativelanguage.googleapis.com/v1beta/models"
    base_contents = {"contents": [{"role": "user", "parts": [{"text": user_text}]}]}
    if system_instruction:
        base_contents["systemInstruction"] = {"parts": [{"text": system_instruction}]}
    last_detail = ""
    timeout = httpx.Timeout(
        connect=GEMINI_REST_CONNECT_TIMEOUT,
        read=GEMINI_REST_READ_TIMEOUT,
        write=30.0,
        pool=10.0,
    )
    async with httpx.AsyncClient(timeout=timeout) as client:
        for model in _gemini_text_models():
            cfg: dict = {
                "temperature": temperature,
                "maxOutputTokens": GEMINI_REST_MAX_OUTPUT_TOKENS,
            }
            if top_p is not None:
                cfg["topP"] = top_p
            _apply_gemini_thinking_if_gemini3(cfg, model)
            attempt = {**base_contents, "generationConfig": cfg}
            try:
                r = await client.post(
                    f"{url_base}/{model}:generateContent",
                    params={"key": GEMINI_API_KEY},
                    json=attempt,
                )
            except httpx.TimeoutException:
                last_detail = f"{model}: texto plano tiempo agotado"
                continue
            except httpx.RequestError as req_err:
                last_detail = f"{model}: texto plano red ({req_err})"
                continue
            if r.status_code != 200:
                if gemini_http_usage_blocked(r.status_code, r.text):
                    raise GeminiUsageBlockedError(
                        "Gemini sin cuota o facturación (p. ej. HTTP 429). "
                        "Recarga en https://aistudio.google.com o configura OPENAI_API_KEY en backend/.env."
                    )
                last_detail = f"{model}: texto plano HTTP {r.status_code}"
                continue
            data = r.json()
            candidates = data.get("candidates") or []
            if not candidates:
                last_detail = f"{model}: sin candidates (texto)"
                continue
            cand = candidates[0]
            reason = cand.get("finishReason", "")
            if reason and reason not in ("STOP", "MAX_TOKENS"):
                last_detail = f"{model}: texto finishReason={reason}"
                continue
            parts = (cand.get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
            if text.strip():
                return text
            last_detail = f"{model}: texto vacío"
    raise RuntimeError(last_detail or "Gemini REST no devolvió texto")


async def _openai_rest_generate_plaintext(
    user_text: str,
    system_instruction: Optional[str] = None,
    temperature: float = 1.0,
    top_p: Optional[float] = None,
) -> str:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY no configurado")
    url = f"{OPENAI_API_BASE}/chat/completions"
    messages: list[dict] = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": user_text})
    body: dict = {
        "model": OPENAI_GUIDE_MODEL,
        "messages": messages,
        "temperature": max(0.0, min(2.0, float(temperature))),
    }
    if top_p is not None:
        body["top_p"] = top_p
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }
    timeout = httpx.Timeout(connect=15.0, read=OPENAI_REST_READ_TIMEOUT, write=30.0, pool=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            r = await client.post(url, headers=headers, json=body)
        except httpx.TimeoutException as exc:
            raise RuntimeError(f"OpenAI texto: tiempo agotado") from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"OpenAI texto: red ({exc})") from exc
    if r.status_code != 200:
        raise RuntimeError(f"OpenAI texto HTTP {r.status_code}: {r.text[:500]}")
    data = r.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("OpenAI texto sin choices")
    content = (choices[0].get("message") or {}).get("content") or ""
    if not content.strip():
        raise RuntimeError("OpenAI texto vacío")
    return content


def _strip_outer_md_fence(text: str) -> str:
    s = (text or "").strip()
    if not s.startswith("```"):
        return s
    lines = s.split("\n")
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _extract_edugen_block(raw: str) -> str:
    t = _strip_outer_md_fence(raw)
    m0 = re.search(r"<<<EDUGEN_GUIA>>>", t, flags=re.IGNORECASE)
    if m0:
        t = t[m0.end() :]
    m1 = re.search(r"<<<EDUGEN_FIN>>>", t, flags=re.IGNORECASE)
    if m1:
        t = t[: m1.start()]
    return t.strip()


def _split_triple(payload: str) -> list[str]:
    p = (payload or "").strip()
    if "|||" in p:
        return [x.strip() for x in p.split("|||")]
    parts = [x.strip() for x in p.split("||")]
    if len(parts) >= 3:
        return parts[:3]
    if len(parts) == 2:
        return parts + [""]
    return parts


def _parse_edugen_line_guide(raw_text: str) -> Optional[dict]:
    """Convierte el bloque de líneas EDUGEN al dict que entiende _normalize_generated_guide."""
    block = _extract_edugen_block(raw_text)
    if not block:
        return None
    meta: dict[str, str] = {}
    objectives: list[str] = []
    oa_txt, neep_txt = "", ""

    a1: dict[str, Any] = {"title": "", "description": "", "items": []}
    a2: dict[str, Any] = {"title": "", "description": "", "pairs": []}
    a3: dict[str, Any] = {"title": "", "description": "", "instruction": "", "options": []}
    a4: dict[str, Any] = {"title": "", "description": "", "phrase": ""}
    a5: dict[str, Any] = {"title": "", "description": "", "words": []}
    a6: dict[str, Any] = {"title": "", "description": "", "steps": []}
    a7: dict[str, Any] = {"title": "", "description": "", "instruction": "", "prompt": ""}
    visual: dict[str, Any] = {}

    buckets = {
        "1": a1,
        "2": a2,
        "3": a3,
        "4": a4,
        "5": a5,
        "6": a6,
        "7": a7,
    }

    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m_m = re.match(r"^(?i)M\s*\|\s*([^|]+)\s*\|\s*(.*)$", line)
        if m_m:
            meta[m_m.group(1).strip()] = m_m.group(2).strip()
            continue
        m_o = re.match(r"^(?i)O\s*\|\s*(.*)$", line)
        if m_o:
            objectives.append(m_o.group(1).strip())
            continue
        m_oa = re.match(r"^(?i)OA\s*\|\s*(.*)$", line)
        if m_oa:
            oa_txt = m_oa.group(1).strip()
            continue
        m_ne = re.match(r"^(?i)NEEP\s*\|\s*(.*)$", line)
        if m_ne:
            neep_txt = m_ne.group(1).strip()
            continue
        m_v = re.match(r"^(?i)V\s*\|\s*([^|]+)\s*\|\s*(.*)$", line)
        if m_v:
            vk = m_v.group(1).strip().lower().replace(" ", "")
            vv = m_v.group(2).strip()
            vmap = {
                "preset": "preset",
                "density": "density",
                "pattern": "pattern",
                "cards": "cardRadius",
                "cardradius": "cardRadius",
                "primaryhex": "primaryHex",
                "secondaryhex": "secondaryHex",
                "accenthex": "primaryHex",
            }
            ck = vmap.get(vk)
            if ck:
                visual[ck] = vv
            continue
        m_act = re.match(r"^(?i)A([1-7])\s*\|\s*([A-Z])\s*\|\s*(.*)$", line)
        if not m_act:
            continue
        act, kind, payload = m_act.group(1), m_act.group(2).upper(), m_act.group(3).strip()
        b = buckets[act]
        if kind == "T":
            b["title"] = payload
        elif kind == "D":
            b["description"] = payload
        elif act == "1" and kind == "I":
            trip = _split_triple(payload)
            if len(trip) >= 3:
                b["items"].append({"name": trip[0], "info": trip[1], "prompt": trip[2]})
        elif act == "2" and kind == "P":
            trip = _split_triple(payload)
            if len(trip) >= 3:
                b["pairs"].append({"left": trip[0], "right": trip[1], "emoji": trip[2]})
        elif act == "3" and kind == "G":
            b["instruction"] = payload
        elif act == "3" and kind == "O":
            trip = _split_triple(payload)
            if len(trip) >= 2:
                b["options"].append({"label": trip[0], "prompt": trip[1]})
        elif act == "4" and kind == "F":
            b["phrase"] = payload
        elif act == "5" and kind == "W":
            trip = _split_triple(payload)
            if len(trip) >= 2:
                b["words"].append({"word": trip[0], "emoji": trip[1]})
        elif act == "6" and kind == "S":
            trip = _split_triple(payload)
            if len(trip) >= 4:
                b["steps"].append(
                    {"step": trip[0], "name": trip[1], "desc": trip[2], "color": trip[3].lower()}
                )
        elif act == "7" and kind == "G":
            b["instruction"] = payload
        elif act == "7" and kind == "P":
            b["prompt"] = payload

    if len(a1["items"]) < 3 or len(a2["pairs"]) < 3 or len(a3["options"]) < 2:
        return None
    if len(a5["words"]) < 2 or len(a6["steps"]) < 3:
        return None
    if not (a4.get("phrase") or "").strip() or not (a7.get("prompt") or "").strip():
        return None

    concept = meta.get("concept") or ""
    if len(objectives) < 2:
        cx = concept or "el tema"
        objectives = [
            f"Reconocer ideas clave sobre {cx}",
            f"Relacionar {cx} con ejemplos sencillos del entorno",
        ]

    return {
        "learningObjectives": objectives[:4],
        "oa": oa_txt or meta.get("oa", ""),
        "neep": neep_txt or meta.get("neep", ""),
        "concept": concept,
        "gradeLevel": meta.get("gradeLevel", ""),
        "subject": meta.get("subject", ""),
        "layoutVariant": meta.get("layoutVariant", "standard"),
        "visualTheme": _sanitize_visual_theme(visual),
        "levels": {
            "act1_intro": {"title": a1["title"], "description": a1["description"], "items": a1["items"]},
            "act2_matching": {"title": a2["title"], "description": a2["description"], "pairs": a2["pairs"]},
            "act3_visual_selection": {
                "title": a3["title"],
                "description": a3["description"],
                "instruction": a3["instruction"],
                "options": a3["options"],
            },
            "act4_word_copy": {"title": a4["title"], "description": a4["description"], "phrase": a4["phrase"]},
            "act5_tracing": {"title": a5["title"], "description": a5["description"], "words": a5["words"]},
            "act6_workshop_3d": {"title": a6["title"], "description": a6["description"], "steps": a6["steps"]},
            "act7_coloring": {
                "title": a7["title"],
                "description": a7["description"],
                "instruction": a7["instruction"],
                "prompt": a7["prompt"],
            },
        },
    }


MAX_IMAGE_PROMPT_CHARS = 900


def _sanitize_image_prompt(prompt: str) -> str:
    p = (prompt or "").strip()
    if len(p) < 2:
        p = "simple educational illustration for children, one clear subject"
    if len(p) > MAX_IMAGE_PROMPT_CHARS:
        p = p[:MAX_IMAGE_PROMPT_CHARS].rsplit(" ", 1)[0] + "..."
    return p


def _pollinations_image_url(prompt: str, seed: str = "") -> str:
    safe_prompt = f"{_sanitize_image_prompt(prompt)}, {IMAGE_STYLE}"
    seed_value = str(seed).strip() or str(int(datetime.now(timezone.utc).timestamp()))
    return f"https://image.pollinations.ai/prompt/{urllib.parse.quote(safe_prompt)}?seed={urllib.parse.quote(seed_value)}&width=512&height=512&nologo=true"


def _vertex_credentials():
    scopes = ["https://www.googleapis.com/auth/cloud-platform"]
    if VERTEX_SERVICE_ACCOUNT_JSON:
        info = json.loads(VERTEX_SERVICE_ACCOUNT_JSON)
        return service_account.Credentials.from_service_account_info(info, scopes=scopes)
    path = VERTEX_SERVICE_ACCOUNT_PATH or os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if path and os.path.isfile(path):
        return service_account.Credentials.from_service_account_file(path, scopes=scopes)
    credentials, _ = google_auth_default(scopes=scopes)
    return credentials


async def _fetch_pollinations_image_bytes(prompt: str, seed: str) -> tuple[bytes, str]:
    url = _pollinations_image_url(prompt, seed)
    async with httpx.AsyncClient(timeout=120.0, follow_redirects=True) as client:
        response = await client.get(
            url,
            headers={"User-Agent": "EduGen/1.0 (image proxy)"},
        )
    if response.status_code != 200:
        raise RuntimeError(f"Pollinations HTTP {response.status_code}: {response.text[:200]}")
    body = response.content
    if not body or len(body) < 100:
        raise RuntimeError("Pollinations devolvió respuesta vacía o inválida")
    ctype = response.headers.get("content-type", "").split(";")[0].strip() or "image/png"
    if "image" not in ctype:
        ctype = "image/png"
    return body, ctype


def _imagen_model_fallback_order() -> list[str]:
    preferred = VERTEX_IMAGE_MODEL or "imagen-3.0-generate-002"
    fallbacks = [
        "imagen-3.0-generate-002",
        "imagen-3.0-generate-001",
        "imagen-3.0-fast-generate-001",
    ]
    order: list[str] = []
    for m in [preferred] + fallbacks:
        if m and m not in order:
            order.append(m)
    return order


def _extract_imagen_from_prediction(candidate: Any) -> Optional[tuple[bytes, str]]:
    """Soporta predictions planas o anidadas (images[], image{}, etc.)."""
    if not isinstance(candidate, dict):
        return None
    if candidate.get("raiFilteredReason"):
        return None
    b64 = candidate.get("bytesBase64Encoded")
    if b64:
        try:
            return base64.b64decode(b64), (candidate.get("mimeType") or "image/png").split(";")[0].strip()
        except Exception:
            return None
    nested = candidate.get("image")
    if isinstance(nested, dict):
        got = _extract_imagen_from_prediction(nested)
        if got:
            return got
    images = candidate.get("images")
    if isinstance(images, list):
        for im in images:
            got = _extract_imagen_from_prediction(im)
            if got:
                return got
    return None


def _imagen_bytes_from_predict_body(data: dict) -> Optional[tuple[bytes, str]]:
    preds = data.get("predictions") or []
    for p in preds:
        got = _extract_imagen_from_prediction(p)
        if got:
            return got
    return None


async def _generate_vertex_image_bytes(prompt: str) -> tuple[bytes, str]:
    if not VERTEX_PROJECT_ID:
        raise RuntimeError("VERTEX_PROJECT_ID no configurado")

    try:
        credentials = _vertex_credentials()
    except Exception as exc:
        raise RuntimeError(
            "No hay credenciales de Google Cloud para Vertex. "
            "Configura VERTEX_SERVICE_ACCOUNT_PATH (JSON de cuenta de servicio) "
            "o ejecuta: gcloud auth application-default login"
        ) from exc

    credentials.refresh(google_requests.Request())
    headers = {
        "Authorization": f"Bearer {credentials.token}",
        "Content-Type": "application/json",
    }
    payload_full = {
        "instances": [{"prompt": prompt}],
        "parameters": {
            "sampleCount": 1,
            "aspectRatio": "1:1",
        },
    }
    payload_min = {
        "instances": [{"prompt": prompt}],
        "parameters": {"sampleCount": 1},
    }

    last_detail = ""
    for model_id in _imagen_model_fallback_order():
        endpoint = (
            f"https://{VERTEX_LOCATION}-aiplatform.googleapis.com/v1/projects/{VERTEX_PROJECT_ID}"
            f"/locations/{VERTEX_LOCATION}/publishers/google/models/{model_id}:predict"
        )
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(endpoint, headers=headers, json=payload_full)
            if response.status_code == 400:
                response = await client.post(endpoint, headers=headers, json=payload_min)
        if response.status_code != 200:
            last_detail = f"{model_id}: HTTP {response.status_code} {response.text[:500]}"
            print(f"Vertex Imagen {last_detail}")
            continue

        try:
            data = response.json()
        except Exception as exc:
            last_detail = f"{model_id}: JSON inválido ({exc})"
            continue
        decoded = _imagen_bytes_from_predict_body(data)
        if decoded:
            return decoded
        last_detail = f"{model_id}: sin imagen decodificable; keys={list(data.keys())}"
        if data.get("predictions"):
            try:
                last_detail += f" pred0={list((data['predictions'][0] or {}).keys())}"
            except Exception:
                pass
        print(f"Vertex Imagen {last_detail}")

    raise RuntimeError(f"Vertex Imagen falló en todos los modelos. Último detalle: {last_detail}")


async def _generate_imagen_via_google_ai_api(prompt: str) -> tuple[bytes, str]:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY no configurado")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_IMAGE_MODEL}:predict"
    params = {"key": GEMINI_API_KEY}
    payload_full = {
        "instances": [{"prompt": prompt}],
        "parameters": {"sampleCount": 1, "aspectRatio": "1:1"},
    }
    payload_min = {
        "instances": [{"prompt": prompt}],
        "parameters": {"sampleCount": 1},
    }
    last_err = ""
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(url, params=params, json=payload_full)
        if response.status_code == 400:
            response = await client.post(url, params=params, json=payload_min)
        if response.status_code != 200:
            last_err = f"{GEMINI_IMAGE_MODEL}: HTTP {response.status_code} {response.text[:500]}"
            for alt in ("imagen-3.0-generate-001", "imagen-3.0-fast-generate-001"):
                if alt == GEMINI_IMAGE_MODEL:
                    continue
                alt_url = f"https://generativelanguage.googleapis.com/v1beta/models/{alt}:predict"
                r2 = await client.post(alt_url, params=params, json=payload_min)
                if r2.status_code == 200:
                    response = r2
                    last_err = ""
                    break
                last_err = f"{alt}: HTTP {r2.status_code} {r2.text[:320]}"
        if response.status_code != 200:
            raise RuntimeError(last_err or f"Google AI Imagen {response.status_code}: {response.text[:500]}")
        data = response.json()
    decoded = _imagen_bytes_from_predict_body(data)
    if not decoded:
        raise RuntimeError(f"Google AI Imagen sin imagen decodificable: {list(data.keys())}")
    return decoded


def _base64url_sha256(value: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return base64.urlsafe_b64encode(digest).decode("utf-8").rstrip("=")


def _require_user(request: Request) -> dict:
    user = request.session.get("user")
    if not user:
        raise HTTPException(status_code=401, detail="No autenticado")
    return user


def _is_token_expired(tokens: dict) -> bool:
    expires_at = tokens.get("expires_at")
    if not expires_at:
        return True
    try:
        expiry = datetime.fromisoformat(expires_at)
    except ValueError:
        return True
    return datetime.now(timezone.utc) >= expiry


async def _refresh_google_access_token(request: Request) -> dict:
    tokens = request.session.get("google_tokens") or {}
    refresh_token = tokens.get("refresh_token")
    if not refresh_token:
        raise HTTPException(status_code=401, detail="Sesión Google expirada; vuelve a iniciar sesión")

    token_payload = {
        "client_id": GOOGLE_CLIENT_ID,
        "client_secret": GOOGLE_CLIENT_SECRET,
        "refresh_token": refresh_token,
        "grant_type": "refresh_token",
    }
    async with httpx.AsyncClient(timeout=20.0) as client:
        response = await client.post(GOOGLE_TOKEN_URL, data=token_payload)
    if response.status_code != 200:
        raise HTTPException(status_code=401, detail="No se pudo refrescar el token de Google")

    fresh = response.json()
    access_token = fresh.get("access_token")
    if not access_token:
        raise HTTPException(status_code=401, detail="Google no devolvió access_token al refrescar")

    expires_in = fresh.get("expires_in", 3600)
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=expires_in)
    tokens["access_token"] = access_token
    tokens["token_type"] = fresh.get("token_type", "Bearer")
    tokens["expires_at"] = expires_at.isoformat()
    request.session["google_tokens"] = tokens
    return tokens


async def _get_valid_google_tokens(request: Request) -> dict:
    _require_user(request)
    tokens = request.session.get("google_tokens")
    if not tokens:
        raise HTTPException(status_code=401, detail="No hay tokens de Google en sesión; inicia sesión nuevamente")
    if _is_token_expired(tokens):
        tokens = await _refresh_google_access_token(request)
    return tokens


def _effective_request_scheme(request: Request) -> str:
    xfp = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    if xfp in ("http", "https"):
        return xfp
    return request.url.scheme


def _oauth_redirect_uri(request: Request) -> str:
    if not OAUTH_USE_REQUEST_ORIGIN:
        return (GOOGLE_REDIRECT_URI or "").strip() or "http://localhost:8000/auth/google/callback"
    host = (request.headers.get("host") or "").strip()
    if not host:
        return (GOOGLE_REDIRECT_URI or "").strip() or "http://localhost:8000/auth/google/callback"
    return f"{_effective_request_scheme(request)}://{host}/auth/google/callback"


async def _drive_request(request: Request, method: str, url: str, **kwargs):
    tokens = await _get_valid_google_tokens(request)
    headers = kwargs.pop("headers", {})
    headers["Authorization"] = f"Bearer {tokens['access_token']}"
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.request(method, url, headers=headers, **kwargs)
    return response


@app.get("/auth/google/login")
async def google_login(request: Request):
    if not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET:
        raise HTTPException(status_code=500, detail="Falta configurar Google OAuth en .env")

    state = secrets.token_urlsafe(24)
    code_verifier = secrets.token_urlsafe(64)
    code_challenge = _base64url_sha256(code_verifier)

    request.session["oauth_state"] = state
    request.session["pkce_verifier"] = code_verifier
    redirect_uri = _oauth_redirect_uri(request)
    request.session["oauth_redirect_uri"] = redirect_uri

    params = {
        "client_id": GOOGLE_CLIENT_ID,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(GOOGLE_SCOPES),
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "access_type": "offline",
        "prompt": "consent",
    }

    url = httpx.URL(GOOGLE_AUTH_URL, params=params)
    return RedirectResponse(str(url))


@app.get("/auth/google/callback")
async def google_callback(request: Request, code: str = "", state: str = ""):
    saved_state = request.session.get("oauth_state")
    code_verifier = request.session.get("pkce_verifier")
    redirect_uri = (request.session.get("oauth_redirect_uri") or "").strip() or (
        _oauth_redirect_uri(request) if OAUTH_USE_REQUEST_ORIGIN else GOOGLE_REDIRECT_URI
    )

    if not code:
        raise HTTPException(
            status_code=400,
            detail="OAuth sin código (error o cancelación en Google). Vuelve a iniciar sesión.",
        )
    if not state:
        raise HTTPException(status_code=400, detail="OAuth sin parámetro state.")
    if not saved_state or state != saved_state:
        raise HTTPException(
            status_code=400,
            detail=(
                "La sesión de login no coincide (state). Usa siempre la misma URL en el navegador "
                "que la de tu redirect en Google Cloud, p. ej. solo http://localhost:8000 o solo "
                "http://127.0.0.1:8000, y vuelve a pulsar Entrar con Google."
            ),
        )
    if not code_verifier:
        raise HTTPException(
            status_code=400,
            detail=(
                "Sesión PKCE perdida (cookie). Suele pasar si mezclas localhost y 127.0.0.1, o si "
                "borraste cookies entre el login y el retorno de Google."
            ),
        )

    token_payload = {
        "code": code,
        "client_id": GOOGLE_CLIENT_ID,
        "client_secret": GOOGLE_CLIENT_SECRET,
        "redirect_uri": redirect_uri,
        "grant_type": "authorization_code",
        "code_verifier": code_verifier,
    }

    async with httpx.AsyncClient(timeout=20.0) as client:
        token_response = await client.post(GOOGLE_TOKEN_URL, data=token_payload)
    if token_response.status_code != 200:
        raise HTTPException(status_code=400, detail="No se pudo intercambiar el código OAuth")

    token_data = token_response.json()
    token = token_data.get("id_token")
    if not token:
        raise HTTPException(status_code=400, detail="Google no devolvió id_token")

    try:
        claims = id_token.verify_oauth2_token(token, google_requests.Request(), GOOGLE_CLIENT_ID)
    except Exception as exc:
        raise HTTPException(status_code=401, detail=f"Token de Google inválido: {exc}") from exc

    request.session["user"] = {
        "sub": claims.get("sub"),
        "email": claims.get("email"),
        "name": claims.get("name"),
        "picture": claims.get("picture"),
    }
    expires_in = token_data.get("expires_in", 3600)
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=expires_in)
    request.session["google_tokens"] = {
        "access_token": token_data.get("access_token"),
        "refresh_token": token_data.get("refresh_token"),
        "token_type": token_data.get("token_type", "Bearer"),
        "expires_at": expires_at.isoformat(),
    }
    request.session.pop("oauth_state", None)
    request.session.pop("pkce_verifier", None)
    request.session.pop("oauth_redirect_uri", None)

    return RedirectResponse(frontend_url)


@app.get("/auth/me")
async def auth_me(request: Request):
    user = request.session.get("user")
    if not user:
        raise HTTPException(status_code=401, detail="No autenticado")
    return user


@app.post("/auth/logout")
async def auth_logout(request: Request):
    request.session.clear()
    return {"ok": True}


@app.post("/drive/export-guide")
async def drive_export_guide(payload: DriveExportRequest, request: Request):
    _require_user(request)
    metadata = {"name": payload.filename, "mimeType": "application/json"}
    file_bytes = json.dumps(payload.content, ensure_ascii=False, indent=2).encode("utf-8")
    boundary = f"edugen-{secrets.token_hex(12)}"
    multipart = (
        f"--{boundary}\r\n"
        "Content-Type: application/json; charset=UTF-8\r\n\r\n"
        f"{json.dumps(metadata)}\r\n"
        f"--{boundary}\r\n"
        "Content-Type: application/json\r\n\r\n"
    ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--".encode("utf-8")

    upload_url = "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id,name,webViewLink"
    response = await _drive_request(
        request,
        "POST",
        upload_url,
        headers={"Content-Type": f"multipart/related; boundary={boundary}"},
        content=multipart,
    )
    if response.status_code not in (200, 201):
        raise HTTPException(status_code=400, detail=f"No se pudo subir a Drive: {response.text}")
    return response.json()


@app.get("/drive/files")
async def drive_list_files(request: Request, pageSize: int = 15, q: str = ""):
    _require_user(request)
    params = {
        "pageSize": max(1, min(pageSize, 50)),
        "fields": "files(id,name,mimeType,modifiedTime,webViewLink)",
        "orderBy": "modifiedTime desc",
    }
    if q:
        safe_q = q.replace("'", "")
        params["q"] = f"name contains '{safe_q}'"
    response = await _drive_request(request, "GET", GOOGLE_DRIVE_FILES_URL, params=params)
    if response.status_code != 200:
        raise HTTPException(status_code=400, detail=f"No se pudo listar Drive: {response.text}")
    return response.json()


@app.post("/drive/import-file")
async def drive_import_file(payload: DriveImportRequest, request: Request):
    _require_user(request)
    meta_url = f"{GOOGLE_DRIVE_FILES_URL}/{payload.fileId}"
    meta_resp = await _drive_request(
        request,
        "GET",
        meta_url,
        params={"fields": "id,name,mimeType,webViewLink"},
    )
    if meta_resp.status_code != 200:
        raise HTTPException(status_code=404, detail="Archivo no encontrado en Drive")
    meta = meta_resp.json()

    mime = meta.get("mimeType", "")
    if mime == "application/vnd.google-apps.document":
        content_resp = await _drive_request(
            request,
            "GET",
            f"{GOOGLE_DRIVE_FILES_URL}/{payload.fileId}/export",
            params={"mimeType": "text/plain"},
        )
    else:
        content_resp = await _drive_request(
            request,
            "GET",
            f"{GOOGLE_DRIVE_FILES_URL}/{payload.fileId}",
            params={"alt": "media"},
        )

    if content_resp.status_code != 200:
        raise HTTPException(status_code=400, detail=f"No se pudo descargar el archivo: {content_resp.text}")

    text = content_resp.text
    parsed = None
    try:
        parsed = json.loads(text)
    except Exception:
        parsed = None

    return {
        "id": meta.get("id"),
        "name": meta.get("name"),
        "mimeType": mime,
        "webViewLink": meta.get("webViewLink"),
        "isJson": parsed is not None,
        "parsed": parsed,
        "content": text if parsed is None else None,
    }


def _vertex_only_images() -> bool:
    """Solo vertex_only bloquea fallbacks (útil si no quieres Pollinations nunca)."""
    return IMAGE_PROVIDER in ("vertex_only", "strict_vertex")


@app.get("/generate-image")
async def generate_image(prompt: str = Query(..., min_length=2), seed: str = ""):
    base_prompt = _sanitize_image_prompt(prompt)
    prompt_text = f"{base_prompt}, {IMAGE_STYLE}"
    strict_vertex = _vertex_only_images()

    if strict_vertex:
        if not VERTEX_PROJECT_ID:
            raise HTTPException(
                status_code=500,
                detail="IMAGE_PROVIDER=vertex_only requiere VERTEX_PROJECT_ID y credenciales de Vertex.",
            )
        try:
            image_bytes, media_type = await _generate_vertex_image_bytes(prompt_text)
            return Response(
                content=image_bytes,
                media_type=media_type,
                headers={"Cache-Control": "private, max-age=86400"},
            )
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Vertex Imagen no generó la imagen: {exc}",
            ) from exc

    if VERTEX_PROJECT_ID or IMAGE_PROVIDER == "vertex":
        try:
            image_bytes, media_type = await _generate_vertex_image_bytes(prompt_text)
            return Response(
                content=image_bytes,
                media_type=media_type,
                headers={"Cache-Control": "private, max-age=86400"},
            )
        except Exception as exc:
            print(f"Vertex Imagen no disponible ({exc})")

    try:
        image_bytes, media_type = await _generate_imagen_via_google_ai_api(prompt_text)
        return Response(
            content=image_bytes,
            media_type=media_type,
            headers={"Cache-Control": "private, max-age=86400"},
        )
    except Exception as ai_exc:
        print(f"Google AI Imagen fallback ({ai_exc})")

    try:
        image_bytes, media_type = await _fetch_pollinations_image_bytes(base_prompt, seed)
        return Response(
            content=image_bytes,
            media_type=media_type,
            headers={"Cache-Control": "private, max-age=3600"},
        )
    except Exception as poll_exc:
        print(f"Pollinations proxy error ({poll_exc})")
        raise HTTPException(
            status_code=502,
            detail=f"No se pudo generar la imagen. Revisa Vertex/credenciales, GEMINI_API_KEY (Imagen) o red a Pollinations. Detalle: {poll_exc}",
        ) from poll_exc


def _guide_json_response(
    payload: dict,
    source: str,
    diag: Optional[dict] = None,
) -> JSONResponse:
    """Respuesta de guía con cabecera para saber si vino de EDUGEN/markdown o de JSON (diagnóstico en red del navegador)."""
    print(f"GUIA_OK fuente={source} concepto={payload.get('concept', '')!r}")
    hdrs: dict[str, str] = {
        "X-EduGen-Guide-Source": source,
        "Cache-Control": "no-store",
        "X-EduGen-Layout-Variant": str(payload.get("layoutVariant") or ""),
    }
    if diag:
        hdrs["X-EduGen-Levels-Applied"] = "llm" if diag.get("had_llm_levels") else "defaults"
        ok = ",".join(diag.get("coerced_keys") or [])[:180]
        if ok:
            hdrs["X-EduGen-Levels-Keys"] = ok
    return JSONResponse(content=payload, headers=hdrs)


@app.post("/generate-guide")
async def generate_guide(request_data: GuideRequest, request: Request):
    _require_user(request)
    concept_upper = request_data.concept.upper()
    layout_roll = random.choice(GUIDE_LAYOUT_VARIANTS_ALLOWED)
    layout_instr = (
        f"\n\n### Disposición de la hoja (obligatorio; copiar literal)\n"
        f'Incluye en la raíz del JSON: "layoutVariant": "{layout_roll}" exactamente ese string.\n'
        f"Si respondes en formato EDUGEN, incluye la línea: M|layoutVariant|{layout_roll}\n"
        f"(Asignado por esta solicitud; no uses otro valor.)"
    )
    uniq = _build_guide_uniqueness_directives()
    variation_nonce = _guide_request_nonce_line()
    user_prompt = (
        PLANIFICACION_USER_PROMPT.format(
            concept=request_data.concept,
            concept_upper=concept_upper,
            gradeLevel=request_data.gradeLevel,
            subject=request_data.subject,
        )
        + "\n\n"
        + uniq
        + variation_nonce
        + layout_instr
    )

    md_spec = EDUGEN_GUIDE_FORMAT_SPEC.format(
        concept=request_data.concept,
        gradeLevel=request_data.gradeLevel,
        subject=request_data.subject,
        layout_variant=layout_roll,
    )
    markdown_full_prompt = user_prompt + "\n\n" + md_spec
    norm_diag: dict[str, Any] = {}

    def try_md_from_text(text: str):
        parsed_md = _parse_edugen_line_guide(text)
        if not parsed_md:
            return None
        norm_diag.clear()
        return _normalize_generated_guide(
            parsed_md,
            request_data.concept,
            request_data.gradeLevel,
            request_data.subject,
            layout_roll,
            norm_diag,
        )

    use_line_format = GUIDE_OUTPUT_FORMAT != "json"
    rest_err: Optional[str] = None
    last_error = ""

    if use_line_format:
        if GUIDE_LLM_PROVIDER == "openai" and OPENAI_API_KEY:
            try:
                raw_txt = await _openai_rest_generate_plaintext(
                    markdown_full_prompt,
                    GUIDE_SYSTEM_INSTRUCTION_MD,
                    temperature=GUIDE_CREATIVE_TEMP,
                    top_p=GUIDE_TOP_P,
                )
                md_out = try_md_from_text(raw_txt)
                if md_out is not None:
                    return _guide_json_response(md_out, "markdown_openai", norm_diag)
                print("Guía formato líneas (OpenAI): bloque EDUGEN incompleto; se intentará JSON u otro proveedor.")
            except Exception as oa_exc:
                rest_err = str(oa_exc)
                print(f"OpenAI guía texto EDUGEN falló ({oa_exc})")

        if GEMINI_API_KEY:
            try:
                raw_txt = await _gemini_rest_generate_plaintext(
                    markdown_full_prompt,
                    GUIDE_SYSTEM_INSTRUCTION_MD,
                    temperature=GUIDE_CREATIVE_TEMP,
                    top_p=GUIDE_TOP_P,
                )
                md_out = try_md_from_text(raw_txt)
                if md_out is not None:
                    return _guide_json_response(md_out, "markdown_gemini_rest", norm_diag)
                print("Guía formato líneas (Gemini REST): bloque EDUGEN incompleto; se intentará JSON.")
            except GeminiUsageBlockedError as quota_exc:
                qmsg = str(quota_exc)
                rest_err = f"{rest_err}; {qmsg}" if rest_err else qmsg
                if OPENAI_API_KEY:
                    try:
                        raw_txt = await _openai_rest_generate_plaintext(
                            markdown_full_prompt,
                            GUIDE_SYSTEM_INSTRUCTION_MD,
                            temperature=GUIDE_CREATIVE_TEMP,
                            top_p=GUIDE_TOP_P,
                        )
                        md_out = try_md_from_text(raw_txt)
                        if md_out is not None:
                            return _guide_json_response(
                                md_out, "markdown_openai_after_gemini_quota", norm_diag
                            )
                    except Exception as oa_exc:
                        rest_err = f"{rest_err}; {oa_exc}" if rest_err else str(oa_exc)
                print(f"Gemini REST texto EDUGEN (cuota): {quota_exc}")
            except Exception as gem_exc:
                gmsg = str(gem_exc)
                rest_err = f"{rest_err}; {gmsg}" if rest_err else gmsg
                print(f"Gemini REST texto EDUGEN falló ({gem_exc})")

    if GUIDE_LLM_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise HTTPException(
                status_code=500,
                detail="GUIDE_LLM_PROVIDER=openai requiere OPENAI_API_KEY en backend/.env.",
            )
        try:
            parsed = await _openai_rest_generate_json(
                user_prompt,
                GUIDE_SYSTEM_INSTRUCTION,
                temperature=GUIDE_CREATIVE_TEMP,
                top_p=GUIDE_TOP_P,
            )
            norm_diag.clear()
            pl = _normalize_generated_guide(
                parsed,
                request_data.concept,
                request_data.gradeLevel,
                request_data.subject,
                layout_roll,
                norm_diag,
            )
            return _guide_json_response(pl, "json_openai", norm_diag)
        except Exception as oa_exc:
            rest_err = f"{rest_err}; {oa_exc}" if rest_err else str(oa_exc)
            print(f"OpenAI guía JSON falló ({oa_exc}); probando Gemini si hay clave.")
            if not GEMINI_API_KEY:
                raise HTTPException(
                    status_code=502,
                    detail=f"OpenAI no generó la guía y no hay GEMINI_API_KEY: {rest_err}",
                ) from oa_exc

    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Falta GEMINI_API_KEY en backend/.env (o GOOGLE_API_KEY).",
        )
    try:
        parsed = await _gemini_rest_generate_json(
            user_prompt,
            GUIDE_JSON_SCHEMA,
            GUIDE_SYSTEM_INSTRUCTION,
            temperature=GUIDE_CREATIVE_TEMP,
            top_p=GUIDE_TOP_P,
        )
        norm_diag.clear()
        pl = _normalize_generated_guide(
            parsed,
            request_data.concept,
            request_data.gradeLevel,
            request_data.subject,
            layout_roll,
            norm_diag,
        )
        return _guide_json_response(pl, "json_gemini_rest", norm_diag)
    except GeminiUsageBlockedError as quota_exc:
        rest_err = f"{rest_err}; {quota_exc}" if rest_err else str(quota_exc)
        if OPENAI_API_KEY:
            try:
                parsed = await _openai_rest_generate_json(
                    user_prompt,
                    GUIDE_SYSTEM_INSTRUCTION,
                    temperature=GUIDE_CREATIVE_TEMP,
                    top_p=GUIDE_TOP_P,
                )
                norm_diag.clear()
                pl = _normalize_generated_guide(
                    parsed,
                    request_data.concept,
                    request_data.gradeLevel,
                    request_data.subject,
                    layout_roll,
                    norm_diag,
                )
                return _guide_json_response(pl, "json_openai_fallback_gemini_quota", norm_diag)
            except Exception as oa_exc:
                rest_err = f"{rest_err}; {oa_exc}" if rest_err else str(oa_exc)
        raise HTTPException(
            status_code=503,
            detail=(
                "Gemini no tiene saldo o cuota (error de facturación de Google AI). "
                "Recarga créditos en https://aistudio.google.com o añade OPENAI_API_KEY en backend/.env. "
                f"Resumen: {rest_err[:420]}"
            ),
        ) from quota_exc
    except Exception as rest_exc:
        rest_err = f"{rest_err}; {rest_exc}" if rest_err else str(rest_exc)
        print(f"Gemini REST estructurado falló ({rest_exc}); reintentando SDK legacy.")

    legacy_prompt_md = (
        LEGACY_PLANIFICACION_PROMPT_MD.format(
            concept=request_data.concept,
            concept_upper=concept_upper,
            gradeLevel=request_data.gradeLevel,
            subject=request_data.subject,
            layout_variant=layout_roll,
        )
        + "\n\n"
        + uniq
        + variation_nonce
        + layout_instr
    )
    legacy_prompt_json = (
        LEGACY_PLANIFICACION_PROMPT.format(
            concept=request_data.concept,
            concept_upper=concept_upper,
            gradeLevel=request_data.gradeLevel,
            subject=request_data.subject,
        )
        + "\n\n"
        + uniq
        + variation_nonce
        + layout_instr
    )
    legacy_prompt = legacy_prompt_md if use_line_format else legacy_prompt_json
    models = list(_LEGACY_GENAI_MODELS)
    last_error = rest_err or ""
    try:
        from google.generativeai.types import GenerationConfig as _GenCfg

        _legacy_gen_cfg = _GenCfg(
            temperature=GUIDE_CREATIVE_TEMP,
            top_p=GUIDE_TOP_P,
        )
    except Exception:
        _legacy_gen_cfg = None
    for model_name in models:
        try:
            model = genai.GenerativeModel(model_name)
            response = (
                model.generate_content(legacy_prompt, generation_config=_legacy_gen_cfg)
                if _legacy_gen_cfg
                else model.generate_content(legacy_prompt)
            )
            text = response.text
            if use_line_format:
                md_out = try_md_from_text(text)
                if md_out is not None:
                    return _guide_json_response(md_out, f"legacy_markdown:{model_name}", norm_diag)
            try:
                parsed = _parse_json_object_from_llm_text(text)
                norm_diag.clear()
                pl = _normalize_generated_guide(
                    parsed,
                    request_data.concept,
                    request_data.gradeLevel,
                    request_data.subject,
                    layout_roll,
                    norm_diag,
                )
                return _guide_json_response(pl, f"legacy_json:{model_name}", norm_diag)
            except Exception as json_exc:
                print(f"Legacy {model_name}: JSON tras texto falló ({json_exc})")
                last_error = str(json_exc)
                continue
        except Exception as e:
            print(f"Error con {model_name}: {e}")
            last_error = str(e)
            continue

    detail = "No se pudo generar con IA."
    if last_error:
        if "ACCESS_TOKEN_TYPE_UNSUPPORTED" in last_error or "invalid authentication credentials" in last_error.lower():
            detail = (
                "La clave de Gemini no es válida para esta API. "
                "Genera una API key de Google AI Studio (prefijo habitual AIza...) y reemplázala en backend/.env."
            )
        elif GUIDE_LLM_PROVIDER == "openai" and OPENAI_API_KEY:
            detail = f"OpenAI y Gemini fallaron. Último error: {last_error}"
        else:
            detail = f"Error IA: {last_error}"
    raise HTTPException(status_code=502, detail=detail)


@app.post("/generate-extra-page")
async def generate_extra_page(request_data: ExtraPageRequest, request: Request):
    _require_user(request)
    concept = (request_data.guide or {}).get("concept", "tema")
    grade_level = (request_data.guide or {}).get("gradeLevel", "---")
    hint = (request_data.userHint or "").strip()

    if not GEMINI_API_KEY and not (GUIDE_LLM_PROVIDER == "openai" and OPENAI_API_KEY):
        return _default_extra_page(concept, grade_level)

    user_prompt = (
        f"""Concepto: {concept}
Nivel: {grade_level}
Indicación del docente: {hint or "Sin indicación adicional"}

Genera UNA hoja extra NEEP de refuerzo: título y subtítulo motivadores, instrucción breve, y 2–3 bloques con texto en español claro.
Cada bloque incluye "prompt" en inglés para ilustración educativa (sin texto dentro de la imagen)."""
        + "\n\n"
        + _build_extra_page_uniqueness_directives()
    )

    if GUIDE_LLM_PROVIDER == "openai" and OPENAI_API_KEY:
        try:
            parsed = await _openai_rest_generate_json(
                user_prompt,
                GUIDE_SYSTEM_INSTRUCTION,
                temperature=GUIDE_CREATIVE_TEMP,
                top_p=GUIDE_TOP_P,
            )
            fallback = _default_extra_page(concept, grade_level)
            merged = dict(fallback)
            if isinstance(parsed, dict):
                merged.update(parsed)
            if not isinstance(merged.get("blocks"), list) or not merged["blocks"]:
                merged["blocks"] = fallback["blocks"]
            return merged
        except Exception as oa_exc:
            print(f"Extra page OpenAI falló ({oa_exc}); probando Gemini si hay clave.")
            if not GEMINI_API_KEY:
                return _default_extra_page(concept, grade_level)

    try:
        parsed = await _gemini_rest_generate_json(
            user_prompt,
            EXTRA_PAGE_JSON_SCHEMA,
            GUIDE_SYSTEM_INSTRUCTION,
            temperature=GUIDE_CREATIVE_TEMP,
            top_p=GUIDE_TOP_P,
        )
        fallback = _default_extra_page(concept, grade_level)
        merged = dict(fallback)
        if isinstance(parsed, dict):
            merged.update(parsed)
        if not isinstance(merged.get("blocks"), list) or not merged["blocks"]:
            merged["blocks"] = fallback["blocks"]
        return merged
    except GeminiUsageBlockedError:
        if OPENAI_API_KEY:
            try:
                parsed = await _openai_rest_generate_json(
                    user_prompt,
                    GUIDE_SYSTEM_INSTRUCTION,
                    temperature=GUIDE_CREATIVE_TEMP,
                    top_p=GUIDE_TOP_P,
                )
                fallback = _default_extra_page(concept, grade_level)
                merged = dict(fallback)
                if isinstance(parsed, dict):
                    merged.update(parsed)
                if not isinstance(merged.get("blocks"), list) or not merged["blocks"]:
                    merged["blocks"] = fallback["blocks"]
                return merged
            except Exception as oa_exc:
                print(f"Extra page OpenAI tras cuota Gemini falló ({oa_exc})")
        print("Extra page REST Gemini: cuota o billing; usando SDK legacy o plantilla.")
    except Exception as exc:
        print(f"Extra page REST falló ({exc}); usando SDK legacy.")

    legacy_prompt = f"""
Eres un diseñador instruccional experto en material NEEP.
Genera UNA hoja extra para reforzar el concepto.

Concepto: {concept}
Nivel: {grade_level}
Indicacion del docente: {hint or "Sin indicación adicional"}

Devuelve SOLO JSON con esta estructura:
{{
  "title": "ACTIVIDAD EXTRA ...",
  "subtitle": "Refuerzo para ...",
  "instructions": "Instrucción breve",
  "blocks": [
    {{
      "heading": "Título bloque 1",
      "content": "Texto breve y claro",
      "prompt": "Prompt de imagen educativa"
    }},
    {{
      "heading": "Título bloque 2",
      "content": "Texto breve y claro",
      "prompt": "Prompt de imagen educativa"
    }}
  ]
}}
"""

    for model_name in _LEGACY_GENAI_MODELS:
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(legacy_prompt)
            text = response.text
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]
            parsed = json.loads(text.strip())
            fallback = _default_extra_page(concept, grade_level)
            merged = dict(fallback)
            if isinstance(parsed, dict):
                merged.update(parsed)
            if not isinstance(merged.get("blocks"), list) or not merged["blocks"]:
                merged["blocks"] = fallback["blocks"]
            return merged
        except Exception as inner_exc:
            print(f"Error extra page con {model_name}: {inner_exc}")
            continue

    return _default_extra_page(concept, grade_level)


@app.post("/rethink-activity")
async def rethink_activity(request: dict):
    # Lógica para "repensar" una actividad específica
    block_type = request.get("type")
    current_content = request.get("content")
    user_request = request.get("userRequest")
    
    rethink_prompt = f"""
    Como experto pedagogo, rediseña esta actividad de tipo '{block_type}'.
    Contenido actual: {json.dumps(current_content)}
    Pedido del usuario: "{user_request}"
    Devuelve un JSON con la nueva estructura de la actividad.
    """
    
    try:
        for model_name in _LEGACY_GENAI_MODELS:
            try:
                model = genai.GenerativeModel(model_name)
                response = model.generate_content(rethink_prompt)
                text = response.text
                if "```json" in text:
                    text = text.split("```json")[1].split("```")[0]
                return json.loads(text.strip())
            except Exception as inner_exc:
                print(f"Error rethink con {model_name}: {inner_exc}")
                continue
        return current_content
    except Exception:
        return current_content

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
