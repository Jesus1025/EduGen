"""
Esquemas Pydantic y constantes para generación de guías NEEP.
Define la estructura de datos, validaciones y nombres permitidos.
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any, Tuple

# ============================================================================
# CLAVES Y CONSTANTES
# ============================================================================

GUIDE_LEVEL_KEYS: Tuple[str, ...] = (
    "act1_intro",
    "act2_matching",
    "act3_visual_selection",
    "act4_word_copy",
    "act5_tracing",
    "act6_workshop_3d",
    "act7_coloring",
)

GUIDE_LAYOUT_VARIANTS_ALLOWED: Tuple[str, ...] = (
    "standard",
    "compact",
    "visual_heavy",
    "spread",
)

GUIDE_LAYOUT_VARIANTS_SET = frozenset(GUIDE_LAYOUT_VARIANTS_ALLOWED)

# Alias para normalización de claves de nivel
_LEVEL_KEY_ALIASES: Dict[str, str] = {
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

_VISUAL_PRESET_NAMES = frozenset(
    {"indigo", "ocean", "forest", "sunset", "lavender", "slate", "paper", "berry"}
)


# ============================================================================
# ESQUEMAS PYDANTIC
# ============================================================================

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


# Esquemas de evaluación (nuevos para Objetivo 2)
class BloomLevel(BaseModel):
    """Niveles de la taxonomía de Bloom."""
    level: str  # "recognize", "understand", "apply", "analyze", "evaluate", "create"
    label: str  # "Reconocer", "Comprender", etc.
    description: str


class EvaluationItem(BaseModel):
    """Un item de evaluación (pregunta) con nivel Bloom."""
    id: str
    bloom_level: str  # "recognize", "understand", "apply", "analyze", "evaluate", "create"
    enunciation: str
    options: Optional[List[str]] = None  # Para múltiple opción
    correct_option: Optional[int] = None
    item_type: str = "multiple_choice"  # multiple_choice, short_answer, essay, etc.
    source_snippet: Optional[str] = None  # Fragmento del documento del cual se extrajo


class EvaluationRequest(BaseModel):
    """Solicitud de generación de evaluación desde documento."""
    document_text: str  # Texto extraído del documento
    num_items: int = 10
    difficulty: str = "mixed"  # easy, medium, hard, mixed
    item_types: List[str] = ["multiple_choice"]


class RerollRequest(BaseModel):
    """Solicitud para regenerar un item de evaluación."""
    item_id: str
    bloom_level: str
    document_context: str
    theme_hint: Optional[str] = None


# ============================================================================
# SCHEMAS JSON PARA VALIDACIÓN CON LLM
# ============================================================================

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

EVALUATION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "bloom_level": {
                        "type": "string",
                        "enum": ["recognize", "understand", "apply", "analyze", "evaluate", "create"],
                    },
                    "enunciation": {"type": "string"},
                    "options": {"type": "array", "items": {"type": "string"}},
                    "correct_option": {"type": "integer"},
                    "item_type": {"type": "string"},
                    "source_snippet": {"type": "string"},
                },
                "required": ["id", "bloom_level", "enunciation", "item_type"],
            },
        },
    },
    "required": ["items"],
}


# ============================================================================
# BLOOM TAXONOMY DEFINITIONS
# ============================================================================

BLOOM_LEVELS = {
    "recognize": {
        "label": "Reconocer",
        "description": "Fechas, conceptos o listas",
        "keywords": ["identificar", "recordar", "listar", "nombrar", "seleccionar"],
    },
    "understand": {
        "label": "Comprender",
        "description": "Explicar ideas o conceptos",
        "keywords": ["explicar", "resumir", "describir", "interpretar", "reafirmar"],
    },
    "apply": {
        "label": "Aplicar",
        "description": "Usar la información en situaciones nuevas",
        "keywords": ["aplicar", "usar", "demostrar", "construir", "resolver"],
    },
    "analyze": {
        "label": "Analizar",
        "description": "Descomponer la información, encontrar relaciones y estructuras",
        "keywords": ["analizar", "comparar", "diferenciar", "clasificar", "relacionar"],
    },
    "evaluate": {
        "label": "Evaluar",
        "description": "Justificar una decisión o una postura",
        "keywords": ["evaluar", "justificar", "criticar", "argumentar", "defender"],
    },
    "create": {
        "label": "Crear",
        "description": "Generar algo nuevo, un plan o una estructura",
        "keywords": ["crear", "diseñar", "inventar", "planificar", "generar"],
    },
}
