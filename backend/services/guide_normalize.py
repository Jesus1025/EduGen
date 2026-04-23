"""
Funciones de normalización para guías generadas por IA.
Convierte respuestas de LLM a formato estándar, valida y aplica fallbacks.
"""

import json
import re
from typing import Any, Optional, Dict, Tuple
from backend.models.guide_schema import (
    GUIDE_LEVEL_KEYS,
    GUIDE_LAYOUT_VARIANTS_ALLOWED,
    _LEVEL_KEY_ALIASES,
    BLOOM_LEVELS,
    GUIDE_JSON_SCHEMA,
    EXTRA_PAGE_JSON_SCHEMA,
    EVALUATION_JSON_SCHEMA,
)


def normalize_level_key_name(k: str) -> Optional[str]:
    """Normaliza un nombre de clave de nivel (ej: 'actividad 1' → 'act1_intro')."""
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


def normalize_level_aliases(d: dict) -> dict:
    """Normaliza todas las claves de nivel en un dict."""
    out: dict[str, dict] = {}
    for key, v in d.items():
        if not isinstance(key, str) or not isinstance(v, dict):
            continue
        nk = normalize_level_key_name(key)
        if nk:
            out[nk] = v
    return out


def coerce_levels_to_act_dict(raw_levels: Any) -> dict:
    """
    Convierte 'levels' a formato estándar (dict con claves act1_intro...act7_coloring).
    Acepta: dict, lista ordenada de 7, JSON string, o contenedor 'activities'.
    """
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
    direct = normalize_level_aliases(raw_levels)
    if direct:
        return direct
    inner = raw_levels.get("activities")
    if isinstance(inner, list):
        return coerce_levels_to_act_dict(inner)
    for _k, v in raw_levels.items():
        if isinstance(v, dict):
            cand = normalize_level_aliases(v)
            if cand:
                return cand
    return {}


def coerce_llm_root_dict(parsed: Any, max_depth: int = 6) -> dict:
    """Extrae el dict de raíz, ignorando encapsulaciones múltiples."""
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


def levels_value_useful(v: Any) -> bool:
    """¿El valor de 'levels' es útil?"""
    if v is None or v == "":
        return False
    if isinstance(v, dict) and v:
        return True
    if isinstance(v, list) and v:
        return True
    return isinstance(v, str) and bool(v.strip())


def canonicalize_root_levels_key(d: dict) -> None:
    """Algunos modelos devuelven 'Levels' / 'activities' en lugar de 'levels'."""
    if not isinstance(d, dict) or levels_value_useful(d.get("levels")):
        return
    for alt in ("Levels", "LEVELS", "Niveles", "niveles", "activities", "Activities", "ACTIVITIES"):
        v = d.get(alt)
        if levels_value_useful(v):
            d["levels"] = v
            if alt in d:
                del d[alt]
            return


def unwrap_guide_payload(raw: Optional[dict]) -> dict:
    """Algunos modelos envuelven la guía en una clave (guide, data, etc.)."""
    if not isinstance(raw, dict):
        return {}
    work = dict(raw)
    canonicalize_root_levels_key(work)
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
        canonicalize_root_levels_key(inner_work)
        il = inner_work.get("levels")
        if isinstance(il, dict) or isinstance(il, list):
            out = dict(work)
            out.update(inner_work)
            out["levels"] = il
            canonicalize_root_levels_key(out)
            return out
    if len(work) == 1:
        sole = next(iter(work.values()))
        if isinstance(sole, dict):
            sole_work = dict(sole)
            canonicalize_root_levels_key(sole_work)
            sl = sole_work.get("levels")
            if isinstance(sl, dict) or isinstance(sl, list):
                return sole_work
    return work


def coerce_list_field(val: Any, default_list: list) -> list:
    """Convierte dict en [dict], o aplica default si está vacío."""
    if isinstance(val, list):
        return val if val else list(default_list)
    if isinstance(val, dict) and val:
        return [val]
    return list(default_list)


def sanitize_visual_theme(raw: Any) -> dict:
    """Valida y aplica defaults a tema visual."""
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


def default_guide_payload(concept: str, grade_level: str, subject: str) -> dict:
    """Plantilla por defecto cuando la IA no devuelve contenido válido."""
    concept_upper = concept.upper()
    return {
        "learningObjectives": [f"Reconocer {concept}", f"Aplicar conceptos básicos de {concept}"],
        "oa": f"Asignatura: {subject} | OA: Comprender y aplicar contenidos de {concept}.",
        "neep": f"Identificar y reconocer {concept} mediante estímulos visuales y táctiles.",
        "concept": concept,
        "gradeLevel": grade_level,
        "subject": subject,
        "layoutVariant": "standard",
        "visualTheme": sanitize_visual_theme({}),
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


def normalize_generated_guide(
    raw: Any,
    concept: str,
    grade_level: str,
    subject: str,
    forced_layout_variant: Optional[str] = None,
    diag_out: Optional[dict] = None,
) -> dict:
    """
    Normaliza la respuesta de la IA a formato de guía válido.
    Aplica coerciones, validaciones y fallbacks.
    """
    raw_dict = coerce_llm_root_dict(raw)
    raw_dict = unwrap_guide_payload(raw_dict)
    canonicalize_root_levels_key(raw_dict)
    orig_levels = raw_dict.get("levels")
    coerced_levels = coerce_levels_to_act_dict(orig_levels)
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
    base = default_guide_payload(concept, grade_level, subject)
    merged = dict(base)
    merged.update({k: v for k, v in (raw_dict or {}).items() if k != "levels"})
    merged["concept"] = merged.get("concept") or concept
    merged["gradeLevel"] = merged.get("gradeLevel") or grade_level
    merged["subject"] = merged.get("subject") or subject
    lv_raw = forced_layout_variant if forced_layout_variant else (merged.get("layoutVariant") or "standard")
    lv = (lv_raw.strip().lower() if isinstance(lv_raw, str) else "standard") or "standard"
    merged["layoutVariant"] = lv if lv in GUIDE_LAYOUT_VARIANTS_SET else "standard"
    
    # Fusiona los 'levels' de IA con los defaults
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

        # Coerciones por tipo de actividad
        if level_key == "act1_intro":
            level_merged["items"] = coerce_list_field(level_merged.get("items"), level_defaults["items"])
        if level_key == "act2_matching":
            level_merged["pairs"] = coerce_list_field(level_merged.get("pairs"), level_defaults["pairs"])
        if level_key == "act3_visual_selection":
            level_merged["options"] = coerce_list_field(level_merged.get("options"), level_defaults["options"])
        if level_key == "act5_tracing":
            level_merged["words"] = coerce_list_field(level_merged.get("words"), level_defaults["words"])
        if level_key == "act6_workshop_3d":
            level_merged["steps"] = coerce_list_field(level_merged.get("steps"), level_defaults["steps"])
        if level_key == "act7_coloring":
            if not (level_merged.get("prompt") or "").strip():
                level_merged["prompt"] = level_defaults.get("prompt", "")
        merged["levels"][level_key] = level_merged

    if not isinstance(merged.get("extraPages"), list):
        merged["extraPages"] = []

    merged["visualTheme"] = sanitize_visual_theme(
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


def default_extra_page(concept: str, grade_level: str) -> dict:
    """Página extra por defecto."""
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


# ============================================================================
# FUNCIONES AUXILIARES PARA PARSING DE FORMATO EDUGEN
# ============================================================================

def strip_outer_md_fence(text: str) -> str:
    """Quita bloques de código markdown exteriores."""
    s = (text or "").strip()
    if not s.startswith("```"):
        return s
    lines = s.split("\n")
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def extract_edugen_block(raw: str) -> str:
    """Extrae bloque EDUGEN entre marcadores."""
    t = strip_outer_md_fence(raw)
    m0 = re.search(r"<<<EDUGEN_GUIA>>>", t, flags=re.IGNORECASE)
    if m0:
        t = t[m0.end() :]
    m1 = re.search(r"<<<EDUGEN_FIN>>>", t, flags=re.IGNORECASE)
    if m1:
        t = t[: m1.start()]
    return t.strip()


def split_triple(payload: str) -> list[str]:
    """Divide payload por ||| o ||."""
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
    """Convierte bloque EDUGEN a dict normalizado."""
    block = extract_edugen_block(raw_text)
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
            trip = split_triple(payload)
            if len(trip) >= 3:
                b["items"].append({"name": trip[0], "info": trip[1], "prompt": trip[2]})
        elif act == "2" and kind == "P":
            trip = split_triple(payload)
            if len(trip) >= 3:
                b["pairs"].append({"left": trip[0], "right": trip[1], "emoji": trip[2]})
        elif act == "3" and kind == "G":
            b["instruction"] = payload
        elif act == "3" and kind == "O":
            trip = split_triple(payload)
            if len(trip) >= 2:
                b["options"].append({"label": trip[0], "prompt": trip[1]})
        elif act == "4" and kind == "F":
            b["phrase"] = payload
        elif act == "5" and kind == "W":
            trip = split_triple(payload)
            if len(trip) >= 2:
                b["words"].append({"word": trip[0], "emoji": trip[1]})
        elif act == "6" and kind == "S":
            trip = split_triple(payload)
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
        "visualTheme": sanitize_visual_theme(visual),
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


# Definiciones auxiliares para validación visual y layout
_VISUAL_PRESET_NAMES = [
    "indigo", "amber", "emerald", "sky", "rose", "violet", "slate", "orange", "teal", "lime", "fuchsia", "cyan", "neutral"
]
GUIDE_LAYOUT_VARIANTS_SET = set(GUIDE_LAYOUT_VARIANTS_ALLOWED)
