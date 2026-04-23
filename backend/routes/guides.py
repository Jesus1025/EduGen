"""
Rutas para endpoints de generación de guías y páginas extra.
"""

from fastapi import APIRouter, HTTPException, Request
import json
import secrets
import random
from typing import Optional, Any

from backend.models.guide_schema import (
    GuideRequest,
    ExtraPageRequest,
    GUIDE_LAYOUT_VARIANTS_ALLOWED,
)
from backend.services.guide_llm import (
    GUIDE_LLM_PROVIDER,
    GUIDE_OUTPUT_FORMAT,
    GUIDE_CREATIVE_TEMP,
    GUIDE_TOP_P,
    OPENAI_API_KEY,
    GEMINI_API_KEY,
    GeminiUsageBlockedError,
    gemini_rest_generate_json,
    gemini_rest_generate_plaintext,
    openai_rest_generate_json,
    openai_rest_generate_plaintext,
    parse_json_object_from_llm_text,
    _LEGACY_GENAI_MODELS,
)
from backend.services.guide_normalize import (
    normalize_generated_guide,
    default_extra_page,
    _parse_edugen_line_guide,
)

# SDK legacy para fallbacks
try:
    import google.generativeai as genai
    from google.generativeai.types import GenerationConfig as _GenCfg
    HAS_GENAI_SDK = True
except Exception:
    HAS_GENAI_SDK = False

router = APIRouter(prefix="/guide", tags=["guides"])

# Constantes de instrucciones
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
        "learningObjectives": {"type": "array", "minItems": 2, "maxItems": 4, "items": {"type": "string"}},
        "oa": {"type": "string"},
        "neep": {"type": "string"},
        "concept": {"type": "string"},
        "layoutVariant": {"type": "string"},
        "visualTheme": {"type": "object"},
        "levels": {"type": "object"},
    },
    "required": ["learningObjectives", "oa", "neep", "concept", "levels"],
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


def _build_guide_uniqueness_directives() -> str:
    """Directivas creativas para variar guías entre solicitudes."""
    session_id = secrets.token_hex(4)
    narrative = random.choice(
        [
            "Mision breve en equipo: el grupo resuelve un desafio concreto relacionado al concepto.",
            "Diario de explorador: el estudiante registra lo que descubre con dibujos y palabras.",
            "Taller de inventos sencillos: se propone crear algo pequeno ligado al tema.",
            "Dia de campo o patio: se conecta el concepto con observacion al aire libre o ventana.",
            "Juego de roles suave (guia / companero / observador) sin sobrecargar instrucciones.",
            "Historia corta con 3 momentos: inicio, conflicto sencillo y solucion vinculada al concepto.",
            "Equipo de cientificos ninos: hipotesis sencilla y comprobacion guiada.",
        ]
    )
    emphasis = random.choice(
        [
            "Prioriza vocabulario nuevo con apoyo visual y una accion con las manos.",
            "Prioriza comparar y clasificar (igual o distinto?) con ejemplos del entorno.",
            "Prioriza secuencia temporal (primero / luego / al final) si encaja con el concepto.",
            "Prioriza causa y efecto en una sola frase clara por actividad clave.",
            "Prioriza emocion y logro pequeno celebrable al cerrar la guia.",
        ]
    )
    return f"""### Pedido creativo #{session_id} (obligatorio)
- {narrative}
- {emphasis}
- Los titulos (title) de cada actividad deben sonar a material nuevo, no a encabezados de plantilla."""


def _guide_request_nonce_line() -> str:
    """Fuerza entropía en el prompt."""
    import time
    return (
        f"\n\n[Variación obligatoria — no copies guías anteriores] "
        f"id={secrets.token_hex(8)} t={int(time.time())}"
    )


def _guide_json_response(
    payload: dict,
    source: str,
    diag: Optional[dict] = None,
) -> dict:
    """Prepara respuesta de guía con headers diagnósticos."""
    print(f"GUIA_OK fuente={source} concepto={payload.get('concept', '')!r}")
    return {
        "payload": payload,
        "source": source,
        "diagnostics": diag or {},
    }


@router.post("/generate-guide")
async def generate_guide(request_data: GuideRequest, request: Request):
    """Genera una guía NEEP completa basada en concepto, nivel y asignatura."""
    user = request.session.get("user")
    if not user:
        raise HTTPException(status_code=401, detail="No autenticado")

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
        return normalize_generated_guide(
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

    # Intenta formato de líneas primero (Markdown)
    if use_line_format:
        if GUIDE_LLM_PROVIDER == "openai" and OPENAI_API_KEY:
            try:
                raw_txt = await openai_rest_generate_plaintext(
                    markdown_full_prompt,
                    GUIDE_SYSTEM_INSTRUCTION_MD,
                    temperature=GUIDE_CREATIVE_TEMP,
                    top_p=GUIDE_TOP_P,
                )
                md_out = try_md_from_text(raw_txt)
                if md_out is not None:
                    return _guide_json_response(md_out, "markdown_openai", norm_diag)
                print("Guía formato líneas (OpenAI): bloque EDUGEN incompleto.")
            except Exception as oa_exc:
                rest_err = str(oa_exc)
                print(f"OpenAI guía texto EDUGEN falló ({oa_exc})")

        if GEMINI_API_KEY:
            try:
                raw_txt = await gemini_rest_generate_plaintext(
                    markdown_full_prompt,
                    GUIDE_SYSTEM_INSTRUCTION_MD,
                    temperature=GUIDE_CREATIVE_TEMP,
                    top_p=GUIDE_TOP_P,
                )
                md_out = try_md_from_text(raw_txt)
                if md_out is not None:
                    return _guide_json_response(md_out, "markdown_gemini_rest", norm_diag)
                print("Guía formato líneas (Gemini REST): bloque EDUGEN incompleto.")
            except GeminiUsageBlockedError as quota_exc:
                qmsg = str(quota_exc)
                rest_err = f"{rest_err}; {qmsg}" if rest_err else qmsg
                if OPENAI_API_KEY:
                    try:
                        raw_txt = await openai_rest_generate_plaintext(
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

    # Intenta formato JSON
    if GUIDE_LLM_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise HTTPException(
                status_code=500,
                detail="GUIDE_LLM_PROVIDER=openai requiere OPENAI_API_KEY en backend/.env.",
            )
        try:
            parsed = await openai_rest_generate_json(
                user_prompt,
                GUIDE_SYSTEM_INSTRUCTION,
                temperature=GUIDE_CREATIVE_TEMP,
                top_p=GUIDE_TOP_P,
            )
            norm_diag.clear()
            pl = normalize_generated_guide(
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
                raise HTTPException(status_code=502, detail=f"OpenAI no generó la guía: {rest_err}") from oa_exc

    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="Falta GEMINI_API_KEY en backend/.env.")

    # Intenta Gemini REST
    try:
        parsed = await gemini_rest_generate_json(
            user_prompt,
            GUIDE_JSON_SCHEMA,
            GUIDE_SYSTEM_INSTRUCTION,
            temperature=GUIDE_CREATIVE_TEMP,
            top_p=GUIDE_TOP_P,
        )
        norm_diag.clear()
        pl = normalize_generated_guide(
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
                parsed = await openai_rest_generate_json(
                    user_prompt,
                    GUIDE_SYSTEM_INSTRUCTION,
                    temperature=GUIDE_CREATIVE_TEMP,
                    top_p=GUIDE_TOP_P,
                )
                norm_diag.clear()
                pl = normalize_generated_guide(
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

    # Fallback SDK legacy
    if not HAS_GENAI_SDK:
        raise HTTPException(
            status_code=502,
            detail=f"No se puede usar SDK legacy (google.generativeai no disponible). Error: {rest_err}",
        )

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
    last_error = rest_err or ""

    try:
        _legacy_gen_cfg = _GenCfg(
            temperature=GUIDE_CREATIVE_TEMP,
            top_p=GUIDE_TOP_P,
        )
    except Exception:
        _legacy_gen_cfg = None

    for model_name in _LEGACY_GENAI_MODELS:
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
                parsed = parse_json_object_from_llm_text(text)
                norm_diag.clear()
                pl = normalize_generated_guide(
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
            detail = "La clave de Gemini no es válida. Genera una API key de Google AI Studio y actualiza backend/.env."
        else:
            detail = f"Error IA: {last_error[:300]}"
    raise HTTPException(status_code=502, detail=detail)


@router.post("/generate-extra-page")
async def generate_extra_page(request_data: ExtraPageRequest, request: Request):
    """Genera una página extra NEEP de refuerzo."""
    user = request.session.get("user")
    if not user:
        raise HTTPException(status_code=401, detail="No autenticado")

    concept = (request_data.guide or {}).get("concept", "tema")
    grade_level = (request_data.guide or {}).get("gradeLevel", "---")
    hint = (request_data.userHint or "").strip()

    if not GEMINI_API_KEY and not (GUIDE_LLM_PROVIDER == "openai" and OPENAI_API_KEY):
        return default_extra_page(concept, grade_level)

    user_prompt = (
        f"""Concepto: {concept}
Nivel: {grade_level}
Indicación del docente: {hint or "Sin indicación adicional"}

Genera UNA hoja extra NEEP de refuerzo: título y subtítulo motivadores, instrucción breve, y 2–3 bloques con texto en español claro.
Cada bloque incluye "prompt" en inglés para ilustración educativa (sin texto dentro de la imagen)."""
    )

    if GUIDE_LLM_PROVIDER == "openai" and OPENAI_API_KEY:
        try:
            parsed = await openai_rest_generate_json(
                user_prompt,
                GUIDE_SYSTEM_INSTRUCTION,
                temperature=GUIDE_CREATIVE_TEMP,
                top_p=GUIDE_TOP_P,
            )
            fallback = default_extra_page(concept, grade_level)
            merged = dict(fallback)
            if isinstance(parsed, dict):
                merged.update(parsed)
            if not isinstance(merged.get("blocks"), list) or not merged["blocks"]:
                merged["blocks"] = fallback["blocks"]
            return merged
        except Exception as oa_exc:
            print(f"Extra page OpenAI falló ({oa_exc}); probando Gemini.")
            if not GEMINI_API_KEY:
                return default_extra_page(concept, grade_level)

    try:
        parsed = await gemini_rest_generate_json(
            user_prompt,
            None,
            GUIDE_SYSTEM_INSTRUCTION,
            temperature=GUIDE_CREATIVE_TEMP,
            top_p=GUIDE_TOP_P,
        )
        fallback = default_extra_page(concept, grade_level)
        merged = dict(fallback)
        if isinstance(parsed, dict):
            merged.update(parsed)
        if not isinstance(merged.get("blocks"), list) or not merged["blocks"]:
            merged["blocks"] = fallback["blocks"]
        return merged
    except GeminiUsageBlockedError:
        if OPENAI_API_KEY:
            try:
                parsed = await openai_rest_generate_json(
                    user_prompt,
                    GUIDE_SYSTEM_INSTRUCTION,
                    temperature=GUIDE_CREATIVE_TEMP,
                    top_p=GUIDE_TOP_P,
                )
                fallback = default_extra_page(concept, grade_level)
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

    if not HAS_GENAI_SDK:
        return default_extra_page(concept, grade_level)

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
            fallback = default_extra_page(concept, grade_level)
            merged = dict(fallback)
            if isinstance(parsed, dict):
                merged.update(parsed)
            if not isinstance(merged.get("blocks"), list) or not merged["blocks"]:
                merged["blocks"] = fallback["blocks"]
            return merged
        except Exception as inner_exc:
            print(f"Error extra page con {model_name}: {inner_exc}")
            continue

    return default_extra_page(concept, grade_level)
