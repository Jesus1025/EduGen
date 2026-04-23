"""
Funciones para llamar a LLM (Gemini REST, OpenAI) y parsear respuestas.
Soporta JSON estructurado y formato EDUGEN/markdown.
"""

import json
import re
import os
import httpx
import time
import secrets
import random
from typing import Optional, Tuple
from datetime import datetime, timezone, timedelta

# Configuración desde .env
GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_GUIDE_MODEL = os.getenv("OPENAI_GUIDE_MODEL", "gpt-4o").strip()
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1").strip().rstrip("/")
OPENAI_REST_READ_TIMEOUT = float(os.getenv("OPENAI_REST_READ_TIMEOUT", "120"))

GUIDE_LLM_PROVIDER = os.getenv("GUIDE_LLM_PROVIDER", "gemini").strip().lower()
GUIDE_OUTPUT_FORMAT = os.getenv("GUIDE_OUTPUT_FORMAT", "markdown").strip().lower()
GUIDE_CREATIVE_TEMP = float(os.getenv("GUIDE_CREATIVE_TEMP", "1.05"))
GUIDE_TOP_P = float(os.getenv("GUIDE_TOP_P", "0.95"))

GEMINI_REST_CONNECT_TIMEOUT = float(os.getenv("GEMINI_REST_CONNECT_TIMEOUT", "15"))
GEMINI_REST_READ_TIMEOUT = float(os.getenv("GEMINI_REST_READ_TIMEOUT", "120"))
GEMINI_REST_MAX_OUTPUT_TOKENS = int(os.getenv("GEMINI_REST_MAX_OUTPUT_TOKENS", "8192"))
GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "").strip()


class GeminiUsageBlockedError(RuntimeError):
    """Gemini rechazó por cuota, facturación o límite; reintentar otros modelos con la misma clave no ayuda."""


def gemini_http_usage_blocked(status_code: int, body: str) -> bool:
    """Detecta respuestas de Gemini que indican bloqueo por uso o billing (p. ej. 429 prepayment)."""
    text = (body or "").strip()
    low = text.lower()
    if status_code == 429:
        return True
    if "prepayment credits are depleted" in low:
        return True
    if "quota exceeded" in low or "resource_exhausted" in low or "resource has been exhausted" in low:
        return True
    if status_code == 403 and ("billing" in low or "quota" in low):
        return True
    try:
        data = json.loads(text)
        err = data.get("error") if isinstance(data, dict) else None
        if isinstance(err, dict):
            if str(err.get("status", "")).upper() == "RESOURCE_EXHAUSTED":
                return True
            if err.get("code") == 429:
                return True
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return False


_DEFAULT_GEMINI_TEXT_MODELS = (
    "gemini-3.1-pro-preview,gemini-3-flash-preview,gemini-3.1-flash-lite-preview,"
    "gemini-2.5-pro,gemini-2.5-flash,gemini-2.0-flash"
)

_GEMINI_TEXT_MODELS_SKIP = frozenset(
    {
        "gemini-1.5-pro",
        "gemini-1.5-flash",
        "gemini-1.5-flash-8b",
        "gemini-pro",
    }
)

_LEGACY_GENAI_MODELS = [
    "gemini-3.1-pro-preview",
    "gemini-3-flash-preview",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
]


def _gemini_text_models() -> list[str]:
    """Lista de modelos Gemini a intentar, en orden."""
    raw = os.getenv("GEMINI_TEXT_MODELS", _DEFAULT_GEMINI_TEXT_MODELS)
    seen: set[str] = set()
    out: list[str] = []
    for part in str(raw).split(","):
        m = part.strip()
        if not m or m in seen:
            continue
        if m in _GEMINI_TEXT_MODELS_SKIP:
            print(f"WARN: GEMINI_TEXT_MODELS omite '{m}' (no disponible o 404 en v1beta).")
            continue
        seen.add(m)
        out.append(m)
    if not out:
        return [x.strip() for x in _DEFAULT_GEMINI_TEXT_MODELS.split(",") if x.strip()]
    return out


def parse_json_object_from_llm_text(text: str) -> dict:
    """Extrae JSON de markdown, strings anidados, etc."""
    t = (text or "").strip()
    if "```json" in t:
        t = t.split("```json")[1].split("```")[0]
    elif "```" in t:
        t = t.split("```")[1].split("```")[0]
    parsed: any = json.loads(t.strip())
    depth = 0
    while isinstance(parsed, str) and depth < 4:
        parsed = json.loads(parsed.strip())
        depth += 1
    return parsed


def apply_gemini_thinking_if_gemini3(cfg: dict, model: str) -> None:
    """Aplica extended thinking a modelos Gemini 3.x si está configurado."""
    if not GEMINI_THINKING_LEVEL:
        return
    m = model.lower()
    if not m.startswith("gemini-3"):
        return
    cfg["thinkingConfig"] = {"thinkingLevel": GEMINI_THINKING_LEVEL}


async def openai_rest_generate_json(
    user_text: str,
    system_instruction: Optional[str] = None,
    temperature: float = 1.0,
    top_p: Optional[float] = None,
) -> dict:
    """Llama a OpenAI con modo JSON."""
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
        return parse_json_object_from_llm_text(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"OpenAI JSON inválido: {exc}") from exc


async def gemini_rest_generate_json(
    user_text: str,
    response_schema: Optional[dict],
    system_instruction: Optional[str] = None,
    temperature: float = 0.95,
    top_p: Optional[float] = 0.95,
) -> dict:
    """Llama a Gemini REST con JSON schema."""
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
                apply_gemini_thinking_if_gemini3(cfg, model)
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


async def openai_rest_generate_plaintext(
    user_text: str,
    system_instruction: Optional[str] = None,
    temperature: float = 1.0,
    top_p: Optional[float] = None,
) -> str:
    """Llama a OpenAI en modo texto plano."""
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


async def gemini_rest_generate_plaintext(
    user_text: str,
    system_instruction: Optional[str] = None,
    temperature: float = 0.95,
    top_p: Optional[float] = 0.95,
) -> str:
    """Llama a Gemini REST en modo texto plano."""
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
            apply_gemini_thinking_if_gemini3(cfg, model)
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
