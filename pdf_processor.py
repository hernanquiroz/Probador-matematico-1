"""
Lectura de PDFs (texto + OCR por visión) y segmentación en problemas individuales.
"""

from __future__ import annotations

import base64
import json
import re
from typing import Any

import fitz  # PyMuPDF


# --------------------------------------------------------------------------- #
# 1. Extracción de páginas
# --------------------------------------------------------------------------- #

def extract_pages(pdf_path: str, vision_threshold: int = 50, dpi: int = 200) -> list[dict]:
    """
    Devuelve una lista de páginas. Cada página es un dict:
      {
        "page_num": int,
        "text": str,
        "images_b64": list[str],
      }
    """
    doc = fitz.open(pdf_path)
    pages: list[dict] = []
    try:
        for i, page in enumerate(doc):
            text = page.get_text("text").strip()
            images_b64: list[str] = []
            if len(text) < vision_threshold:
                pix = page.get_pixmap(dpi=dpi)
                img_bytes = pix.tobytes("png")
                images_b64.append(base64.b64encode(img_bytes).decode("ascii"))
            pages.append(
                {
                    "page_num": i + 1,
                    "text": text,
                    "images_b64": images_b64,
                }
            )
    finally:
        doc.close()
    return pages


# --------------------------------------------------------------------------- #
# 2. OCR con visión (Groq) para páginas escaneadas
# --------------------------------------------------------------------------- #

VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"

VISION_PROMPT = (
    "Transcribe el contenido de esta página de problemas matemáticos manuscritos. "
    "Devuelve el texto tal cual, con las fórmulas en LaTeX. "
    "Mantén la numeración original de los problemas. "
    "No añadas explicaciones ni comentarios."
)


def transcribe_with_vision(images_b64: list[str], groq_client: Any) -> str:
    if not images_b64:
        return ""
    content: list[dict] = [{"type": "text", "text": VISION_PROMPT}]
    for img in images_b64:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{img}"},
            }
        )
    try:
        response = groq_client.chat.completions.create(
            model=VISION_MODEL,
            messages=[{"role": "user", "content": content}],
            temperature=0.1,
            max_tokens=2048,
        )
        return response.choices[0].message.content or ""
    except Exception as exc:  # noqa: BLE001
        return f"[ERROR_OCR: {exc}]"


# --------------------------------------------------------------------------- #
# 3. Pipeline: páginas -> texto unificado
# --------------------------------------------------------------------------- #

def extract_text_from_pdf(pdf_path: str, groq_client: Any | None = None) -> str:
    """
    Combina texto seleccionable y OCR por visión en un solo string.
    Si no se pasa groq_client, solo se usa el texto seleccionable.
    """
    pages = extract_pages(pdf_path)
    parts: list[str] = []
    for page in pages:
        text = page["text"]
        if page["images_b64"] and groq_client is not None:
            ocr_text = transcribe_with_vision(page["images_b64"], groq_client)
            if ocr_text and not ocr_text.startswith("[ERROR_OCR"):
                text = f"{text}\n{ocr_text}".strip() if text else ocr_text
        if text:
            parts.append(f"\n\n=== PÁGINA {page['page_num']} ===\n\n{text}")
    return "".join(parts)


# --------------------------------------------------------------------------- #
# 4. Segmentación en problemas individuales
# --------------------------------------------------------------------------- #

_PROBLEM_HEADER = re.compile(
    r"(?:^|\n)\s*(?:Problema|Ejercicio|Pregunta|Ej\.?)\s*(\d+)\s*[.:)\-]?\s*",
    re.IGNORECASE,
)

_NUMBERED_HEADER = re.compile(
    r"(?:^|\n)\s*(\d{1,4})\s*[.)\-]\s+(?=[A-ZÁÉÍÓÚÑ])",
)


def _split_by_regex(text: str, pattern: re.Pattern) -> list[dict]:
    matches = list(pattern.finditer(text))
    if not matches:
        return []
    problems: list[dict] = []
    for idx, m in enumerate(matches):
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        pid = int(m.group(1))
        content = text[start:end].strip()
        if content:
            problems.append({"id": pid, "content": content})
    return problems


def _segment_with_llm(
    text: str, groq_client: Any, chunk_size: int = 12000
) -> list[dict]:
    """Fallback: pide al LLM que divida el texto en problemas."""
    problems: list[dict] = []
    next_id = 1
    for i in range(0, len(text), chunk_size):
        chunk = text[i : i + chunk_size]
        prompt = (
            "Divide el siguiente texto en problemas matemáticos individuales. "
            "Devuelve SOLO un JSON con la forma:\n"
            '{"problems": [{"id": <int>, "content": "<texto del problema>"}]}\n'
            "Mantén la numeración original si existe; si no, numera secuencialmente.\n\n"
            f"TEXTO:\n{chunk}"
        )
        try:
            response = groq_client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=4096,
            )
            data = json.loads(response.choices[0].message.content)
            batch = data.get("problems", [])
            for p in batch:
                problems.append(
                    {
                        "id": next_id,
                        "content": str(p.get("content", "")).strip(),
                    }
                )
                next_id += 1
        except Exception as exc:  # noqa: BLE001
            problems.append(
                {
                    "id": next_id,
                    "content": f"[ERROR_SEGMENTACION: {exc}]\n{chunk[:500]}",
                }
            )
            next_id += 1
    return problems


def segment_problems(text: str, groq_client: Any) -> list[dict]:
    """
    Segmentación híbrida:
      1) Encabezados 'Problema N' / 'Ejercicio N' / 'Pregunta N'.
      2) Si no hay suficientes, encabezados numéricos '1. '.
      3) Si aún falla, fallback LLM.
    """
    problems = _split_by_regex(text, _PROBLEM_HEADER)
    if len(problems) >= 5:
        return _dedupe_ids(problems)

    numbered = _split_by_regex(text, _NUMBERED_HEADER)
    if len(numbered) >= 5:
        return _dedupe_ids(numbered)

    return _segment_with_llm(text, groq_client)


def _dedupe_ids(problems: list[dict]) -> list[dict]:
    """Garantiza IDs únicos por si el PDF repite numeración entre secciones."""
    seen: set[int] = set()
    out: list[dict] = []
    next_free = 1
    for p in problems:
        pid = p["id"]
        if pid in seen:
            while next_free in seen:
                next_free += 1
            pid = next_free
        seen.add(pid)
        out.append({"id": pid, "content": p["content"]})
    return out


# --------------------------------------------------------------------------- #
# 5. Truncado para presupuesto de tokens (usado por groq_evaluator)
# --------------------------------------------------------------------------- #

CHARS_PER_TOKEN = 3.0


def truncate_for_budget(
    content: str,
    max_tokens: int,
    chars_per_token: float = CHARS_PER_TOKEN,
) -> tuple[str, bool]:
    """
    Trunca el contenido a un máximo estimado de tokens.
    Preserva el inicio (enunciado) y el final (conclusión/QED).
    Retorna (contenido_truncado, fue_truncado).
    """
    max_chars = int(max_tokens * chars_per_token)
    if len(content) <= max_chars:
        return content, False

    marker = "\n\n[... CONTENIDO TRUNCADO POR LÍMITE DE TOKENS ...]\n\n"
    available = max_chars - len(marker)
    if available < 200:
        return content[:max_chars], True

    head_chars = int(available * 0.65)
    tail_chars = available - head_chars
    return content[:head_chars] + marker + content[-tail_chars:], True
