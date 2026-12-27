
"""
Evaluación de demostraciones matemáticas con la API de Groq.
Versión con presupuesto de tokens, sub-división automática de lotes,
detección de 413 y truncado de problemas individuales gigantes.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable

from groq import Groq

EVAL_MODEL_DEFAULT = "openai/gpt-oss-120b"

# --- Presupuesto de tokens (plan gratuito) ---
MODEL_TPM_LIMIT = 8000                # tokens por minuto de gpt-oss-120b
SAFETY_MARGIN = 0.85                  # usar solo 85% del TPM
SYSTEM_PROMPT_TOKENS = 400            # estimación del system prompt
PER_PROBLEM_RESPONSE_TOKENS = 450     # estimación de tokens de salida por problema
CHARS_PER_TOKEN = 3.0                 # conservador para LaTeX

SYSTEM_PROMPT = """Eres un profesor de matemáticas experto. Recibirás varias demostraciones
manuscritas (transcritas a texto/LaTeX). Para cada una debes decidir si es correcta.

Devuelve EXCLUSIVAMENTE un JSON válido con esta forma:
{
  "resultados": [
    {
      "id": <int>,
      "veredicto": "correcto" | "incorrecto" | "incompleto",
      "linea_error": "<paso o línea donde está el error, o null>",
      "explicacion": "<por qué es incorrecto, o null>",
      "correccion": "<cómo corregirlo, o null>",
      "confianza": <float entre 0 y 1>
    }
  ]
}

Reglas:
- Si la demostración es correcta: veredicto="correcto", linea_error=null, explicacion=null, correccion=null.
- Si falta un paso crítico: veredicto="incompleto", explica qué falta.
- Si hay un error lógico/algebraico: veredicto="incorrecto", localiza el paso exacto.
- Sé estricto pero justo. No inventes errores.
- No añadas texto fuera del JSON."""


# --------------------------------------------------------------------------- #
# Estimación de tokens
# --------------------------------------------------------------------------- #

def estimate_tokens(text: str) -> int:
    """Aproximación conservadora (1 token ≈ 3 chars en LaTeX)."""
    return max(1, int(len(text) / CHARS_PER_TOKEN))


def estimate_batch_tokens(batch: list[dict]) -> int:
    """Tokens totales estimados que consume evaluar el lote (entrada + salida)."""
    input_tokens = SYSTEM_PROMPT_TOKENS
    for p in batch:
        input_tokens += estimate_tokens(p["content"])
    output_tokens = PER_PROBLEM_RESPONSE_TOKENS * len(batch)
    return input_tokens + output_tokens


# --------------------------------------------------------------------------- #
# Truncado de problemas individuales que exceden el TPM
# --------------------------------------------------------------------------- #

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


# --------------------------------------------------------------------------- #
# Sub-división de lotes que exceden el presupuesto
# --------------------------------------------------------------------------- #

def split_batch_by_tokens(
    batch: list[dict],
    max_tokens: int | None = None,
) -> list[list[dict]]:
    """
    Divide un lote en sub-lotes que respetan el presupuesto de tokens.
    Si un solo problema excede el presupuesto, se queda solo en su sub-lote
    (se intentará; si falla, se truncará en _evaluate_sub_batch).
    """
    if max_tokens is None:
        max_tokens = int(MODEL_TPM_LIMIT * SAFETY_MARGIN) - SYSTEM_PROMPT_TOKENS

    sub_batches: list[list[dict]] = []
    current: list[dict] = []
    current_tokens = 0

    for p in batch:
        p_tokens = estimate_tokens(p["content"]) + PER_PROBLEM_RESPONSE_TOKENS
        if current and current_tokens + p_tokens > max_tokens:
            sub_batches.append(current)
            current = []
            current_tokens = 0
        current.append(p)
        current_tokens += p_tokens

    if current:
        sub_batches.append(current)

    return sub_batches


# --------------------------------------------------------------------------- #
# Detección y helpers
# --------------------------------------------------------------------------- #

def _is_rate_limit_413(exc: Exception) -> bool:
    s = str(exc)
    return (
        "413" in s
        or "rate_limit_exceeded" in s
        or "Request too large" in s
    )


def _default_error(pid: int, reason: str) -> dict:
    return {
        "id": pid,
        "veredicto": "error_evaluacion",
        "linea_error": None,
        "explicacion": f"No se pudo evaluar: {reason}",
        "correccion": None,
        "confianza": 0.0,
    }


def _call_llm(
    batch: list[dict],
    groq_client: Groq,
    model: str,
    max_tokens: int,
) -> list[dict]:
    """Una sola llamada al LLM. No maneja reintentos."""
    user_msg = "Evalúa las siguientes demostraciones:\n" + "".join(
        f"\n### Problema {p['id']}\n{p['content']}\n" for p in batch
    )
    response = groq_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
        max_tokens=max_tokens,
    )
    data = json.loads(response.choices[0].message.content)
    results = data.get("resultados") or data.get("results") or []
    by_id = {r["id"]: r for r in results if "id" in r}
    return [
        by_id.get(p["id"], _default_error(p["id"], "sin_respuesta"))
        for p in batch
    ]


# --------------------------------------------------------------------------- #
# Evaluación con sub-división recursiva
# --------------------------------------------------------------------------- #

def _evaluate_sub_batch(
    batch: list[dict],
    groq_client: Groq,
    model: str,
) -> list[dict]:
    """
    Evalúa un sub-lote. Si recibe 413 y hay >1 problema, lo divide en mitades.
    Si es 1 solo problema y aún así 413, lo trunca y reintenta una vez.
    """
    response_budget = max(1024, PER_PROBLEM_RESPONSE_TOKENS * len(batch) + 512)

    try:
        return _call_llm(batch, groq_client, model, max_tokens=response_budget)
    except Exception as exc:  # noqa: BLE001
        if not _is_rate_limit_413(exc):
            # Error no relacionado con tamaño: marcar todos y salir
            return [_default_error(p["id"], str(exc)) for p in batch]

        # 413 con más de un problema → dividir en mitades
        if len(batch) > 1:
            mid = len(batch) // 2
            left = _evaluate_sub_batch(batch[:mid], groq_client, model)
            time.sleep(3.0)
            right = _evaluate_sub_batch(batch[mid:], groq_client, model)
            return left + right

        # 413 con un solo problema → truncar y reintentar
        p = batch[0]
        max_tokens_for_content = (
            int(MODEL_TPM_LIMIT * SAFETY_MARGIN) - SYSTEM_PROMPT_TOKENS - 1000
        )
        truncated, was_truncated = truncate_for_budget(
            p["content"], max_tokens=max_tokens_for_content
        )
        if was_truncated:
            p_trunc = {"id": p["id"], "content": truncated}
            try:
                result = _call_llm(
                    [p_trunc], groq_client, model, max_tokens=1024
                )
                existing = result[0].get("explicacion") or ""
                result[0]["explicacion"] = (
                    "[NOTA: el problema original excedía el TPM del modelo. "
                    "Se truncó el contenido; el veredicto puede ser parcial.] "
                    + existing
                )
                return result
            except Exception as exc2:  # noqa: BLE001
                return [
                    _default_error(
                        p["id"], f"413 incluso tras truncar: {exc2}"
                    )
                ]

        # No se puede truncar (ya es más corto que el presupuesto pero falla)
        return [_default_error(p["id"], str(exc))]


def evaluate_batch(
    batch: list[dict],
    groq_client: Groq,
    model: str = EVAL_MODEL_DEFAULT,
) -> list[dict]:
    """
    Evalúa un lote. Si excede el presupuesto de tokens, lo sub-divide
    antes de llamar al LLM.
    """
    budget = int(MODEL_TPM_LIMIT * SAFETY_MARGIN) - SYSTEM_PROMPT_TOKENS
    sub_batches = split_batch_by_tokens(batch, max_tokens=budget)

    all_results: list[dict] = []
    for sub in sub_batches:
        all_results.extend(_evaluate_sub_batch(sub, groq_client, model))
        if len(sub_batches) > 1:
            # Pausa entre sub-lotes para no agotar RPM
            time.sleep(3.0)
    return all_results


# --------------------------------------------------------------------------- #
# Orquestador principal
# --------------------------------------------------------------------------- #

def process_all_problems(
    problems: list[dict],
    api_key: str,
    batch_size: int = 10,
    model: str = EVAL_MODEL_DEFAULT,
    sleep_between_batches: float = 6.5,
    progress_callback: Callable[[float], None] | None = None,
) -> list[dict]:
    """
    Procesa todos los problemas en tandas, con sub-división automática
    de los lotes que excedan el TPM del modelo.
    """
    client = Groq(api_key=api_key)
    total = len(problems)
    all_results: list[dict] = []

    for start in range(0, total, batch_size):
        batch = problems[start : start + batch_size]
        results = evaluate_batch(batch, client, model=model)
        all_results.extend(results)

        if progress_callback:
            progress_callback(min((start + len(batch)) / total, 1.0))

        is_last = start + batch_size >= total
        if not is_last and sleep_between_batches > 0:
            time.sleep(sleep_between_batches)

    return all_results


# --------------------------------------------------------------------------- #
# Re-procesar SOLO los fallidos (sin perder los resultados válidos)
# --------------------------------------------------------------------------- #

def reprocess_failed(
    problems: list[dict],
    previous_results: list[dict],
    api_key: str,
    batch_size: int = 10,
    model: str = EVAL_MODEL_DEFAULT,
    progress_callback: Callable[[float], None] | None = None,
) -> list[dict]:
    """
    Re-evalúa únicamente los problemas cuyo veredicto fue 'error_evaluacion'.
    Conserva intactos los resultados correctos/incorrectos/incompletos.
    """
    failed_ids = {
        r["id"]
        for r in previous_results
        if r.get("veredicto") == "error_evaluacion"
    }
    failed_problems = [p for p in problems if p["id"] in failed_ids]
    ok_results = [
        r
        for r in previous_results
        if r.get("veredicto") != "error_evaluacion"
    ]

    if not failed_problems:
        return previous_results

    new_results = process_all_problems(
        failed_problems,
        api_key,
        batch_size=batch_size,
        model=model,
        progress_callback=progress_callback,
    )
    return sorted(ok_results + new_results, key=lambda r: r["id"])
