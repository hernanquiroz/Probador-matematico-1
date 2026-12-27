"""
Evaluación de demostraciones matemáticas con la API de Groq.
Procesa en tandas de 10 respetando los rate limits.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable

from groq import Groq

EVAL_MODEL_DEFAULT = "openai/gpt-oss-120b"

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


def _build_user_message(batch: list[dict]) -> str:
    parts = ["Evalúa las siguientes demostraciones:\n"]
    for p in batch:
        parts.append(f"\n### Problema {p['id']}\n{p['content']}\n")
    return "".join(parts)


def evaluate_batch(
    batch: list[dict],
    groq_client: Groq,
    model: str = EVAL_MODEL_DEFAULT,
    max_retries: int = 2,
) -> list[dict]:
    """Evalúa una tanda de problemas y devuelve una lista alineada con el batch."""
    user_msg = _build_user_message(batch)
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            response = groq_client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=4096,
            )
            data = json.loads(response.choices[0].message.content)
            results = data.get("resultados") or data.get("results") or []
            by_id = {r["id"]: r for r in results if "id" in r}
            return [
                by_id.get(p["id"], _default_error(p["id"], "sin_respuesta"))
                for p in batch
            ]
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < max_retries:
                time.sleep(3 * (attempt + 1))

    return [_default_error(p["id"], str(last_exc)) for p in batch]


def _default_error(pid: int, reason: str) -> dict:
    return {
        "id": pid,
        "veredicto": "error_evaluacion",
        "linea_error": None,
        "explicacion": f"No se pudo evaluar: {reason}",
        "correccion": None,
        "confianza": 0.0,
    }


def process_all_problems(
    problems: list[dict],
    api_key: str,
    batch_size: int = 10,
    model: str = EVAL_MODEL_DEFAULT,
    sleep_between_batches: float = 6.5,
    progress_callback: Callable[[float], None] | None = None,
) -> list[dict]:
    """
    Procesa todos los problemas en tandas.
    `sleep_between_batches` respeta el límite ~10 RPM de Groq.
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
