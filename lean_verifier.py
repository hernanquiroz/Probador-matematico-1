"""
Verificación formal OPCIONAL con Lean 4 vía `lean-interact`.
Requiere Lean 4 + Mathlib instalados localmente (elan).

En Streamlit Cloud no funciona: la dependencia `lean-interact` no está
en requirements.txt para no romper el deploy. Instálala solo en local:
    pip install lean-interact
"""

from __future__ import annotations

from typing import Any


def is_available() -> bool:
    try:
        import lean_interact  # noqa: F401
        return True
    except ImportError:
        return False


def generate_lean_from_natural(proof_text: str, groq_client: Any, model: str = "openai/gpt-oss-120b") -> str:
    """Sugerencia de autoformalización (NO garantizada)."""
    prompt = (
        "Traduce la siguiente demostración matemática a código Lean 4 válido.\n"
        "Incluye `import Mathlib` al inicio.\n"
        "Si no puedes formalizar algún paso, escribe `sorry` en su lugar.\n"
        "Devuelve SOLO el código Lean, sin explicaciones ni markdown.\n\n"
        f"DEMOSTRACIÓN:\n{proof_text}"
    )
    response = groq_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=2048,
    )
    return (response.choices[0].message.content or "").strip()


def verify_lean_code(lean_code: str) -> dict:
    """
    Compila el código con el REPL de Lean 4.
    Devuelve {verified, messages, sorries}.
    """
    if not is_available():
        return {
            "verified": False,
            "messages": [],
            "sorries": [],
            "error": "lean-interact no está instalado (solo disponible en local).",
        }

    try:
        from lean_interact import Command, LeanREPLConfig, LeanServer

        config = LeanREPLConfig(verbose=False)
        server = LeanServer(config)
        response = server.run(Command(cmd=lean_code))

        has_sorry = bool(getattr(response, "sorries", []))
        has_error = any(
            getattr(m, "severity", "") == "error"
            for m in getattr(response, "messages", [])
        )
        return {
            "verified": not has_error and not has_sorry,
            "messages": [getattr(m, "data", str(m)) for m in response.messages],
            "sorries": list(getattr(response, "sorries", [])),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "verified": False,
            "messages": [],
            "sorries": [],
            "error": str(exc),
        }
