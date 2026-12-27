
"""
Interfaz Streamlit para el corrector de demostraciones matemáticas.
Incluye reprocesamiento de fallidos sin perder resultados válidos.
"""

from __future__ import annotations

import datetime
import os
import tempfile
from typing import Any

import streamlit as st
from groq import Groq

from groq_evaluator import (
    EVAL_MODEL_DEFAULT,
    process_all_problems,
    reprocess_failed,
)
from lean_verifier import (
    generate_lean_from_natural,
    is_available as lean_available,
    verify_lean_code,
)
from pdf_processor import extract_text_from_pdf, segment_problems
from pdf_reporter import build_results_pdf

st.set_page_config(
    page_title="Math Proof Checker",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 Corrector de Demostraciones Matemáticas")
st.caption(
    "Sube un PDF con ~500 problemas manuscritos y evalúa su corrección en tandas de 10. "
    "Se genera un PDF de resultados descargable."
)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #

def _get_default_api_key() -> str:
    try:
        return st.secrets.get("GROQ_API_KEY", "")  # type: ignore[no-any-return]
    except Exception:  # noqa: BLE001
        return ""


with st.sidebar:
    st.header("⚙️ Configuración")

    default_key = _get_default_api_key()
    api_key = st.text_input(
        "Groq API Key",
        value=default_key,
        type="password",
        help="Gratuita en https://console.groq.com/keys",
    )
    if api_key:
        st.session_state["api_key"] = api_key

    batch_size = st.number_input(
        "Tamaño de lote",
        min_value=1,
        max_value=20,
        value=10,
        help="Cuántos problemas se envían juntos al LLM.",
    )
    model_eval = st.selectbox(
        "Modelo de evaluación",
        [EVAL_MODEL_DEFAULT, "qwen/qwen3-32b", "llama-3.3-70b-versatile"],
        index=0,
    )

    st.divider()
    lean_ok = lean_available()
    use_lean = st.checkbox(
        "Habilitar verificación con Lean 4",
        value=False,
        disabled=not lean_ok,
        help=(
            "Requiere Lean 4 instalado localmente. "
            "No funciona en Streamlit Cloud."
        )
        if not lean_ok
        else "Verifica formalmente tras la evaluación LLM.",
    )


# --------------------------------------------------------------------------- #
# Carga del PDF y extracción (solo una vez por archivo)
# --------------------------------------------------------------------------- #

uploaded = st.file_uploader("📄 Sube el PDF con los problemas", type=["pdf"])

if uploaded and api_key:
    file_hash = hash(uploaded.getvalue())

    # Si cambió el archivo, resetear el estado
    if st.session_state.get("file_hash") != file_hash:
        st.session_state["file_hash"] = file_hash
        st.session_state.pop("problems", None)
        st.session_state.pop("results", None)

    # Extracción + segmentación solo la primera vez que se ve este archivo
    if "problems" not in st.session_state:
        with st.spinner("Extrayendo texto y OCR del PDF..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded.getvalue())
                pdf_path = tmp.name
            try:
                client = Groq(api_key=api_key)
                full_text = extract_text_from_pdf(pdf_path, groq_client=client)
            finally:
                try:
                    os.unlink(pdf_path)
                except OSError:
                    pass

        if not full_text.strip():
            st.error("No se pudo extraer texto del PDF. ¿Está corrupto o protegido?")
            st.stop()

        with st.spinner("Segmentando problemas..."):
            problems = segment_problems(full_text, client)

        if not problems:
            st.error("No se detectaron problemas en el documento.")
            st.stop()

        st.session_state["problems"] = problems

    problems = st.session_state["problems"]
    st.success(f"Se detectaron **{len(problems)}** problemas.")

    n_batches = (len(problems) - 1) // int(batch_size) + 1
    st.info(
        f"Se procesarán en **{n_batches}** lotes de hasta {batch_size} problemas. "
        "Los lotes que excedan el TPM del modelo se sub-dividirán automáticamente."
    )

    if st.button("🚀 Iniciar evaluación", type="primary"):
        progress_bar = st.progress(0.0)
        status = st.empty()

        def on_progress(p: float) -> None:
            progress_bar.progress(p)
            status.text(f"Procesando... {int(p * 100)}%")

        results = process_all_problems(
            problems=problems,
            api_key=api_key,
            batch_size=int(batch_size),
            model=model_eval,
            progress_callback=on_progress,
        )

        st.session_state["results"] = results
        st.session_state["api_key"] = api_key
        status.text("✅ Evaluación completada")
        st.success("✅ Evaluación completada")

else:
    if not api_key:
        st.info("🔑 Introduce tu API key de Groq en la barra lateral para continuar.")
    else:
        st.info("📄 Sube un PDF para comenzar.")


# --------------------------------------------------------------------------- #
# Resultados
# --------------------------------------------------------------------------- #

if "results" in st.session_state and st.session_state["results"]:
    results: list[dict] = st.session_state["results"]
    problems: list[dict] = st.session_state.get("problems", [])

    stats = {
        "total": len(results),
        "correctos": sum(1 for r in results if r.get("veredicto") == "correcto"),
        "incorrectos": sum(1 for r in results if r.get("veredicto") == "incorrecto"),
        "incompletos": sum(1 for r in results if r.get("veredicto") == "incompleto"),
        "errores": sum(
            1
            for r in results
            if r.get("veredicto") not in ("correcto", "incorrecto", "incompleto")
        ),
    }

    st.divider()
    st.subheader("📊 Resumen")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total", stats["total"])
    col2.metric("✅ Correctos", stats["correctos"])
    col3.metric("❌ Incorrectos", stats["incorrectos"])
    col4.metric("⚠️ Incompletos", stats["incompletos"])
    col5.metric("🛑 Errores", stats["errores"])

    # ----------------------------------------------------------------------- #
    # Botón de reprocesar fallidos
    # ----------------------------------------------------------------------- #
    if stats["errores"] > 0:
        st.warning(
            f"Hay **{stats['errores']}** problemas con `error_evaluacion`. "
            "Puedes reprocesarlos sin perder los resultados ya válidos."
        )
        if st.button(
            f"🔄 Reprocesar los {stats['errores']} fallidos",
            type="secondary",
        ):
            api_key_local = st.session_state.get("api_key", api_key)
            if not api_key_local:
                st.error("Falta API key para reprocesar.")
            else:
                progress_bar = st.progress(0.0)
                status = st.empty()

                def on_reprocess_progress(p: float) -> None:
                    progress_bar.progress(p)
                    status.text(f"Reprocesando... {int(p * 100)}%")

                with st.spinner("Reprocesando fallidos..."):
                    fixed = reprocess_failed(
                        problems=problems,
                        previous_results=results,
                        api_key=api_key_local,
                        batch_size=int(batch_size),
                        model=model_eval,
                        progress_callback=on_reprocess_progress,
                    )
                st.session_state["results"] = fixed
                status.text("✅ Reprocesamiento completado")
                st.success(
                    "Reprocesamiento terminado. "
                    "Los resultados se actualizaron; puedes generar un nuevo PDF."
                )
                st.rerun()

    # ----------------------------------------------------------------------- #
    # Descargar PDF
    # ----------------------------------------------------------------------- #
    st.divider()
    st.subheader("📥 Descargar reporte")
    if st.button("Generar PDF de resultados"):
        with st.spinner("Generando PDF..."):
            pdf_bytes = build_results_pdf(results, problems, stats)
            fname = f"reporte_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
            st.download_button(
                label="⬇️ Descargar PDF",
                data=pdf_bytes,
                file_name=fname,
                mime="application/pdf",
            )
            st.success("PDF listo. Pulsa el botón para descargarlo.")

    # ----------------------------------------------------------------------- #
    # Detalle por problema
    # ----------------------------------------------------------------------- #
    st.divider()
    st.subheader("🔎 Detalle por problema")
    problems_map = {p["id"]: p for p in problems}

    for res in results:
        pid = res.get("id", "?")
        veredicto = res.get("veredicto", "desconocido")
        icon = {
            "correcto": "✅",
            "incorrecto": "❌",
            "incompleto": "⚠️",
        }.get(veredicto, "🛑")

        with st.expander(f"{icon} Problema {pid} — {veredicto}"):
            if res.get("linea_error"):
                st.error(f"**Error en:** {res['linea_error']}")
            if res.get("explicacion"):
                st.warning(f"**Explicación:** {res['explicacion']}")
            if res.get("correccion"):
                st.info(f"**Corrección sugerida:** {res['correccion']}")
            if res.get("confianza") is not None:
                try:
                    st.caption(f"Confianza: {int(float(res['confianza']) * 100)}%")
                except (TypeError, ValueError):
                    pass

            # Verificación Lean opcional
            if use_lean and lean_ok and veredicto in ("incorrecto", "incompleto"):
                st.divider()
                st.markdown("**🔬 Verificación formal (Lean 4)**")
                api_key_local = st.session_state.get("api_key", api_key)
                if not api_key_local:
                    st.warning("Falta API key para generar código Lean.")
                else:
                    with st.spinner("Generando código Lean..."):
                        proof_text = problems_map.get(pid, {}).get("content", "")
                        try:
                            lean_code = generate_lean_from_natural(
                                proof_text, Groq(api_key=api_key_local)
                            )
                            st.code(lean_code, language="lean")
                        except Exception as exc:  # noqa: BLE001
                            st.error(f"Error generando Lean: {exc}")
                            lean_code = ""

                    if lean_code and st.button(
                        f"Verificar con Lean", key=f"lean_{pid}"
                    ):
                        with st.spinner("Compilando en Lean..."):
                            lean_res = verify_lean_code(lean_code)
                        if lean_res.get("verified"):
                            st.success("✅ Verificado formalmente por Lean 4")
                        elif lean_res.get("error"):
                            st.error(f"❌ Error: {lean_res['error']}")
                        else:
                            st.error(
                                "❌ Lean reportó problemas. "
                                f"Messages: {lean_res.get('messages', [])[:5]}"
                            )
