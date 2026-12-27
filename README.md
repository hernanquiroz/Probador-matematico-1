# Math Proof Checker

Aplicación Streamlit que lee un PDF con demostraciones matemáticas manuscritas,
segmenta los problemas y los evalúa en tandas de 10 usando la API gratuita de Groq.
Genera un PDF de reporte descargable con veredictos, errores localizados y correcciones.

## Características

- Extracción de texto + OCR por visión (Groq Vision) para páginas escaneadas.
- Segmentación híbrida: heurística regex + fallback con LLM.
- Evaluación por lotes de 10 problemas con control de rate limits.
- Reporte PDF descargable con estadísticas y detalle por problema.
- Verificación formal opcional con Lean 4 (solo local, no en Streamlit Cloud).

## Instalación local

```bash
git clone https://github.com/tu-usuario/math-proof-checker.git
cd math-proof-checker
python -m venv .venv && source .venv/bin/activate   # Linux/macOS
pip install -r requirements.txt
streamlit run app.py
