from typing import List, Dict
from config import MODELO_GENERACION, TEMPERATURE, TOP_P, MAX_TOKENS
from .llm_utils import ollama_chat, ollama_healthcheck

def _fmt_money(x):
    try:
        if x is None or (isinstance(x, float) and (x != x)):
            return "N/D"
        return f"{float(x):,.0f}".replace(",", ".")
    except Exception:
        return str(x)

def _insights_to_text(insights: Dict) -> str:
    lines = []
    for fname, data in insights.items():
        lines.append(f"- Datos (CSV): {fname}")
        mp = data.get("mejor_precio")
        if mp:
            linea = f"  • Mejor precio [{mp.get('criterio')}]: {mp.get('producto')} (marca: {mp.get('marca')}) — precio: {_fmt_money(mp.get('precio'))}"
            pkg = mp.get("precio_por_kg"); pl = mp.get("precio_por_l")
            if isinstance(pkg, (int,float)) and pkg == pkg:
                linea += f", p/kg: {pkg:.2f}"
            if isinstance(pl, (int,float)) and pl == pl:
                linea += f", p/L: {pl:.2f}"
            lines.append(linea)
        mq = data.get("mejor_calidad")
        if mq:
            lines.append(f"  • Mejor calidad [{mq.get('criterio')}]: {mq.get('producto')} (marca: {mq.get('marca')}) — calidad: {mq.get('calidad')}")
        mv = data.get("mejor_valor")
        if mv:
            val = mv.get("valor")
            val_txt = f"{val:.4f}" if isinstance(val, (int,float)) else str(val)
            lines.append(f"  • Mejor valor [{mv.get('criterio')}]: {mv.get('producto')} (marca: {mv.get('marca')}) — índice: {val_txt}")
    return "\n".join(lines)

def _fallback_answer(question: str, analysis: Dict) -> str:
    insights = analysis.get("insights", {})
    if not insights:
        rows = analysis.get("debug", {}).get("rows_filtered", 0)
        return f"No hay hallazgos cuantitativos suficientes en el CSV para responder con precisión (filas consideradas: {rows}). Especifica mejor el producto/categoría/proveedor."
    parts = [
        "Respuesta basada en CSV (modo determinista):",
        _insights_to_text(insights),
        "Criterios: precio por kg o por L cuando hay tamaño en la descripción; si no, precio unitario. Calidad: 1–5."
    ]
    return "\n".join(parts)

def reason(question: str, docs: List[Dict], analysis: Dict) -> str:
    insights_text = _insights_to_text(analysis.get("insights", {})) if analysis else ""

    # Construir contexto desde los documentos (PDF, DOCX, TXT). Limitado para evitar timeouts.
    context_blocks = []
    for d in (docs or [])[:6]:
        frag = (d.get("text","") or "").strip()
        if not frag:
            continue
        context_blocks.append(f"[Fuente: {d.get('source','desconocido')}]\n{frag}")
    context = "\n\n".join(context_blocks) if context_blocks else "Sin fragmentos de documentos."

    # Si Ollama no está disponible, responde determinista
    if not ollama_healthcheck():
        return _fallback_answer(question, analysis)

    system_msg = (
        "Eres un asistente experto en compras, alimentos y recetas. "
        "Responde de forma breve, precisa y accionable usando SOLO: (1) hallazgos del CSV (precios reales) y (2) fragmentos del contexto (PDF). "
        "Si se pide 'mejor precio', 'mejor calidad' o 'mejor valor', usa los hallazgos del CSV y entrega el resultado con valores concretos (COP). "
        "Cita el PDF con [archivo.pdf] al final de oraciones basadas en él. Para el CSV indica que proviene de base_datos_productos.csv."
    )

    user_msg = f"""Pregunta:
{question}

Hallazgos del análisis (CSV):
{insights_text if insights_text else 'Sin hallazgos cuantitativos claros en CSV.'}

Contexto (documentos):
{context}

Instrucciones:
- Da un ganador claro (producto/marca) y el criterio utilizado.
- Incluye cifras numéricas (COP) y unitarios (kg/L) cuando existan.
- Si falta información, dilo y sugiere qué dato falta.
"""

    try:
        out = ollama_chat(
            model=MODELO_GENERACION,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg}
            ],
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_tokens=MAX_TOKENS
        )
        if not out or out.strip() == "":
            return _fallback_answer(question, analysis)
        return out
    except Exception:
        return _fallback_answer(question, analysis)