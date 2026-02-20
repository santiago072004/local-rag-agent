from typing import List, Dict

def generate(question: str, answer: str, docs: List[Dict], analysis: Dict) -> str:
    sources_unique = []
    for d in docs:
        s = d.get("source", "desconocido")
        if s not in sources_unique:
            sources_unique.append(s)

    # Extrae un resumen corto de insights si hay
    insights = analysis.get("insights", {})
    insights_md = ""
    if insights:
        insights_md += "### Hallazgos de CSV (resumen)\n"
        for fname, block in insights.items():
            insights_md += f"- {fname}\n"
            if "mejor_precio" in block:
                mp = block["mejor_precio"]
                insights_md += f"  - Mejor precio: {mp.get('producto')} (marca: {mp.get('marca')}) — precio: {mp.get('precio')}, p/kg: {mp.get('precio_por_kg')}, p/L: {mp.get('precio_por_l')}\n"
            if "mejor_calidad" in block:
                mq = block["mejor_calidad"]
                insights_md += f"  - Mejor calidad: {mq.get('producto')} (marca: {mq.get('marca')}) — calidad: {mq.get('calidad')}\n"
            if "mejor_valor" in block:
                mv = block["mejor_valor"]
                insights_md += f"  - Mejor valor: {mv.get('producto')} (marca: {mv.get('marca')}) — índice: {mv.get('valor'):.4f}\n"

    report = f"""## Pregunta
{question}

## Respuesta
{answer}

{insights_md if insights_md else ""}## Evidencia (fragmentos)
"""
    for i, d in enumerate(docs, start=1):
        frag = d.get("text", "").strip()
        report += f"\n<details><summary>Fragmento {i} — {d.get('source','desconocido')}</summary>\n\n{frag}\n\n</details>\n"

    report += "\n## Fuentes\n"
    for s in sources_unique:
        report += f"- {s}\n"

    report += "\n## Análisis Interno\n"
    report += f"{ {k: v for k, v in analysis.items() if k not in ['figures', 'tables']} }"
    return report