def evaluate(report: str, question: str) -> str:
    ok = "Respuesta" in report and "Evidencia" in report and "Fuentes" in report
    return "Reporte válido ✅" if ok else "Reporte incompleto ⚠️"