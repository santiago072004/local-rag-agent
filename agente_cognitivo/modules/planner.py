def plan(question: str):
    q = question.lower()
    topics = []
    intents = {
        "compare": any(k in q for k in ["compar", "vs", "versus", "contra"]),
        "plot": any(k in q for k in ["graf", "visual", "plot", "barra", "línea", "linea", "chart"]),
        "nutrition": any(k in q for k in ["calor", "prote", "carbo", "grasa", "sodio", "azúcar", "azucar", "fibra"]),
        "best_price": any(k in q for k in ["mejor precio", "precio más bajo", "precio mas bajo", "más barato", "mas barato", "precio minimo", "precio mínimo"]),
        "best_quality": any(k in q for k in ["mejor calidad", "mayor calidad", "calidad alta", "mejor valor"]),
    }
    if any(k in q for k in ["receta", "preparar", "cocinar", "ingrediente"]):
        topics += ["recetas", "procedimientos", "ingredientes"]
    if intents["nutrition"]:
        topics += ["nutrición", "valor nutricional"]

    return {"question": question, "topics": topics, "intents": intents}