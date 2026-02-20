import os

def retrieve_from_file(filepath, question):
    """
    Busca una receta en un archivo .txt por nombre o por ingrediente.
    Devuelve una lista de bloques que coinciden con la pregunta.
    """
    if not os.path.exists(filepath):
        return []

    with open(filepath, "r", encoding="utf-8") as f:
        contenido = f.read()

    bloques = contenido.split("===")
    resultados = []

    # 🔍 Limpieza de palabras comunes
    stopwords = {"dame", "quiero", "la", "el", "una", "de", "con", "por", "para", "me", "muéstrame", "receta", "ingredientes"}
    keywords = [kw for kw in question.lower().split() if kw not in stopwords]

    for bloque in bloques:
        if all(kw in bloque.lower() for kw in keywords):
            resultados.append(bloque.strip())

    return resultados


    # 🔍 Búsqueda más flexible por palabras clave
    keywords = question.lower().split()
    for bloque in bloques:
        if all(kw in bloque.lower() for kw in keywords):
            resultados.append(bloque.strip())

    return resultados


def format_recipe_block(block):
    """
    Recibe un bloque de receta y lo formatea en secciones:
    - Nombre de la receta
    - Ingredientes
    - Preparación
    """
    lines = block.splitlines()
    nombre = None
    ingredientes = []
    preparacion = []
    section = None

    for line in lines:
        line = line.strip()
        if line.startswith("HAMBURGUESA") or line.startswith("PIZZA") or line.startswith("SALCHIPAPAS") or line.startswith("PERRO"):
            nombre = line
        elif line.lower().startswith("ingredientes"):
            section = "ingredientes"
        elif line.lower().startswith("preparación"):
            section = "preparacion"
        else:
            if section == "ingredientes" and line:
                ingredientes.append(line)
            elif section == "preparacion" and line:
                preparacion.append(line)

    return {
        "nombre": nombre,
        "ingredientes": ingredientes,
        "preparacion": preparacion
    }
