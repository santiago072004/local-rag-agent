import os
import streamlit as st
from config import DATA_DIR, TOP_K, TEMPERATURE, EMBEDDING_BACKEND, MODELO_GENERACION, MODELO_EMBEDDINGS
from modules import planner, retriever, executor, reasoner, reporter, evaluator
from modules.llm_utils import ollama_healthcheck
from modules.recipe_retriever import retrieve_from_file, format_recipe_block   # 👈 nuevo import

st.set_page_config(page_title="Agente Cognitivo con RAG (Ollama)", layout="wide")
st.title("🤖 Agente Cognitivo con RAG (Local - Ollama)")

with st.sidebar:
    st.header("Base de Conocimiento")
    st.caption("Sube archivos o colócalos directamente en la carpeta 'data/'.")
    uploaded = st.file_uploader("Subir archivos (PDF, DOCX, TXT, CSV)", accept_multiple_files=True,
                                type=["pdf", "docx", "txt", "csv"])
    if uploaded:
        os.makedirs(DATA_DIR, exist_ok=True)
        for uf in uploaded:
            with open(os.path.join(DATA_DIR, uf.name), "wb") as f:
                f.write(uf.read())
        st.success("Archivos guardados en data/")

    if st.button("Reconstruir índice"):
        with st.spinner("Reconstruyendo índice (embeddings / BM25)..."):
            retriever.build_vector_db(force=True)
        st.success("Índice reconstruido.")

    st.markdown("---")
    st.subheader("Archivos en data/")
    os.makedirs(DATA_DIR, exist_ok=True)
    files = sorted(os.listdir(DATA_DIR))
    if not files:
        st.info("No hay archivos en data/.")
    else:
        for f in files:
            st.write(f"- {f}")

    st.markdown("---")
    st.subheader("Estado del backend")
    st.write(f"Ollama activo: {'✅' if ollama_healthcheck() else '❌'}")
    st.write(f"Backend embeddings: {EMBEDDING_BACKEND}")
    st.write(f"Modelo generación: {MODELO_GENERACION}")
    st.write(f"Modelo embeddings: {MODELO_EMBEDDINGS}")

st.subheader("Consulta")
colA, colB, colC = st.columns([3,1,1])
with colA:
    question = st.text_input("¿Cuál es tu pregunta?", placeholder="Ej: Dame la receta PIZZA DE SALCHICHA Y TOCINETA")
with colB:
    k = st.number_input("Top-K documentos", min_value=1, max_value=20, value=TOP_K)
with colC:
    temp = st.slider("Temperatura", min_value=0.0, max_value=1.0, value=TEMPERATURE, step=0.05)

if st.button("Ejecutar agente") and question:
    # 👇 Flujo especial para recetas
    if "receta" in question.lower() or "ingredientes" in question.lower():
        with st.spinner("Buscando receta en recetas.txt..."):
            docs = retrieve_from_file(os.path.join(DATA_DIR, "recetas.txt"), question)
            if not docs:
                st.warning("No encontré esa receta en recetas.txt.")
                st.stop()
            st.subheader("Receta encontrada")
            for d in docs:
                receta = format_recipe_block(d)
                st.markdown(f"### {receta['nombre']}")
                st.markdown("**Ingredientes:**")
                for ing in receta["ingredientes"]:
                    st.markdown(f"- {ing}")
                st.markdown("**Preparación:**")
                for paso in receta["preparacion"]:
                    st.markdown(f"1. {paso}")
    else:
        # 👇 Flujo normal de RAG para CSV y otros documentos
        with st.spinner("Planificando..."):
            plan = planner.plan(question)

        with st.spinner("Recuperando evidencia (RAG)..."):
            docs = retriever.retrieve(question, plan, top_k=int(k))
            if not docs:
                st.warning("No se recuperó evidencia de documentos. Agrega PDF/DOCX/TXT/CSV y reconstruye el índice.")
                st.stop()

        with st.spinner("Analizando CSV y generando comparaciones/gráficos..."):
            analysis = executor.execute(question, docs)

        with st.spinner("Generando respuesta..."):
            answer = reasoner.reason(question, docs, analysis)

        with st.spinner("Construyendo reporte..."):
            report = reporter.generate(question, answer, docs, analysis)
            verdict = evaluator.evaluate(report, question)

        st.markdown(report, unsafe_allow_html=True)

        if analysis.get("tables"):
            st.subheader("Tablas")
            for t in analysis["tables"]:
                st.markdown(f"**{t['title']}**")
                st.dataframe(t["dataframe"])

        if analysis.get("figures"):
            st.subheader("Gráficos")
            for figdict in analysis["figures"]:
                st.markdown(f"**{figdict['title']}**")
                st.plotly_chart(figdict["figure"], use_container_width=True)

        with st.expander("Depuración (opcional)"):
            st.json(analysis.get("debug", {}))

        st.info(f"Evaluación: {verdict}")
