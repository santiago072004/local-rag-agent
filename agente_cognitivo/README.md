🧠 Agente Cognitivo RAG Local
📌 Descripción

Este proyecto implementa un Agente Cognitivo basado en arquitectura RAG (Retrieval-Augmented Generation) completamente local.
Permite combinar recuperación de información desde documentos con generación de respuestas usando modelos de lenguaje ejecutados en el propio equipo.

El sistema funciona sin depender de APIs externas y puede realizar análisis de datos y generación de visualizaciones.

🚀 Funcionalidades

Recuperación de información desde archivos PDF, DOCX, TXT y CSV

Generación de respuestas usando modelos LLM locales

Embeddings locales para búsqueda semántica

Sistema de fallback automático si fallan los embeddings

Análisis estructurado de datos

Generación automática de gráficas

Interfaz web interactiva

🏗 Arquitectura

El flujo del sistema es el siguiente:

El usuario realiza una pregunta en la interfaz.

El sistema recupera información relevante desde los documentos (RAG).

Se generan embeddings para búsqueda semántica.

El modelo de lenguaje genera la respuesta final.

Si es necesario, se ejecuta análisis o generación de gráficos.

⚙️ Requisitos

Python 3.9 o superior

Ollama instalado y ejecutándose en http://localhost:11434

Modelos necesarios
ollama pull qwen2:1.5b
ollama pull nomic-embed-text

Opcional:

ollama pull mxbai-embed-large
📦 Instalación
pip install -r requirements.txt
▶️ Ejecución
python -m streamlit run app.py

Pasos de uso:

Colocar los documentos en la carpeta data/

Presionar Reconstruir índice

Realizar preguntas desde la interfaz

🔧 Configuración

El archivo config.py permite modificar:

Modelo de generación

Modelo de embeddings

Backend de embeddings (auto, ollama, sbert, bm25)

Tamaño de fragmentos (chunking)

Parámetros de recuperación

🔄 Sistema de Fallback

El sistema garantiza funcionamiento continuo mediante:

Embeddings con Ollama

Fallback a SentenceTransformers

Fallback final a búsqueda BM25

Esto permite que el agente opere incluso si los embeddings locales no están disponibles.

📂 Estructura del Proyecto
agente_cognitivo/
│
├── app.py
├── config.py
├── modules/
├── data/
└── requirements.txt
🎯 Objetivo del Proyecto

Desarrollar un agente cognitivo local que combine:

Recuperación de información

Generación de lenguaje natural

Análisis de datos

Visualización

Arquitectura modular y extensible