import os

# Directorios
DATA_DIR = "data"
VECTOR_DB_DIR = "vector_db"

# Ollama
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MODELO_GENERACION = os.getenv("MODELO_GENERACION", "qwen2:1.5b")
MODELO_EMBEDDINGS = os.getenv("MODELO_EMBEDDINGS", "nomic-embed-text")

# Embedding backend: auto | ollama | sbert | bm25
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "auto")

# RAG
TOP_K = int(os.getenv("TOP_K", "6"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "700"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))

# Generación
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "700"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.15"))
TOP_P = float(os.getenv("TOP_P", "0.9"))

# Tiempo de espera para requests a Ollama
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "120"))