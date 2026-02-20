import os
import re
import io
import json
from typing import List, Dict, Optional
import pdfplumber
import docx
import pandas as pd
from tqdm import tqdm
import chromadb
from chromadb.errors import ChromaError
from rank_bm25 import BM25Okapi
from config import (
    DATA_DIR, VECTOR_DB_DIR,
    MODELO_EMBEDDINGS, EMBEDDING_BACKEND,
    CHUNK_SIZE, CHUNK_OVERLAP, TOP_K
)
from .llm_utils import batch_embeddings, ollama_healthcheck
from sentence_transformers import SentenceTransformer

MANIFEST_PATH = os.path.join(VECTOR_DB_DIR, "manifest.json")
BM25_INDEX_PATH = os.path.join(VECTOR_DB_DIR, "bm25_chunks.json")

EXPECTED_HEADERS = ["ID","DESCRIPCION","PRECIOS","PROVEEDOR","CALIDAD","USO_POPULAR","RECOMENDADO","CATEGORIA_TECNICA"]

def _ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(VECTOR_DB_DIR, exist_ok=True)

def _list_files():
    return [
        f for f in os.listdir(DATA_DIR)
        if os.path.isfile(os.path.join(DATA_DIR, f))
        and f.lower().endswith((".pdf", ".docx", ".txt", ".csv"))
    ]

def _read_pdf(path: str) -> str:
    out = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            txt = page.extract_text() or ""
            out.append(txt)
    return "\n".join(out)

def _read_docx(path: str) -> str:
    d = docx.Document(path)
    return "\n".join(p.text for p in d.paragraphs)

def _read_txt(path: str) -> str:
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            with open(path, "r", encoding=enc, errors="strict") as f:
                return f.read()
        except Exception:
            continue
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def _try_pandas_read_csv(path: str) -> Optional[pd.DataFrame]:
    encodings = ("utf-8", "latin-1", "cp1252")
    seps = (",", ";", "\t", "|")
    for enc in encodings:
        # 1) intento explícito con coma
        try:
            df = pd.read_csv(path, encoding=enc, engine="python", sep=",", header=0, on_bad_lines="skip")
            if df is not None and not df.empty:
                return df
        except Exception:
            pass
        # 2) auto-separador (sep=None) para heurística
        try:
            df = pd.read_csv(path, encoding=enc, engine="python", sep=None, header=0, on_bad_lines="skip")
            if df is not None and not df.empty:
                return df
        except Exception:
            pass
        # 3) otros separadores comunes
        for sep in seps:
            try:
                df = pd.read_csv(path, encoding=enc, engine="python", sep=sep, header=0, on_bad_lines="skip")
                if df is not None and not df.empty:
                    return df
            except Exception:
                continue
    return None

def _manual_parse_csv(path: str) -> Optional[pd.DataFrame]:
    """
    Reconstruye un DataFrame cuando Pandas dejó todo en una sola columna.
    Asume separador coma, encabezados en la primera línea.
    """
    # Leer binario y decodificar tolerante
    raw = None
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            with open(path, "rb") as fb:
                raw = fb.read().decode(enc, errors="ignore")
            break
        except Exception:
            continue
    if raw is None:
        return None

    # Asegurar saltos de línea y dividir
    lines = [ln.strip() for ln in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n") if ln.strip()]

    if not lines:
        return None

    # Detectar encabezado
    header_line = lines[0]
    header_parts = [h.strip() for h in header_line.split(",")]
    # Si la primera línea no contiene 8 columnas, intentar limpiar BOM o re-split
    if len(header_parts) < 8 and header_line.startswith("\ufeff"):
        header_line = header_line.lstrip("\ufeff")
        header_parts = [h.strip() for h in header_line.split(",")]

    # Si aún no son 8 columnas, forzar encabezados esperados
    if len(header_parts) != 8:
        cols = EXPECTED_HEADERS
        data_lines = lines[1:] if lines[0].lower().startswith("id,") else lines
    else:
        cols = header_parts
        data_lines = lines[1:]

    rows = []
    for ln in data_lines:
        parts = [p.strip() for p in ln.split(",")]
        # Rellenar/truncar a 8 columnas
        if len(parts) < 8:
            parts = parts + [""] * (8 - len(parts))
        elif len(parts) > 8:
            parts = parts[:8]
        rows.append(parts)

    try:
        df = pd.DataFrame(rows, columns=cols)
        return df
    except Exception:
        return None

def _read_csv_df(path: str) -> Optional[pd.DataFrame]:
    """
    Lee el CSV de forma robusta y garantiza que tenga las 8 columnas esperadas.
    """
    df = _try_pandas_read_csv(path)
    if df is None or df.empty:
        df = _manual_parse_csv(path)
    else:
        # Si Pandas devolvió 1 sola columna, intentar reconstrucción manual
        if df.shape[1] == 1:
            manual = _manual_parse_csv(path)
            if manual is not None and not manual.empty:
                df = manual

    if df is None or df.empty:
        print(f"[retriever] No se pudo parsear CSV: {os.path.basename(path)}")
        return None

    # Normalizar encabezados a los esperados si coinciden por nombre (case-insensitive)
    cols_up = [str(c).strip().upper() for c in df.columns]
    mapping = {}
    for i, cu in enumerate(cols_up):
        if cu in EXPECTED_HEADERS:
            mapping[df.columns[i]] = cu
    if mapping:
        df = df.rename(columns=mapping)

    # Si faltan columnas, intentar completar
    missing = [h for h in EXPECTED_HEADERS if h not in df.columns]
    if missing:
        # Si df tiene exactamente 8 columnas, asignarlas directamente a los esperados
        if df.shape[1] == 8:
            df.columns = EXPECTED_HEADERS
        else:
            # Rellenar columnas faltantes vacías
            for m in missing:
                df[m] = None

    # Reordenar
    df = df[[c for c in EXPECTED_HEADERS if c in df.columns]]

    return df

def _norm(s: str) -> str:
    s = str(s)
    s = s.replace("\n", " ").strip()
    return s

def _csv_rows_as_docs(path: str) -> List[Dict]:
    """
    Convierte cada fila del CSV en un 'documento' semiestructurado para el RAG.
    Formato:
    DESCRIPCION | PROVEEDOR | PRECIO: <PRECIOS> | CALIDAD: <CALIDAD> | CATEGORIA: <CATEGORIA_TECNICA>
    """
    df = _read_csv_df(path)
    if df is None or df.empty:
        return []

    # Garantizar columnas base
    for col in EXPECTED_HEADERS:
        if col not in df.columns:
            df[col] = None

    docs = []
    for i, row in df.iterrows():
        desc = _norm(row.get("DESCRIPCION", ""))
        precio = _norm(row.get("PRECIOS", ""))
        prov = _norm(row.get("PROVEEDOR", ""))
        cal = _norm(row.get("CALIDAD", ""))
        cat = _norm(row.get("CATEGORIA_TECNICA", ""))
        text = f"{desc} | {prov} | PRECIO: {precio} | CALIDAD: {cal} | CATEGORIA: {cat}"
        docs.append({"id": f"{os.path.basename(path)}-row-{i}", "text": text, "source": os.path.basename(path)})
    return docs

def _clean_text(s: str) -> str:
    s = re.sub(r"\s+\n", "\n", s)
    s = re.sub(r"\n\s+", "\n", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()

def _chunk_text(text: str) -> List[Dict]:
    text = _clean_text(text)
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunks.append({"text": text[start:end]})
        if end == len(text):
            break
        start = max(0, end - CHUNK_OVERLAP)
    return chunks

def _build_chunk_list():
    files = _list_files()
    all_docs = []
    idx = 0
    for fn in tqdm(files, desc="Procesando archivos"):
        path = os.path.join(DATA_DIR, fn)
        if fn.lower().endswith(".csv"):
            docs = _csv_rows_as_docs(path)
            for d in docs:
                all_docs.append({"id": d["id"], "text": d["text"], "source": d["source"]})
        else:
            raw = ""
            if fn.lower().endswith(".pdf"):
                raw = _read_pdf(path)
            elif fn.lower().endswith(".docx"):
                raw = _read_docx(path)
            elif fn.lower().endswith(".txt"):
                raw = _read_txt(path)
            if not raw:
                continue
            for ch in _chunk_text(raw):
                all_docs.append({"id": f"{fn}-{idx}", "text": ch["text"], "source": fn})
                idx += 1
    return all_docs

def _save_manifest(provider, model):
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump({"provider": provider, "model": model}, f, indent=2)

def _load_manifest():
    if not os.path.exists(MANIFEST_PATH):
        return None
    try:
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def _save_bm25_chunks(chunks):
    with open(BM25_INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)

def _load_bm25_chunks():
    if not os.path.exists(BM25_INDEX_PATH):
        return []
    with open(BM25_INDEX_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def _build_bm25(chunks):
    _save_bm25_chunks(chunks)
    try:
        client = chromadb.PersistentClient(path=VECTOR_DB_DIR)
        client.delete_collection("rag_docs")
    except Exception:
        pass
    _save_manifest("bm25", "rank-bm25")

def _retrieve_bm25(question: str, top_k: int):
    chunks = _load_bm25_chunks()
    if not chunks:
        return []
    def tok(s: str):
        return re.findall(r"\w+", s.lower(), flags=re.UNICODE)
    corpus = [tok(c["text"]) for c in chunks]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(tok(question))
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [{"text": chunks[i]["text"], "source": chunks[i]["source"]} for i in order]

def _build_embeddings_ollama(chunks):
    texts = [c["text"] for c in chunks]
    embeddings = batch_embeddings(MODELO_EMBEDDINGS, texts)
    client = chromadb.PersistentClient(path=VECTOR_DB_DIR)
    try:
        client.delete_collection("rag_docs")
    except Exception:
        pass
    collection = client.create_collection("rag_docs")
    ids = [c.get("id") or str(i) for i, c in enumerate(chunks)]
    metas = [{"source": c["source"]} for c in chunks]
    collection.add(ids=ids, documents=texts, metadatas=metas, embeddings=embeddings)
    _save_manifest("ollama", MODELO_EMBEDDINGS)

def _build_embeddings_sbert(chunks):
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True).tolist()
    client = chromadb.PersistentClient(path=VECTOR_DB_DIR)
    try:
        client.delete_collection("rag_docs")
    except Exception:
        pass
    collection = client.create_collection("rag_docs")
    ids = [c.get("id") or str(i) for i, c in enumerate(chunks)]
    metas = [{"source": c["source"]} for c in chunks]
    collection.add(ids=ids, documents=texts, metadatas=metas, embeddings=embeddings)
    _save_manifest("sbert", "all-MiniLM-L6-v2")

def build_vector_db(force: bool = False):
    _ensure_dirs()
    chunks = _build_chunk_list()
    if not chunks:
        return
    if not force and _load_manifest() is not None:
        return

    backend = EMBEDDING_BACKEND.lower()
    if backend == "bm25":
        _build_bm25(chunks)
        return

    if backend == "ollama":
        if not ollama_healthcheck():
            raise RuntimeError("Ollama no responde en OLLAMA_BASE_URL.")
        _build_embeddings_ollama(chunks)
        return

    if backend == "sbert":
        _build_embeddings_sbert(chunks)
        return

    # auto: ollama -> sbert -> bm25
    if ollama_healthcheck():
        try:
            _build_embeddings_ollama(chunks)
            return
        except Exception:
            pass
    try:
        _build_embeddings_sbert(chunks)
        return
    except Exception:
        _build_bm25(chunks)

def retrieve(question: str, plan: Dict, top_k: int = TOP_K) -> List[Dict]:
    _ensure_dirs()
    manifest = _load_manifest()
    if manifest is None:
        build_vector_db(force=True)
        manifest = _load_manifest()
        if manifest is None:
            return []

    provider = manifest.get("provider", "bm25")
    if provider == "bm25":
        return _retrieve_bm25(question, top_k)

    client = chromadb.PersistentClient(path=VECTOR_DB_DIR)
    try:
        collection = client.get_collection("rag_docs")
    except ChromaError:
        return []

    # Embed de la query según provider
    if provider == "ollama":
        from .llm_utils import ollama_embedding
        q_embed = ollama_embedding(manifest["model"], question)
        res = collection.query(query_embeddings=[q_embed], n_results=top_k)
    elif provider == "sbert":
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        q_embed = model.encode([question])[0].tolist()
        res = collection.query(query_embeddings=[q_embed], n_results=top_k)
    else:
        return _retrieve_bm25(question, top_k)

    docs = []
    for text, meta in zip(res.get("documents", [[]])[0], res.get("metadatas", [[]])[0]):
        docs.append({"text": text, "source": meta.get("source", "desconocido")})
    return docs