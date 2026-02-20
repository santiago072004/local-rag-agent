import requests
from config import OLLAMA_BASE_URL, REQUEST_TIMEOUT

def ollama_chat(model: str, messages, temperature=0.15, top_p=0.9, max_tokens=700):
    """
    Envía conversación al endpoint /api/chat de Ollama.
    messages: lista de dicts [{"role":"system","content":"..."}, {"role":"user","content":"..."}]
    """
    url = f"{OLLAMA_BASE_URL}/api/chat"
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": max_tokens
        }
    }
    r = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    data = r.json()
    # Ollama devuelve 'message' final
    return data.get("message", {}).get("content", "")

def ollama_embedding(model: str, text: str):
    """
    Llama al endpoint /api/embeddings de Ollama para un solo texto.
    """
    url = f"{OLLAMA_BASE_URL}/api/embeddings"
    payload = {"model": model, "prompt": text}
    r = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    data = r.json()
    return data.get("embedding", [])

def batch_embeddings(model: str, texts, batch_size=16):
    out = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        for t in batch:
            vec = ollama_embedding(model, t)
            out.append(vec)
    return out

def ollama_healthcheck():
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        r.raise_for_status()
        return True
    except Exception:
        return False