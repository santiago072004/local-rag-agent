from typing import Dict, List, Tuple, Optional
import os
import re
import math
import numpy as np
import pandas as pd
import plotly.express as px
from config import DATA_DIR

# Columnas del dataset:
# ID, DESCRIPCION, PRECIOS, PROVEEDOR, CALIDAD, USO_POPULAR, RECOMENDADO, CATEGORIA_TECNICA

PRICE_SYNS = ["precio", "precios", "price", "costo", "coste", "pvp", "importe", "unitario"]
QUALITY_SYNS = ["calidad", "rating", "puntuacion", "puntuación", "score", "estrellas"]
NAME_SYNS = ["descripcion", "descripción", "producto", "nombre", "item", "alimento", "referencia", "presentacion", "presentación"]
BRAND_SYNS = ["proveedor", "marca", "brand"]
CAT_SYNS = ["categoria_tecnica", "categoria", "categoría", "categoria tecnica"]

CATEGORY_MAP = {
    "queso": "QUESOS",
    "quesos": "QUESOS",
    "aceite": "Aceite",
    "aceites": "Aceite",
    "embutido": "EMBUTIDOS",
    "embutidos": "EMBUTIDOS",
    "salsa": "SALSAS",
    "salsas": "SALSAS",
    "pan": "PAN",
    "harina": "HARINAS",
    "harinas": "HARINAS",
    "piña": "PIÑAS",
    "piñas": "PIÑAS",
    "refrigerado": "REFRIGERADOS",
    "refrigerados": "REFRIGERADOS",
    "empaque": "EMPAQUES",
    "empaques": "EMPAQUES",
    "empaquetado": "EMPAQUETADOS",
    "empaquetados": "EMPAQUETADOS",
    "chorizo": "CHORIZOS",

}

def _normalize(s: str) -> str:
    s = str(s)
    s = s.lower()
    s = s.replace("á","a").replace("é","e").replace("í","i").replace("ó","o").replace("ú","u").replace("ñ","n")
    s = re.sub(r"[^a-z0-9%.,:/\-\s@]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _read_csv_any(path: str) -> Optional[pd.DataFrame]:
    for enc in ["utf-8", "latin-1", "cp1252"]:
        for sep in [None, ",", ";", "\t", "|"]:
            try:
                if sep is None:
                    df = pd.read_csv(path, engine="python", encoding=enc)
                else:
                    df = pd.read_csv(path, sep=sep, engine="python", encoding=enc)
                if not df.empty:
                    return df
            except Exception:
                continue
    return None

def _load_main_csv() -> Optional[Tuple[str, pd.DataFrame]]:
    files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".csv")]
    if not files:
        return None
    files_sorted = sorted(files, key=lambda x: 0 if "base_datos_productos" in _normalize(x) else 1)
    for f in files_sorted:
        df = _read_csv_any(os.path.join(DATA_DIR, f))
        if df is not None and not df.empty:
            return f, df
    return None

def _find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    cols_norm = {_normalize(c): c for c in df.columns}
    for cnorm, corig in cols_norm.items():
        if any(_normalize(syn) in cnorm for syn in candidates):
            return corig
    return None

def _pick_name_col(df: pd.DataFrame) -> str:
    if "DESCRIPCION" in df.columns:
        return "DESCRIPCION"
    col = _find_col(df, NAME_SYNS)
    if col: return col
    object_cols = [c for c in df.columns if df[c].dtype == object]
    if object_cols:
        return max(object_cols, key=lambda c: df[c].astype(str).nunique())
    return df.columns[0]

def _pick_brand_col(df: pd.DataFrame) -> Optional[str]:
    if "PROVEEDOR" in df.columns:
        return "PROVEEDOR"
    return _find_col(df, BRAND_SYNS)

def _pick_category_col(df: pd.DataFrame) -> Optional[str]:
    if "CATEGORIA_TECNICA" in df.columns:
        return "CATEGORIA_TECNICA"
    return _find_col(df, CAT_SYNS)

def _pick_price_col(df: pd.DataFrame) -> Optional[str]:
    if "PRECIOS" in df.columns:
        return "PRECIOS"
    col = _find_col(df, PRICE_SYNS)
    if col: return col
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    for c in num_cols:
        if df[c].dropna().median() > 0:
            return c
    return None

def _pick_quality_col(df: pd.DataFrame) -> Optional[str]:
    if "CALIDAD" in df.columns:
        return "CALIDAD"
    return _find_col(df, QUALITY_SYNS)

def _extract_units_from_desc(desc: str) -> Tuple[Optional[float], Optional[float], bool]:
    """
    Retorna (kg, litros, por_kilo_flag). por_kilo_flag=True si el precio ya está por kilo.
    """
    if not isinstance(desc, str):
        return None, None, False
    s = _normalize(desc)
    kg, liters, por_kilo = None, None, False

    if re.search(r"\bpor\s+(kilo|kg)\b", s):
        por_kilo = True
        kg = 1.0

    m_g = re.findall(r"(\d+(?:[.,]\d+)?)\s*(g|gr|gra|gramo|gramos)\b", s)
    if m_g:
        try:
            g_total = float(m_g[-1][0].replace(",", "."))
            kg = g_total / 1000.0
        except Exception:
            pass

    m_kg = re.findall(r"(\d+(?:[.,]\d+)?)\s*(kg|kilo|kilos|kilogramo|kilogramos)\b", s)
    if m_kg:
        try:
            kg = float(m_kg[-1][0].replace(",", "."))
        except Exception:
            pass

    if "libra" in s:
        m_libra_gr = re.findall(r"libra\s*(\d+(?:[.,]\d+)?)\s*(g|gr|gra|gramos?)", s)
        if m_libra_gr:
            try:
                g_total = float(m_libra_gr[-1][0].replace(",", "."))
                kg = g_total / 1000.0
            except Exception:
                pass
        else:
            if kg is None:
                kg = 0.454

    m_ml = re.findall(r"(\d+(?:[.,]\d+)?)\s*(ml|mililitro|mililitros)\b", s)
    if m_ml:
        try:
            ml_total = float(m_ml[-1][0].replace(",", "."))
            liters = ml_total / 1000.0
        except Exception:
            pass

    m_l = re.findall(r"(\d+(?:[.,]\d+)?)\s*(l|lt|litro|litros)\b", s)
    if m_l:
        try:
            liters = float(m_l[-1][0].replace(",", "."))
        except Exception:
            pass

    m_oz = re.findall(r"(\d+(?:[.,]\d+)?)\s*(oz|onza|onzas|onz)\b", s)
    if m_oz:
        try:
            onz = float(m_oz[-1][0].replace(",", "."))
            liters = (onz * 30.0) / 1000.0
        except Exception:
            pass

    m_bg_gr = re.findall(r"\bbg\s*(\d+(?:[.,]\d+)?)\s*(g|gr|gra|gramos)\b", s)
    if m_bg_gr:
        try:
            g_total = float(m_bg_gr[-1][0].replace(",", "."))
            kg = g_total / 1000.0
        except Exception:
            pass

    return kg, liters, por_kilo

def _parse_price(x) -> Optional[float]:
    if pd.isna(x): return None
    s = str(x).strip()
    if s == "": return None
    s = _normalize(s)
    s = s.replace("$","").replace("s/","").replace("usd","").replace("us$","").replace("cop","")
    s = s.replace(" ", "")
    if re.search(r"\d+,\d{2}$", s) and s.count(".") <= 1:
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(",", "")
    try:
        return float(s)
    except Exception:
        nums = re.findall(r"-?\d+(?:\.\d+)?", s)
        if not nums: return None
        try:
            return float(nums[0])
        except Exception:
            return None

def _tokens_from_question(q: str) -> List[str]:
    qn = _normalize(q)
    parts = re.split(r"\bvs\b|versus|contra|/|,|;|\by\b", qn)
    toks = []
    for p in parts:
        toks.extend([t for t in re.split(r"\s+", p) if len(t) >= 3])
    stop = {"que","cual","cuales","quiero","mejor","precio","calidad","comparar","compara","grafica","grafico","plot","dame","del","de","el","la","los","las","por","kg","kilo"}
    return [t for t in toks if t not in stop]

def _filter_by_keywords(df: pd.DataFrame, name_col: str, keywords: List[str]) -> pd.DataFrame:
    series_norm = df[name_col].astype(str).map(_normalize)
    mask = pd.Series(False, index=df.index)
    for k in keywords:
        mask = mask | series_norm.str.contains(rf"\b{k}\b", regex=True)
    return df[mask]

def _compute_unit_prices(df: pd.DataFrame, name_col: str, price_col: str) -> pd.DataFrame:
    out = df.copy()
    out["_price"] = out[price_col].apply(_parse_price)
    kgs, lits, pks = [], [], []
    for desc in out[name_col].astype(str):
        kg, l, por_kilo = _extract_units_from_desc(desc)
        kgs.append(kg)
        lits.append(l)
        pks.append(por_kilo)
    out["_kg"] = kgs
    out["_l"] = lits
    out["_is_price_per_kg"] = pks
    out["_price_per_kg"] = out["_price"] / pd.Series(out["_kg"]).replace({0: math.nan})
    out.loc[out["_is_price_per_kg"] == True, "_price_per_kg"] = out.loc[out["_is_price_per_kg"] == True, "_price"]
    out["_price_per_l"]  = out["_price"] / pd.Series(out["_l"]).replace({0: math.nan})
    return out

def _category_from_question(q: str) -> Optional[str]:
    qn = _normalize(q)
    for k, v in CATEGORY_MAP.items():
        if re.search(rf"\b{k}\b", qn):
            return v
    return None

def _category_fallback(df: pd.DataFrame, cat_col: Optional[str], q: str) -> pd.DataFrame:
    if not cat_col:
        return df
    cat = _category_from_question(q)
    if not cat:
        return df
    series_norm = df[cat_col].astype(str).map(_normalize)
    if cat.lower() == "aceite":
        mask = series_norm.str.contains(r"\baceite\b")
    else:
        mask = series_norm.str_contains = series_norm.str.contains(rf"\b{_normalize(cat)}\b")
    return df[mask]

def _safe_idxmin(series: pd.Series) -> Optional[int]:
    s = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if s.empty:
        return None
    return s.idxmin()

def _safe_idxmax(series: pd.Series) -> Optional[int]:
    s = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if s.empty:
        return None
    return s.idxmax()

def _pick_best_items(df: pd.DataFrame, name_col: str, brand_col: Optional[str], quality_col: Optional[str]) -> Dict:
    res = {}

    def row_info(r):
        item = {
            "producto": r[name_col],
            "marca": r[brand_col] if brand_col and brand_col in r else None,
            "precio": r.get("_price", None),
            "kg": r.get("_kg", None),
            "l": r.get("_l", None),
            "precio_por_kg": r.get("_price_per_kg", None),
            "precio_por_l": r.get("_price_per_l", None),
        }
        if quality_col and quality_col in r:
            item["calidad"] = r[quality_col]
        return item

    # Mejor precio (prioridad: kg > L > unitario)
    for best_col in ["_price_per_kg", "_price_per_l", "_price"]:
        if best_col in df.columns:
            idx = _safe_idxmin(df[best_col])
            if idx is not None:
                r = df.loc[idx]
                res["mejor_precio"] = {"criterio": best_col, **row_info(r)}
                break

    # Mejor calidad
    if quality_col and quality_col in df.columns:
        idx = _safe_idxmax(df[quality_col])
        if idx is not None:
            r = df.loc[idx]
            res["mejor_calidad"] = {"criterio": quality_col, **row_info(r)}

    # Mejor valor (calidad/precio)
    if quality_col and quality_col in df.columns:
        denom = None
        for c in ["_price_per_kg","_price_per_l","_price"]:
            if c in df.columns and _safe_idxmin(df[c]) is not None:
                denom = c
                break
        if denom is not None:
            tmp = df.copy()
            qnum = pd.to_numeric(tmp[quality_col], errors="coerce")
            dnum = pd.to_numeric(tmp[denom], errors="coerce").replace(0, np.nan)
            tmp["_value"] = qnum / dnum
            idx_v = _safe_idxmax(tmp["_value"])
            if idx_v is not None:
                r = tmp.loc[idx_v]
                res["mejor_valor"] = {"criterio": f"{quality_col}/{denom}", **row_info(r), "valor": r["_value"]}

    return res

def _safe_top(df_: pd.DataFrame, col: str, n: int, ascending=True) -> pd.DataFrame:
    s = pd.to_numeric(df_[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    ok = df_.loc[s.notna()].copy()
    if ok.empty:
        return ok
    return ok.sort_values(col, ascending=ascending).head(n)

def execute(question: str, docs: List[Dict]) -> Dict:
    out: Dict = {
        "analysis": "",
        "tables": [],
        "figures": [],
        "comparisons": [],
        "insights": {},
        "debug": {}
    }

    loaded = None
    try:
        for f in os.listdir(DATA_DIR):
            if f.lower().endswith(".csv"):
                loaded = f, _read_csv_any(os.path.join(DATA_DIR, f))
                if loaded[0] and loaded[1] is not None and not loaded[1].empty:
                    if "base_datos_productos" in _normalize(loaded[0]):
                        break
    except Exception:
        loaded = None

    if not loaded:
        out["analysis"] = "No se encontró base_datos_productos.csv en data/."
        return out

    fname, df = loaded
    name_col = _pick_name_col(df)
    brand_col = _pick_brand_col(df)
    price_col = _pick_price_col(df) or "PRECIOS"
    quality_col = _pick_quality_col(df)
    cat_col = _pick_category_col(df)

    working = df.copy()
    if quality_col and not pd.api.types.is_numeric_dtype(working[quality_col]):
        working[quality_col] = pd.to_numeric(working[quality_col], errors="coerce")

    working = _compute_unit_prices(working, name_col, price_col)

    toks = _tokens_from_question(question)
    if "queso" in _normalize(question) and "queso" not in toks:
        toks = ["queso"] + toks

    filtered = working
    if toks:
        filtered = _filter_by_keywords(working, name_col, toks)

    if filtered.empty:
        # Filtro por categoría detectada
        if cat_col:
            cat = _category_from_question(question)
            if cat:
                series_norm = working[cat_col].astype(str).map(_normalize)
                filtered = working[series_norm.str.contains(rf"\b{_normalize(cat)}\b", regex=True)]
    if filtered.empty:
        filtered = working  # último recurso: todo

    insights = _pick_best_items(filtered, name_col, brand_col, quality_col)
    if insights:
        out["insights"][fname] = insights

    if "_price_per_kg" in filtered.columns:
        top = _safe_top(filtered, "_price_per_kg", 10, ascending=True)
        if not top.empty:
            fig = px.bar(top, x=name_col, y="_price_per_kg",
                         color=brand_col if brand_col and brand_col in top.columns else None,
                         title=f"Precio por kg (Top 10) — {fname}", text="_price_per_kg")
            fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            fig.update_layout(yaxis_title="Precio por kg (COP)", xaxis_title=name_col)
            out["figures"].append({"figure": fig, "title": f"Precio por kg — {fname}"})
            cols = [name_col, "_price_per_kg"]
            if brand_col and brand_col in top.columns: cols.insert(1, brand_col)
            out["tables"].append({"title": f"Precio por kg (Top 10) — {fname}", "dataframe": top[cols]})

    if "_price_per_l" in filtered.columns:
        top = _safe_top(filtered, "_price_per_l", 10, ascending=True)
        if not top.empty:
            fig = px.bar(top, x=name_col, y="_price_per_l",
                         color=brand_col if brand_col and brand_col in top.columns else None,
                         title=f"Precio por L (Top 10) — {fname}", text="_price_per_l")
            fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            fig.update_layout(yaxis_title="Precio por L (COP)", xaxis_title=name_col)
            out["figures"].append({"figure": fig, "title": f"Precio por L — {fname}"})
            cols = [name_col, "_price_per_l"]
            if brand_col and brand_col in top.columns: cols.insert(1, brand_col)
            out["tables"].append({"title": f"Precio por L (Top 10) — {fname}", "dataframe": top[cols]})

    if "_price" in filtered.columns:
        top = _safe_top(filtered, "_price", 10, ascending=True)
        if not top.empty:
            fig = px.bar(top, x=name_col, y="_price",
                         color=brand_col if brand_col and brand_col in top.columns else None,
                         title=f"Precio unitario (Top 10) — {fname}", text="_price")
            fig.update_traces(texttemplate="%{text:.0f}", textposition="outside")
            fig.update_layout(yaxis_title="Precio (COP)", xaxis_title=name_col)
            out["figures"].append({"figure": fig, "title": f"Precio unitario — {fname}"})
            cols = [name_col, "_price"]
            if brand_col and brand_col in top.columns: cols.insert(1, brand_col)
            out["tables"].append({"title": f"Precio unitario (Top 10) — {fname}", "dataframe": top[cols]})

    if quality_col and quality_col in filtered.columns:
        s = pd.to_numeric(filtered[quality_col], errors="coerce")
        ok = filtered.loc[s.notna()].copy()
        if not ok.empty:
            topq = ok.sort_values(quality_col, ascending=False).head(10)
            figq = px.bar(topq, x=name_col, y=quality_col,
                          color=brand_col if brand_col and brand_col in topq.columns else None,
                          title=f"Calidad (Top 10) — {fname}", text=quality_col)
            figq.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            figq.update_layout(yaxis_title="Calidad (1-5)", xaxis_title=name_col)
            out["figures"].append({"figure": figq, "title": f"Calidad — {fname}"})
            out["tables"].append({"title": f"Calidad (Top 10) — {fname}", "dataframe": topq[[name_col, quality_col]]})

    if quality_col and any(c in filtered.columns for c in ["_price_per_kg","_price_per_l","_price"]):
        denom = None
        for c in ["_price_per_kg","_price_per_l","_price"]:
            if c in filtered.columns and _safe_idxmin(filtered[c]) is not None:
                denom = c
                break
        if denom is not None:
            tmp = filtered.copy()
            qnum = pd.to_numeric(tmp[quality_col], errors="coerce")
            dnum = pd.to_numeric(tmp[denom], errors="coerce").replace(0, np.nan)
            tmp["_value"] = qnum / dnum
            ok = tmp.loc[tmp["_value"].replace([np.inf, -np.inf], np.nan).notna()].copy()
            if not ok.empty:
                topv = ok.sort_values("_value", ascending=False).head(10)
                figv = px.bar(topv, x=name_col, y="_value",
                              color=brand_col if brand_col and brand_col in topv.columns else None,
                              title=f"Valor (calidad/precio) — {fname}", text="_value")
                figv.update_traces(texttemplate="%{text:.3f}", textposition="outside")
                figv.update_layout(yaxis_title="Calidad / Precio", xaxis_title=name_col)
                out["figures"].append({"figure": figv, "title": f"Valor (calidad/precio) — {fname}"})
                out["tables"].append({"title": f"Valor (Top 10) — {fname}", "dataframe": topv[[name_col, "_value"]]})

    out["analysis"] = "Se detectaron métricas y se generaron comparaciones/gráficos desde base_datos_productos.csv." if out["insights"] else \
                      "No se detectaron métricas claras para esta consulta en el CSV. Especifica producto/categoría/proveedor."

    out["debug"] = {
        "file": fname,
        "name_col": name_col,
        "brand_col": brand_col,
        "price_col": price_col,
        "quality_col": quality_col,
        "category_col": cat_col,
        "rows_filtered": int(filtered.shape[0])
    }
    return out