"""Piezas compartidas: lectura, clase ternaria, calidad de datos, variables, métricas."""
import csv
import gzip
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
# El aula lee el dataset en parquet (comun/preparar_datos.py lo arma a partir del csv.gz de la cátedra).
DATASET = RAIZ / "datos" / "competencia_02_crudo.parquet"

ID, MES, CLASE = "numero_de_cliente", "foto_mes", "clase_ternaria"
GAN_ACIERTO = 1_072_500
COSTO_ESTIMULO = 27_500
UMBRAL = COSTO_ESTIMULO / (GAN_ACIERTO + COSTO_ESTIMULO)


def mes_a_indice(m):
    m = np.asarray(m, dtype=np.int64)
    return (m // 100) * 12 + (m % 100) - 1


def indice_a_mes(i):
    i = np.asarray(i, dtype=np.int64)
    return (i // 12) * 100 + (i % 12) + 1


def sumar_meses(m, k):
    return int(indice_a_mes(mes_a_indice(m) + k))


# Lectura de la entrada del aula. Qué puede venir distinto: comprimido (.gz, .zip), codificación, separador, coma
# decimal, separador de miles, vacíos escritos de varias maneras, ids con prefijo, filas basura, nombres de columnas.
VACIOS = {"", "na", "n/a", "nan", "null", "none", "?", "-", "--", "#n/a", "s/d"}
SEPARADORES = ",;\t|"
FILAS_MUESTRA = 50
_COMA = re.compile(r"^-?(\d{1,3}(\.\d{3})+|\d*),\d+$")
_PUNTO = re.compile(r"^-?\d+\.\d+$")
_MILES_PUNTO = re.compile(r"^-?\d{1,3}(\.\d{3})+$")   # 1.234: ¿miles o decimales? sin coma en la muestra, no cuenta como coma
_MILES_COMA = re.compile(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$")
_ID = re.compile(r"^[^\d]*(\d+)(?:[.,]0+)?$")         # '123', '123.0', '123,0', 'C-123'
_ID_LIMPIO = re.compile(r"^\d+([.,]0+)?$")


def _miembros(ruta):
    """(nombre, bytes) de cada archivo de datos: el mismo, el descomprimido de un .gz o los de un .zip."""
    ruta = Path(ruta)
    crudo, nombre = ruta.read_bytes(), ruta.name.lower()
    if nombre.endswith(".gz"):
        return [(nombre[:-3], gzip.decompress(crudo))]
    if nombre.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(crudo)) as z:
            return [(n.lower(), z.read(n)) for n in z.namelist()
                    if not n.endswith("/") and "__macosx" not in n.lower() and not Path(n).name.startswith(".")]
    return [(nombre, crudo)]


def decodificar(crudo):
    """Texto y codificación: utf-16 por su marca, utf-8 (con o sin BOM) y, si no, latin-1 (que no falla)."""
    if crudo[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return crudo.decode("utf-16"), "utf-16"
    try:
        return crudo.decode("utf-8-sig"), "utf-8"
    except UnicodeDecodeError:
        return crudo.decode("latin-1"), "latin-1"


def detectar_formato(texto):
    """Separador, decimal y miles con las primeras filas (no sólo el encabezado). El separador es el que deja el
    mismo cantidad de campos en el encabezado y en casi todas las filas; el decimal es la coma si hay más celdas con
    coma decimal que con punto decimal (y el separador no es la coma)."""
    lineas = texto.split("\n", FILAS_MUESTRA)[:FILAS_MUESTRA]

    def puntaje(sep):
        n = [len(f) for f in csv.reader(lineas, delimiter=sep)] or [0]
        moda = max(set(n), key=n.count)
        return (moda > 1 and n[0] == moda) * n.count(moda), moda

    sep = max(SEPARADORES, key=puntaje)
    if puntaje(sep)[0] == 0:
        sep = ","
    celdas = [c.strip() for f in csv.reader(lineas[1:], delimiter=sep) for c in f]
    coma = sum(bool(_COMA.match(c)) for c in celdas)
    punto = sum(bool(_PUNTO.match(c)) and not _MILES_PUNTO.match(c) for c in celdas)
    if sep != "," and coma > punto:
        return sep, ",", "."
    miles = "," if any(_MILES_COMA.match(c) for c in celdas) else None   # con sep "," sólo si venía entre comillas
    return sep, ".", miles


def a_numero(s, decimal=".", miles=None):
    """Texto a número. Los vacíos ('', NA, NULL, ?) pasan a NaN; lo que no es vacío y no se entiende también, y eso se
    cuenta. Devuelve la serie y cuántas celdas no se pudieron leer."""
    s = s.astype(str).str.strip()
    # con coma decimal, '1.234' son miles y pandas lo leería como 1,234: todo lo que tenga un signo va por la limpieza
    con_signo = s.str.contains(r"[.,]") if decimal == "," else None
    num = pd.to_numeric(s.mask(con_signo) if con_signo is not None else s, errors="coerce")
    pendiente = num.isna() & (s != "")
    if con_signo is not None:
        pendiente |= con_signo
    if not pendiente.any():
        return num, 0
    resto = s[pendiente]
    resto = resto[~resto.str.lower().isin(VACIOS)].str.replace(" ", "", regex=False)
    if miles:
        resto = resto.str.replace(miles, "", regex=False)
    if decimal == ",":
        resto = resto.str.replace(",", ".", regex=False)
    conv = pd.to_numeric(resto, errors="coerce")
    num.loc[conv.index] = conv
    return num, int(conv.isna().sum())


def limpiar_ids(s):
    """Ids como enteros. Un prefijo de texto ('C-123') se saca; lo que no tiene un número al final (vacío, 'TOTAL', el
    encabezado repetido) es basura. Devuelve los ids (NaN en la basura) y cuántos traían prefijo."""
    if pd.api.types.is_integer_dtype(s):
        return s.astype(np.int64), 0
    t = s.astype(str).str.strip()
    digitos = t.str.extract(_ID)[0]
    con_prefijo = int((digitos.notna() & ~t.str.fullmatch(_ID_LIMPIO)).sum())
    return pd.to_numeric(digitos, errors="coerce"), con_prefijo


def _clave(c):
    return re.sub(r"[\s\-]+", "_", str(c).strip().strip("\"'").lstrip("﻿").lower())


def renombrar_columnas(d, referencia):
    """Lleva los nombres a los de la referencia sin importar mayúsculas, espacios ni guiones; si dos columnas dan el
    mismo nombre queda la primera."""
    clave = {_clave(c): c for c in referencia + [CLASE]}
    renombre = {c: clave[_clave(c)] for c in d.columns if _clave(c) in clave and c != clave[_clave(c)]}
    d = d.rename(columns=renombre)
    return d.loc[:, ~d.columns.duplicated()], renombre


def leer_archivo(nombre, crudo, referencia):
    """Un archivo ya en memoria, con sus columnas numéricas y sus ids limpios. `info` cuenta lo que hubo que arreglar."""
    info = dict(archivo=nombre, lineas_descartadas=0)
    if nombre.endswith((".parquet", ".parquet.gzip", ".pq")):
        d = pd.read_parquet(io.BytesIO(crudo))
        info.update(formato="parquet")
        decimal, miles = ".", None
    elif nombre.endswith(".feather"):
        d = pd.read_feather(io.BytesIO(crudo))
        info.update(formato="feather")
        decimal, miles = ".", None
    else:
        texto, codificacion = decodificar(crudo)
        sep, decimal, miles = detectar_formato(texto)
        d = pd.read_csv(io.StringIO(texto), sep=sep, dtype=str, keep_default_na=False, na_filter=False, on_bad_lines="skip")
        # filas con otra cantidad de campos que pandas descarta (aproximado: no cuenta saltos de línea entre comillas)
        info.update(formato="csv", codificacion=codificacion, separador=sep, decimal=decimal, miles=miles,
                    lineas_descartadas=max(0, texto.strip().count("\n") - len(d)))
    d, renombradas = renombrar_columnas(d, referencia)
    if ID not in d:
        raise SystemExit(f"{nombre}: no hay columna {ID} (columnas: {list(d.columns)[:8]}...)")
    sobran = [c for c in d.columns if c not in referencia and c != CLASE]
    d = d.drop(columns=sobran + [c for c in (CLASE,) if c in d])
    info.update(renombradas=renombradas, sobran=sobran, faltan=[c for c in referencia if c not in d.columns])
    d[ID], info["ids_prefijo"] = limpiar_ids(d[ID])
    info["filas_basura"] = int(d[ID].isna().sum())
    d = d[d[ID].notna()].copy()
    d[ID] = d[ID].astype(np.int64)
    no_parseable, numericas = {}, {}
    for c in d.columns:
        if c not in (ID, MES) and not pd.api.types.is_numeric_dtype(d[c]):
            numericas[c], malas = a_numero(d[c], decimal, miles)
            if malas:
                no_parseable[c] = malas
    # de una vez: asignar de a una las 150 columnas deja el DataFrame fragmentado
    d = pd.concat([d.drop(columns=list(numericas)), pd.DataFrame(numericas, index=d.index),
                   pd.DataFrame(np.nan, index=d.index, columns=info["faltan"])], axis=1)
    info["no_parseable"] = no_parseable
    return d, info


def leer(rutas, referencia):
    """Todos los archivos (o los de una carpeta) en un solo DataFrame con las columnas de `referencia` (sin la clase).
    El mes queda como vino: lo interpreta mes.asignar_mes. `info` junta lo que hubo que arreglar en cada archivo."""
    archivos = []
    for r in rutas:
        r = Path(r).expanduser()
        if r.is_dir():
            archivos += sorted(p for p in r.iterdir() if p.is_file() and not p.name.startswith("."))
        else:
            archivos.append(r)
    partes, por_archivo = [], []
    for a in archivos:
        for nombre, crudo in _miembros(a):
            d, i = leer_archivo(nombre, crudo, referencia)
            partes.append(d)
            por_archivo.append(i)
    d = pd.concat(partes, ignore_index=True)
    mal = {}
    for i in por_archivo:
        for c, n in i["no_parseable"].items():
            mal[c] = mal.get(c, 0) + n
    info = dict(archivos=por_archivo, filas_leidas=len(d), ids_prefijo=sum(i["ids_prefijo"] for i in por_archivo),
                filas_basura=sum(i["filas_basura"] for i in por_archivo),
                lineas_descartadas=sum(i["lineas_descartadas"] for i in por_archivo),
                faltan=sorted(set().union(*(i["faltan"] for i in por_archivo))),
                sobran=sorted(set().union(*(i["sobran"] for i in por_archivo))),
                renombradas={k: v for i in por_archivo for k, v in i["renombradas"].items()},
                no_parseable={c: round(100 * n / len(d), 3) for c, n in sorted(mal.items(), key=lambda z: -z[1])})
    return d[[c for c in referencia]], [str(a) for a in archivos], info


_MES = re.compile(r"^(20\d{2})[-/ ]?(0[1-9]|1[0-2])(?:[-/ ]?\d{2})?$")


def parsear_mes(raw):
    """foto_mes como AAAAMM: acepta 202007, 202007.0, 20200731, 2020-07 y 2020-07-31. Lo demás (vacío, texto, otro
    formato) queda en NaN."""
    t = raw.astype(str).str.strip().str.replace(r"[.,]0+$", "", regex=True)
    x = t.str.extract(_MES)
    return pd.to_numeric(x[0] + x[1], errors="coerce")


def curva_ganancia(es_pos, score):
    orden = np.argsort(-score, kind="mergesort")
    return np.cumsum(np.where(es_pos[orden], GAN_ACIERTO, -COSTO_ESTIMULO)).astype(np.float64)


def meseta(curva, ventana=1001):
    if len(curva) < ventana:
        return curva
    k = np.ones(ventana) / ventana
    s = np.convolve(curva, k, mode="same")
    media = ventana // 2
    s[:media] = np.nan
    s[-media:] = np.nan
    return s


def auc(y, s):
    y = np.asarray(y, bool)
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    r = pd.Series(s).rank().to_numpy()
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def precision_media(y, s):
    y = np.asarray(y, bool)
    if y.sum() == 0:
        return float("nan")
    o = np.argsort(-s, kind="mergesort")
    yy = y[o]
    tp = np.cumsum(yy)
    return float((tp[yy] / (np.nonzero(yy)[0] + 1)).mean())


def ks(y, s):
    y = np.asarray(y, bool)
    o = np.argsort(-s, kind="mergesort")
    yy = y[o]
    return float(np.max(np.abs(np.cumsum(yy) / max(yy.sum(), 1) - np.cumsum(~yy) / max((~yy).sum(), 1))))


def metricas(y2, score, corte=None, prob=None, ychurn=None):
    """Métricas sobre BAJA+2 para un mes con clase conocida."""
    y2 = np.asarray(y2, bool)
    n = len(y2)
    curva = curva_ganancia(y2, score)
    mes_s = meseta(curva)
    i_max = int(np.argmax(curva))
    i_mes = int(np.nanargmax(mes_s)) if np.isfinite(mes_s).any() else i_max
    o = np.argsort(-score, kind="mergesort")
    acum = np.cumsum(y2[o])
    tasa = y2.mean() if n else float("nan")
    r = {
        "filas": n, "positivos": int(y2.sum()), "tasa_positivos": float(tasa),
        "auc": auc(y2, score), "precision_media": precision_media(y2, score), "ks": ks(y2, score),
        "ganancia_max": float(curva[i_max]), "envios_max": i_max + 1,
        "ganancia_meseta": float(mes_s[i_mes]), "envios_meseta": i_mes + 1,
    }
    for p in (0.01, 0.05):
        k = max(int(n * p), 1)
        r[f"lift_{int(p * 100)}pct"] = float(acum[k - 1] / k / tasa) if tasa > 0 else float("nan")
    if ychurn is not None:
        r["auc_baja12"] = auc(ychurn, score)
    if prob is not None:
        p = np.clip(prob, 1e-6, 1 - 1e-6)
        r["logloss"] = float(-np.mean(y2 * np.log(p) + (~y2) * np.log(1 - p)))
        r["brier"] = float(np.mean((p - y2) ** 2))
        r["prob_media"] = float(p.mean())
    if corte:
        k = min(int(corte), n)
        tp = int(acum[k - 1]) if k > 0 else 0
        r.update({"envios": k, "ganancia": float(curva[k - 1]) if k > 0 else 0.0, "aciertos": tp,
                  "precision": tp / k if k else float("nan"), "recall": tp / max(int(y2.sum()), 1)})
    return r, curva


# ---------- calidad de datos ----------

def bordes_psi(x, buckets=10):
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.array([])
    q = np.unique(np.quantile(x, np.linspace(0, 1, buckets + 1)[1:-1]))
    return q


def proporciones_psi(x, bordes):
    x = np.asarray(x, dtype=np.float64)
    nul = ~np.isfinite(x)
    b = np.searchsorted(bordes, x[~nul], side="right")
    cuenta = np.bincount(b, minlength=len(bordes) + 1).astype(float)
    cuenta = np.append(cuenta, nul.sum())
    return cuenta / max(len(x), 1)


def psi(esperado, actual, eps=1e-4):
    e = np.maximum(esperado, eps)
    a = np.maximum(actual, eps)
    return float(np.sum((a - e) * np.log(a / e)))


def referencia_calidad(d, cols):
    ref = {"nulos": {}, "ceros": {}, "bordes": {}, "proporciones": {}, "media": {}}
    for c in cols:
        x = d[c].to_numpy(dtype=np.float64)
        ref["nulos"][c] = float(np.mean(~np.isfinite(x)))
        ref["ceros"][c] = float(np.mean(x == 0))
        b = bordes_psi(x)
        ref["bordes"][c] = b.tolist()
        ref["proporciones"][c] = proporciones_psi(x, b).tolist()
        ref["media"][c] = float(np.nanmean(x)) if np.isfinite(x).any() else None
    return ref


def guardar_json(obj, ruta):
    """Reemplazo atómico: el grande (aula/grande_mes.py, otro proceso) lee el estado mientras el aula lo escribe."""
    ruta = Path(ruta)
    tmp = ruta.with_name(ruta.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=float))
    tmp.replace(ruta)


def leer_json(ruta):
    return json.loads(Path(ruta).read_text())
