"""Arnés fijo de los tres modelos: evaluar una versión de un modelo con un bloque de semillas y comparar dos versiones.

- Decide la plata: la meseta del ensamble de semillas, en promedio sobre tres meses con origen móvil (201907, 201908 y
  201909). Cada mes se entrena con lo que se sabía (ventana m - 5 a m - 2), así que hay tres meses para decidir en lugar
  de uno. La AUC y la lista al 3,3% se informan.
- 201910 es el test: sólo se mira al final, para informar. 201911 y 201912 no se usan (su clase depende de 2020).
- Cada versión vive en <carpeta>/experimentos/<id>/train.py. Las evaluaciones y las probabilidades quedan en la caché
  local (cache/<carpeta>/), nunca en el repo: tienen ids de clientes y dependen de la máquina.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C  # noqa: E402
import prepare  # noqa: E402

RAIZ = C.RAIZ
CARPETAS = ("modelo_grande", "modelo_chico", "tercera_via")
SELECCION = C.SELECCION
TEST = C.TEST
N_CONFIRMACION = 10
METRICAS = ("meseta", "ganancia", "auc")  # ganancia = la lista al 3,3%
# Ejecución (no cambia la métrica): varias semillas a la vez en hilos, cada una con HILOS hilos de LightGBM. Con poca
# memoria, SC_PARALELO=2 o 1. El modo va en el nombre de cada evaluación, así nunca se comparan corridas hechas en modos
# distintos: el vigente se vuelve a evaluar en el modo de cada máquina.
PARALELO = int(os.environ.get("SC_PARALELO", "5"))
HILOS = max(1, (os.cpu_count() or 4) // PARALELO)
MODO = "" if PARALELO == 1 else f"_p{PARALELO}h{HILOS}"
# Semillas que ninguna decisión vio, para volver a medir contra el vigente sin sesgo: (bloque, desde, hasta) dentro de
# config.BLOQUES.
EXTRA = {"reprueba": ("confirmacion", 10, 20), "nuevas": ("final", 80, 90),
         "tres": ("screening", 0, 3)}  # tres: las 3 primeras de screening (un modelo lento tarda ~10 min por semilla y mes)


def carpeta(nombre: str) -> Path:
    if nombre not in CARPETAS:
        raise SystemExit(f"carpeta desconocida: {nombre} (son {', '.join(CARPETAS)})")
    return RAIZ / nombre


def experimento(carp: str, idea: str) -> Path:
    return carpeta(carp) / "experimentos" / idea


def vigente(carp: str) -> str | None:
    return json.loads((carpeta(carp) / "vigente.json").read_text(encoding="utf-8")).get("id")


def cache(carp: str) -> Path:
    return C.CACHE / carp


def cargar_modulo(ruta: Path, nombre: str = "train_sc"):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def semillas(bloque: str) -> list[int]:
    if bloque in EXTRA:
        b, i, j = EXTRA[bloque]
        return prepare.semillas(b)[i:j]
    return prepare.semillas(bloque, N_CONFIRMACION if bloque == "confirmacion" else None)


def evaluar(carp: str, idea: str, bloque: str = "screening", meses: list[int] | None = None, log=print,
            df=None) -> dict:
    """Evalúa <carpeta>/experimentos/<idea>/train.py con las semillas del bloque y lo guarda en la caché; si ya está
    guardado, lo devuelve sin volver a correr. bloque "test" = 201910 con las semillas de screening (sólo al final)."""
    meses = meses or (TEST if bloque == "test" else SELECCION)
    ruta = cache(carp) / idea / f"eval_{bloque}{MODO}.json"
    if ruta.exists():
        return json.loads(ruta.read_text(encoding="utf-8"))
    mod = cargar_modulo(experimento(carp, idea) / "train.py", f"train_{carp}_{idea}")
    if PARALELO > 1 and hasattr(mod, "PARAMS"):
        mod.PARAMS["num_threads"] = HILOS
    sem = semillas("screening" if bloque == "test" else bloque)
    res = prepare.evaluar(mod, meses, sem, df=df, log=log, guardar=cache(carp) / idea / f"{bloque}{MODO}",
                          paralelo=PARALELO)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return res


def media(res: dict, clave: str = "meseta") -> float:
    return float(np.mean([f["ensamble"][clave] for f in res.values()]))


def comparar(a: dict, b: dict, clave: str = "meseta") -> dict:
    """B contra A en los mismos meses: diferencia del ensamble (media y por mes) y pareada por semilla (cada semilla:
    la media de sus meses)."""
    meses = [m for m in a if m in b]
    por_mes = {m: b[m]["ensamble"][clave] - a[m]["ensamble"][clave] for m in meses}
    comunes = [s for s in a[meses[0]]["semillas"] if s in b[meses[0]]["semillas"]]
    d = np.array([np.mean([b[m]["semillas"][s][clave] - a[m]["semillas"][s][clave] for m in meses]) for s in comunes])
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    return {"delta": float(np.mean(list(por_mes.values()))), "por_mes": por_mes,
            "meses_ganados": int(sum(v > 0 for v in por_mes.values())),
            "pareado": {"media": float(d.mean()), "se": se, "ganadas": int((d > 0).sum()), "n": int(len(d))}}


def todas(a: dict, b: dict) -> dict:
    return {k: comparar(a, b, k) for k in METRICAS}
