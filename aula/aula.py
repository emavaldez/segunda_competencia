"""El aula: el modelo definido con 2019 (el train.py vigente de una carpeta, congelado al simular), reentrenado mes a mes
con la ventana de 6 meses. Cada mes que llega: calidad, clase con lo que se sabe, medición de lo entregado hace dos
meses, las listas y el tablero. Qué se entrega lo deciden las reglas escritas antes (aula/reglas.py: B1-B6, "manda la
primera que dispara"); `--usar` gana y queda marcado como cambio a mano con su motivo (`--motivo`). Cada vez que cambia lo
que se sabe (señales sin etiquetas, retador agregado, entrega cambiada) las reglas se evalúan de nuevo y se guardan en
decisiones[mes] (reglas, semaforos, veredicto, regla_que_decidio, siguiente) con la forma que lee el tablero.

    python aula/aula.py simular --modelo modelo_chico --grande modelo_grande/GE53 --ritmo 15   # preparación: 201912 a 202006
    python aula/aula.py simular --modelo modelo_chico              # sólo el chico (CE143), sin retador
    python aula/aula.py llega ARCHIVO [--usar alternativa] [--motivo TEXTO] [--anular v1,v2] [--envios N] [--corte 0.028] [--semillas 5] [--mes AAAAMM] [--modo aula]
    python aula/aula.py entregar --usar alternativa [--envios N]  # cambia la lista del último mes sin reentrenar
    python aula/aula.py entregar --usar grande                    # la predicción del grande sola (cuando terminó)
    python aula/aula.py entregar --usar retador                   # la del retador (E2: el grande reordenando al chico)
    python aula/aula.py entregar --usar respaldo                  # la lista de respaldo del último mes (puntaje del mes anterior)
    python aula/aula.py rehacer                                   # deshace el último mes
    python aula/aula.py tablero
    python aula/aula.py precalcular                               # deja calculadas las variables de las ventanas de la clase

--modelo y --alternativa: CARPETA (su vigente; la alternativa por defecto es la de vigente.json, aplicada sobre el
vigente) o CARPETA/ID. Al simular, los dos train.py se copian al estado (codigo/modelo.py y codigo/alternativa.py): lo
que cambie después en el repo no cambia el aula hasta que se vuelva a simular. Con el chico los dos train.py son iguales y
el mes se entrena una sola vez. Al llegar un archivo: se lee con el formato que traiga, el mes se fuerza al esperado
(--mes lo manda a mano), un mes ya procesado que venga de nuevo se compara con lo guardado, se calculan las guardas de
estructura contra el mes anterior (se guardan con su recomendación, sin cambiar la entrega) y sale la lista de respaldo.
Corte: se entregan round(0,028 · n) clientes, n = clientes únicos del mes, en todas las estrategias
(--corte o "corte" en config.json lo cambian; el CORTE de los train.py no se toca); si n difiere más de 10 % del mes
anterior, 4.346. Se guardan los k de las sombras (3,3, 3,0, 2,5 % y 4.346). Estrategias de `decisiones[mes]`: modelo,
alternativa (sólo si es otro train.py), grande y retador (los llena `agregar_estrategia`) y respaldo. Las cuatro listas del
mes (E1 chico, E2 mediano, E3 grande, E4 mes anterior) quedan en lista/<mes>/ a medida que salen (se elige a mano cuál
sube). Ninguna corrida se corta ni se achica sola por el reloj (si se pasa de tiempo se frena a mano):
el grande corre hasta terminar y un `llega` no arranca mientras otro sigue corriendo sobre el mismo estado. Retador (--grande): "medio" con
el grande reentrenado con el mes (aula/grande_mes.py, GE53), que arranca cuando sale la lista del chico, para no
atrasarla. Las variables se calculan sólo para los meses que se usan, y las de los meses de entrenamiento de la clase
quedan calculadas en la preparación (`precalcular`, aula/guardadas.py; `simular` lo corre al final). El estado vive en
--estado (por defecto aula_estado/, fuera de git: tiene ids de clientes). Del dataset sólo se usan meses anteriores o
iguales al que llegó.
"""
import argparse
import datetime as dt
import importlib.util
import inspect
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import util as C
import mes as M
import medidas as Z
import controlador as CONTROL
import guardadas as GUARDADAS
import medio as MEDIO
import parte as P
import reglas as R
import tablero_aula

sys.path.insert(0, str(C.RAIZ / "comun"))
import arnes  # noqa: E402
import escala  # noqa: E402
import loop  # noqa: E402
import prepare as H  # noqa: E402  (semillas y corte del arnés: los mismos que en la validación)

# Cada estrategia tiene su carpeta en estrategias/: las que entrenan, con su script de reentrenamiento y
# predicción (train.py, congelado al simular); el retador y el respaldo, que no entrenan, con su LEEME.md.
# La numeración es la del tablero: E1 titular, E2 mediano, E3 grande, E4 mes anterior.
CARPETA_ESTRATEGIA = {"modelo": "E1_chico", "alternativa": "E1_chico_alternativa", "retador": "E2_mediano",
                      "grande": "E3_grande", "respaldo": "E4_mes_anterior"}
ESTRATEGIAS = ("modelo", "alternativa")   # las que entrena este archivo; el grande y el retador llegan por agregar_estrategia y el respaldo sale de mes.py
ELEGIBLES = ESTRATEGIAS + ("grande", "retador", "respaldo")
SALTO = (0.8, 1.25)   # mediana de un monto contra el mes anterior fuera de este rango = salto de escala
# Los modelos se validan con 5 semillas a la vez en hilos (comun/arnes.py); acá también, y dan lo mismo.
PARALELO = 5
SEMILLAS = 10  # las del titular (más semillas para aprovechar el tiempo de la clase);
               # siempre éstas salvo `--semillas`: no se bajan solas
MAS_ATRAS = 4   # con presencia falsa, cuántos meses más atrás puede ir a buscar la ventana del titular
T0 = time.time()
ENTREGA = threading.Lock()   # el reloj (otro hilo) y la primera entrega no escriben la lista a la vez
# El grande (estrategia 2, el retador: GE53 x1) corre como proceso aparte
# (aula/grande_mes.py) cuando sale la lista del chico: se entrena con el mes que llegó y se mezcla con el chico ("medio").
# Corre hasta terminar.
CUATRO = {"modelo": "E1_chico", "retador": "E2_mediano", "grande": "E3_grande", "respaldo": "E4_mes_anterior"}


def paso(t):
    print(f"[{time.time() - T0:6.1f}s] {t}", flush=True)


def script(est, nombre):
    """El script de reentrenamiento y predicción de una estrategia: estrategias/<carpeta>/train.py."""
    return est.estrategias / CARPETA_ESTRATEGIA[nombre] / "train.py"


def congelar(est, nombre, cual, alternativa=False):
    """Copia al estado el train.py de `cual` (CARPETA o CARPETA/ID). La alternativa de una CARPETA sola es la de su
    vigente.json: el cambio de la alternativa aplicado sobre el vigente. Devuelve el nombre que va al tablero."""
    carp, _, idea = cual.partition("/")
    destino = script(est, nombre)
    destino.parent.mkdir(parents=True, exist_ok=True)
    if idea:
        shutil.copy(arnes.experimento(carp, idea) / "train.py", destino)
        return cual
    vig = arnes.vigente(carp)
    texto = (arnes.carpeta(carp) / "train.py").read_text(encoding="utf-8")
    alt = C.leer_json(arnes.carpeta(carp) / "vigente.json").get("alternativa") if alternativa else None
    if alt:
        destino.write_text(loop.prender(texto, alt["cambio"]), encoding="utf-8")
        return f"{carp}/{vig} + {alt['cambio']}"
    # sin alternativa en vigente.json (el chico): la alternativa es el mismo vigente
    destino.write_text(texto, encoding="utf-8")
    return f"{carp}/{vig}"


def describir_estrategias(est):
    """estrategias/<carpeta>/LEEME.md: qué es cada estrategia, cuándo sale y dónde está su código."""
    cfg = est.config
    textos = {
        "modelo": f"# E1 · chico (titular)\n\n{cfg.get('modelo')}: LightGBM reentrenado cada mes con la ventana del escenario "
                  "(m - 5 a m - 2 con clase completa), 5 semillas. `train.py` es su script de variables, reentrenamiento y "
                  "predicción, congelado al simular. Sale primero: es la lista que se entrega salvo que las reglas digan otra.\n",
        "alternativa": f"# E1 · alternativa\n\n{cfg.get('alternativa')}: otro train.py del chico, para el tablero y para "
                       "`entregar --usar alternativa`.\n",
        "retador": "# E2 · mediano (el grande reordenando al chico)\n\nEl orden del chico con los puestos 1.500-10.000 "
                   "reordenados por la mezcla 50/50 de puestos con el grande (código: aula/medio.py). No entrena: sale cuando "
                   "termina el grande. Las reglas pueden recomendarlo (B5); se entrega a mano con `entregar --usar retador`.\n",
        "respaldo": "# E4 · lista del mes anterior (el respaldo)\n\nEl puntaje del mes anterior aplicado a los clientes que siguen "
                    "(código: aula/mes.py, `respaldo`). No entrena: sale apenas llega el archivo, antes que todo, para que "
                    "siempre haya una lista. Se entrega con `entregar --usar respaldo`.\n",
        "grande": f"# E3 · modelo grande\n\n{cfg.get('grande')}: el grande reentrenado con el mes, {cfg.get('grande_semillas', 1)} "
                  "semilla(s), en un proceso aparte que arranca cuando sale la lista del chico (aula/grande_mes.py). `train.py` "
                  "es su script de variables, reentrenamiento y predicción. Su predicción sola se entrega a mano con "
                  "`entregar --usar grande`; mezclada con el chico es el mediano (E2).\n",
    }
    for nombre, texto in textos.items():
        if nombre in ("modelo", "retador", "respaldo") or (nombre == "grande" and cfg.get("grande")) or (
                nombre == "alternativa" and script(est, "alternativa").exists() and not mismo_modelo(est)):
            carpeta = est.estrategias / CARPETA_ESTRATEGIA[nombre]
            carpeta.mkdir(parents=True, exist_ok=True)
            (carpeta / "LEEME.md").write_text(texto, encoding="utf-8")


def modulo(est, nombre):
    """El train.py congelado en el estado (estrategias/<carpeta>/train.py)."""
    ruta = script(est, nombre)
    spec = importlib.util.spec_from_file_location(f"aula_{nombre}", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if nombre == "grande":   # el grande pasa por ESCALA como el chico (un GE53 viejo no trae la constante)
        mod.CORREGIR_ESCALA = True
    return mod


def saltos_de_escala(est, d, mes):
    """Montos cuya mediana (entre los que no son cero) se movió más de lo normal contra el mes anterior."""
    previo = C.sumar_meses(mes, -1)
    if previo not in est.meses():
        return []
    p = est.crudo(previo)
    out = []
    for c in [c for c in d.columns if c.startswith(("m", "Visa_m", "Master_m"))]:
        a, b = d[c][d[c] != 0].abs(), p[c][p[c] != 0].abs()
        if a.notna().sum() < 500 or b.notna().sum() < 500:
            continue
        r = float(np.nanmedian(a) / np.nanmedian(b)) if np.nanmedian(b) else np.nan
        if np.isfinite(r) and not (SALTO[0] <= r <= SALTO[1]):
            out.append((c, round(r, 2)))
    return out


def corregir_escala(est, mod, sub, mes=None):
    """ESCALA (comun/escala.py) si el train.py la pide con CORREGIR_ESCALA, como lo hace CE143. Corrige la copia de la ventana, no
    el crudo guardado: contra el mes anterior.
    Compararla contra el último mes sano (para las 32 rotas de 202006) se descartó: en la data limpia dispara siete veces
    con chomebanking_transacciones, que vuelve x10 después de su mes roto (201910). `llega --sin-escala` la apaga ese mes."""
    if not getattr(mod, "CORREGIR_ESCALA", False) or getattr(est, "sin_escala", False):
        return sub
    fac, disparos = escala.factores(sub)
    if mes is not None:   # lo que corrigió en el mes que llegó (los anteriores de la ventana ya se anotaron en su turno)
        propios = [dict(columna=c, razon=float(f"{r:.4g}")) for m, c, r in disparos if m == mes]
        est.escala = dict(disparos=propios, factores=sum(1 for m, _ in fac if m == mes))
        for x in propios:
            paso(f"  ESCALA {mes}: {x['columna']} x{x['razon']:.3g} contra el mes anterior: se corrige")
    return escala.corregir(sub, log=lambda _: None, calculados=(fac, disparos))


def rupturas(est, mes, estructura=None):
    """Meses k (hasta `mes`) en que la estructura vio bajas falsas (filas de menos, clientes que estaban y desaparecen, o
    ids reasignados, que se ven como bajas de todos): la presencia de k no sirve para armar clases, y la clase de k - 2 y
    k - 1 sale falsa. Sólo las bajas aparentes: una columna de edad rota no es ruptura."""
    def rota(e):
        return ((e or {}).get("semaforos") or {}).get("bajas_aparentes_pct") == "rojo"
    out = {int(k) for k, d in est.decisiones.items() if int(k) < mes and rota(d.get("estructura"))}
    return frozenset(out | ({mes} if rota(estructura) else set()))


def ventana(est, mod, mes, rotas=frozenset()):
    """(meses de entrenamiento, primer mes de datos, meses sacados por clase falsa) para puntuar `mes`; la usan el chico
    (puntuar) y el grande (grande_mes.py), así entrenan con la misma ventana limpia."""
    n = int(getattr(mod, "MESES_ENTRENAMIENTO", 4))
    historia = int(getattr(mod, "HISTORIA_MESES", 2))
    falsas = {C.sumar_meses(k, d) for k in rotas for d in (-2, -1)}
    atras = [C.sumar_meses(mes, -k) for k in range(2, n + 2 + (MAS_ATRAS if rotas else 0))]
    entrenar = sorted([m for m in atras if m in est.meses() and m not in falsas][:n])
    # HISTORIA_EXTRA: meses de más para las variables (rango de 12, posición, interanuales), como comun/prepare.datos_fold
    desde = C.sumar_meses(entrenar[0], -historia - int(getattr(mod, "HISTORIA_EXTRA", 0)))
    return entrenar, desde, falsas & set(atras)


def variables(est, mod, nombre, sub, salida, desde):
    """make_features de la ventana con sólo las filas de `salida` (los demás meses dan historia) y, si el train.py lo
    admite, las de los meses ya calculados con esta misma ventana (fe_historico/, aula/guardadas.py); lo que calcula
    queda ahí. Un train.py viejo, sin `salida`, devuelve todas las filas, como antes."""
    pars = inspect.signature(mod.make_features).parameters
    if "salida" not in pars:
        paso(f"*** {nombre}: su train.py no tiene make_features(salida=...): variables de toda la ventana, el camino lento")
        return mod.make_features(sub.copy())
    if "guardadas" not in pars:
        return mod.make_features(sub, salida=salida)
    escala_activa = bool(getattr(mod, "CORREGIR_ESCALA", False)) and not getattr(est, "sin_escala", False)
    pegamento = repr(list(map(str, sub.dtypes.items()))) + inspect.getsource(tipos) + inspect.getsource(corregir_escala)
    g = GUARDADAS.Guardadas(est, nombre, script(est, nombre), desde, escala_activa, pegamento)
    ids = sub.loc[sub[C.MES].isin(salida), C.ID].to_numpy()   # antes: make_features le agrega columnas a sub
    X = mod.make_features(sub, salida=salida, guardadas=g)
    paso(f"variables de {nombre}: {g.leidos} meses de fe_historico, {g.calculados} calculados")
    if not np.array_equal(X[C.ID].to_numpy(), ids):   # lo guardado no coincide fila a fila: se calcula todo de nuevo
        paso(f"*** {nombre}: lo leído de fe_historico no coincide con los crudos: se calcula sin lo guardado")
        meses = [m for m in est.meses() if desde <= m <= max(salida)]
        sub = corregir_escala(est, mod, pd.concat([est.crudo(m) for m in meses], ignore_index=True))
        X = mod.make_features(sub, salida=salida)
    return X


def puntuar(est, mod, mes, semillas, cache_clase, paralelo=1, rotas=frozenset(), nombre="modelo"):
    """Lo mismo que el arnés en la validación: ventana m-5..m-2 con clase completa, m-1 con sus BAJA+1, m se puntúa.
    Con `rotas` (meses de presencia falsa, ver `rupturas`): la ventana saca los meses cuya clase
    sale de esa presencia (k - 2 y k - 1) y se completa con meses anteriores (hasta MAS_ATRAS más); si el mes que se
    puntúa es uno de ellos, el intermedio no aporta BAJA+1; y la presencia de esos meses no entra a ninguna etiqueta
    (las tardías del train.py la miran). Sin `rotas`, idéntico a antes. El intermedio (m - 1) es quién estaba y sus
    BAJA+1: sus variables no las usa ningún modelo.
    Devuelve el puntaje del ensamble, el corte que propone el train.py, los meses de entrenamiento y las probabilidades por semilla."""
    reloj = {"inicio": time.time()}
    entrenar, desde, falsas = ventana(est, mod, mes, rotas)
    if rotas:
        paso(f"presencia falsa en {sorted(rotas)}: se entrena con {entrenar} (sin {sorted(falsas)})"
             + ("; el intermedio no aporta BAJA+1" if mes in rotas else ""))
    meses = [m for m in est.meses() if desde <= m <= mes]
    sub = corregir_escala(est, mod, pd.concat([est.crudo(m) for m in meses], ignore_index=True), mes)
    reloj["crudos"] = time.time()
    X = variables(est, mod, nombre, sub, entrenar + [mes], desde)
    del sub
    reloj["variables"] = time.time()
    previo = C.sumar_meses(mes, -1)
    clase = pd.concat([M.clase(est, m, mes, cache_clase).rename_axis(C.ID).reset_index().assign(**{C.MES: m})
                       for m in entrenar + [previo] if m in est.meses()], ignore_index=True)
    # La clase de cada fila, como X.merge(clase, how="left") pero sin copiar X entero (son ~8 GB): mismo orden, el índice
    # 0..n-1 del merge y la clase como última columna
    pos = pd.MultiIndex.from_arrays([clase[C.ID].to_numpy(), clase[C.MES].to_numpy()]).get_indexer(
        pd.MultiIndex.from_arrays([X[C.ID].to_numpy(), X[C.MES].to_numpy()]))
    X = X.reset_index(drop=True)
    with warnings.catch_warnings():   # X está fragmentado a propósito: desfragmentarlo es la copia que se evita
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        X[C.CLASE] = np.where(pos >= 0, clase[C.CLASE].to_numpy()[np.maximum(pos, 0)], np.nan)
    meses_x = X[C.MES].to_numpy()
    train = X[np.isin(meses_x, entrenar) & X[C.CLASE].notna().to_numpy()]
    score = X.loc[meses_x == mes, X.columns[:-1]]
    del X
    reloj["armado"] = time.time()
    inter = clase[clase[C.MES] == previo].reset_index(drop=True)
    inter["baja1"] = (inter[C.CLASE] == "BAJA+1").to_numpy() & (mes not in rotas)
    inter = inter.drop(columns=[C.CLASE])
    kw = {"intermedio": inter} if "intermedio" in inspect.signature(mod.train_and_predict).parameters else {}
    presentes = getattr(mod, "presentes_por_mes", None)
    if rotas and presentes:   # las tardías (k = 3, 4) no miran la presencia de los meses rotos
        mod.presentes_por_mes = lambda *partes: {m: v for m, v in presentes(*partes).items() if m not in rotas}

    def una(s):
        return np.asarray(mod.train_and_predict(train, score, s, **kw), dtype=np.float64)

    # la ganancia de cada variable en los modelos del mes (para el drift de las importantes del controlador del mes
    # siguiente y para el tablero): se anota cada lgb.train sin cambiar nada de lo que entrena
    importancias, lgb_train = [], getattr(getattr(mod, "lgb", None), "train", None)
    if lgb_train:
        def anotar(*a, **k):
            b = lgb_train(*a, **k)
            importancias.append(pd.Series(b.feature_importance("gain"), index=b.feature_name()))
            return b
        mod.lgb.train = anotar
    try:
        probs = entrenar_semillas(una, semillas, paralelo, mod)
    finally:
        if lgb_train:
            mod.lgb.train = lgb_train
    reloj["entrenamiento"] = time.time()
    if lgb_train and importancias:
        imp = pd.concat(importancias, axis=1).fillna(0).mean(axis=1).sort_values(ascending=False).rename("ganancia")
        imp.rename_axis("variable").to_csv(est.predicciones / f"importancia_{mes}_{nombre}.csv")
    etapas = list(reloj)
    est.subtiempos = dict(getattr(est, "subtiempos", {}), **{f"{e}_{nombre}": round(reloj[e] - reloj[a], 1)
                                                             for a, e in zip(etapas, etapas[1:])})
    paso(f"{nombre}: " + ", ".join(f"{e} {reloj[e] - reloj[a]:.0f} s" for a, e in zip(etapas, etapas[1:])))
    if rotas and presentes:
        mod.presentes_por_mes = presentes
    p = np.mean(probs, axis=0)
    return pd.Series(p, index=score[C.ID].to_numpy()), H.envios(mod, p, train, score), entrenar, np.asarray(probs, dtype=np.float32)


def entrenar_semillas(una, semillas, paralelo, mod):
    """Las semillas a la vez en hilos, cada una con su parte de los núcleos redondeada para arriba (5 semillas: 4 hilos cada
    una en 18 núcleos; es 16 % más rápido que con 3, y LightGBM da lo mismo con cualquier cantidad de hilos)."""
    if paralelo <= 1:
        return [una(s) for s in semillas]
    a_la_vez = min(paralelo, len(semillas))
    mod.PARAMS["num_threads"] = max(1, math.ceil((os.cpu_count() or 1) / a_la_vez))
    hilos = ThreadPoolExecutor(max_workers=a_la_vez)
    try:
        probs = list(hilos.map(una, semillas))
    except BaseException:   # Ctrl-C: no esperar a que terminen las semillas (llega deshace el mes y sale)
        hilos.shutdown(wait=False, cancel_futures=True)
        raise
    hilos.shutdown()
    return probs


def tipos(d):
    """Como el arnés: ids enteros y decimales en float32 (lo mismo que vio el modelo en la validación)."""
    d[C.ID] = d[C.ID].astype(np.int64)
    d[C.MES] = d[C.MES].astype(np.int64)
    for c in d.columns:
        if d[c].dtype == np.float64:
            d[c] = d[c].astype(np.float32)
    return d


@contextmanager
def etapa(T, nombre):
    """Suma a T[nombre] los segundos de lo que corre adentro."""
    t = time.time()
    yield
    T[nombre] = round(T.get(nombre, 0) + time.time() - t, 1)


def sin_cortar(que, f, *a):
    """Lo que sólo avisa o ayuda a mirar (parte de datos, mediciones, señales, tablero) no puede cortar el mes: en el aula
    hay una sola oportunidad por mes y la lista ya está entregada o se entrega igual. Un fallo se anota y el mes sigue."""
    try:
        return f(*a)
    except Exception as e:
        paso(f"*** {que} falló ({type(e).__name__}: {e}); el mes sigue")


def tablero(est, modo=None):
    """El tablero ayuda a mirar, no a entregar. `modo` (simulacion, ensayo o aula) por defecto es el del último mes."""
    t = time.time()
    if sin_cortar("el tablero", tablero_aula.generar, est.decisiones, est.dashboard / "tablero.html", modo) is None:
        return
    ultimo = str(max(int(m) for m in est.decisiones))
    est.decisiones[ultimo].setdefault("tiempos", {})["tablero"] = round(time.time() - t, 1)   # se guarda con el próximo est.guardar()
    # Se guarda un tablero por mes, como quedó al cerrar ese mes
    shutil.copy(est.dashboard / "tablero.html", est.dashboard / f"tablero_{ultimo}.html")
    paso(f"tablero: {est.dashboard / f'tablero_{ultimo}.html'}")


def mismo_modelo(est):
    """Con el chico la alternativa es el mismo train.py que el modelo: entrenarla otra vez da el mismo puntaje."""
    a, b = (script(est, n) for n in ESTRATEGIAS)
    return a.exists() and b.exists() and a.read_bytes() == b.read_bytes()


def parte_de_datos(est, d, mes):
    """El parte de datos del mes contra el anterior (aula/parte.py): sólo avisa. Sin mes anterior o sin bandas.json no hay."""
    if C.sumar_meses(mes, -1) not in est.meses():
        return None
    if not (est.r / "bandas.json").exists():
        paso(f"sin parte de datos: falta bandas.json (python aula/parte.py --estado {est.r} --armar-bandas)")
        return None
    p = P.del_estado(est.r, d, mes)
    P.guardar(est.r, p)
    print(P.texto(p), flush=True)
    return P.decisiones(p)


def corte_del_mes(est, d, mes, args):
    """La cantidad de envíos del mes, igual para todas las estrategias, con lo que hay que anotar y las sombras."""
    fraccion = args.corte or est.config.get("corte", Z.CORTE)
    n, previo = int(d[C.ID].nunique()), C.sumar_meses(mes, -1)
    n_previo = est.decisiones[str(previo)]["clientes"] if str(previo) in est.decisiones else (len(est.ids(previo)) if previo in est.meses() else None)
    k, aviso = Z.corte(n, n_previo, fraccion)
    if aviso:
        paso(f"*** corte: {aviso}")
    return k, dict(fraccion=fraccion, k=k, n=n, n_previo=n_previo, guarda=bool(aviso), aviso=aviso), Z.sombras(n)


def variables_con_alerta(q):
    """Las filas de la calidad que el tablero muestra: rotas, con PSI alto, con saltos de nulos o de ceros o de escala."""
    cols = ["variable", "rota", "psi", "nulos", "nulos_ref", "ceros", "ceros_ref", "cambio_mediana", "psi_alto", "salto_nulos", "salto_ceros", "salto_escala"]
    alerta = q.rota | q.psi_alto | q.salto_nulos | q.salto_ceros | q.salto_escala.notna()
    return json.loads(q.loc[alerta, cols].to_json(orient="records"))


def decidir(args, est, previa):
    """Qué se entrega según aula/reglas.py con lo que se sabe antes de entrenar (archivo, saltos de escala, lo medido de
    m - 2). `--usar` gana y queda como cambio a mano. Devuelve (la estrategia entrenable que va primero, el resultado)."""
    if args.usar:
        usar = "modelo" if args.usar == "alternativa" and previa["alternativa_igual"] else args.usar   # el mismo train.py: no hay otra columna
        previa["cambio_a_mano"] = dict(usar=usar, motivo=getattr(args, "motivo", None) or "elegida a mano en el aula")
    r = R.evaluar(previa, est.decisiones, est.config)
    return (r["entrega"] if r["entrega"] in ESTRATEGIAS else "modelo"), r


def marcar_minuto(dec, t0):
    """El minuto en que salió la lista del titular (lo que mira la regla B3), cuente o no lo que se entregue."""
    dec["tiempos"]["hasta_lista"] = round(time.time() - t0, 1)
    dec["tiempos"]["minuto_lista"] = round((time.time() - t0) / 60, 1)
    dec["tiempos"].setdefault("minuto_entrega", dec["tiempos"]["minuto_lista"])   # si no salió antes el respaldo


def poner(est, mes, usar, envios=None):
    """Escribe la lista de la estrategia `usar` (el respaldo es una lista ya hecha al llegar el mes)."""
    entregar_respaldo(est, mes, envios) if usar == "respaldo" else escribir_lista(est, mes, usar, envios)


def reevaluar(est, mes, envios=None, primera=False, poner_lista=True):
    """Evalúa las reglas con lo que hay del mes, guarda su resultado y entrega lo que digan si cambió (o si es la primera
    entrega). Se vuelve a llamar cuando hay señales sin etiquetas, cuando llega el retador y cuando `entregar` cambia la lista."""
    dec = est.decisiones[str(mes)]
    r = R.evaluar(dec, est.decisiones, est.config)
    dec.update({k: r[k] for k in R.CAMPOS})
    dec["motivo"] = "; ".join([r["motivo"], *dec.get("notas", [])])
    if (m2 := r["efectos"]["no_medible"]) and str(m2) in est.decisiones:
        est.decisiones[str(m2)]["no_medible"] = True   # su clase salió de una presencia falsa (B2)
    fija = dec.get("lista_fija") and not r["a_mano"]   # entregada por el reloj o a mano antes del titular
    if poner_lista and not fija and (primera or r["entrega"] != dec["estrategia"]):
        poner(est, mes, r["entrega"], envios or dec.get("envios_a_mano"))
        if r["a_mano"]:
            dec["regla"] = "a_mano"
    est.guardar()
    return r


def semillas_del_mes(est, mes, pedidas):
    """`--semillas` gana; si no, las que pidió C3 en el mes anterior (lista tardía), y si no, SEMILLAS."""
    previo = (est.decisiones.get(str(C.sumar_meses(mes, -1))) or {}).get("siguiente") or {}
    if pedidas:
        return pedidas
    if previo.get("semillas"):
        paso(f"C3: la lista de {C.sumar_meses(mes, -1)} salió tarde, este mes van {previo['semillas']} semillas")
        return previo["semillas"]
    return SEMILLAS


def armar_reloj(est, mes, t0, modo, respaldo_sirve=True):
    """B3 a tiempo: si al minuto límite (desde que llegó el archivo) no hay lista del mes, se
    entrega el respaldo ahí mismo y se avisa; el titular sigue entrenando para el tablero y no la pisa. En la simulación
    el reloj no decide. Devuelve el Timer (o None)."""
    if modo == "simulacion":
        return None

    def vence():
        with ENTREGA:
            entregas = est.lista
            if (entregas / f"lista_{mes}.csv").exists():
                return
            if not respaldo_sirve or not (entregas / f"lista_{mes}_respaldo.csv").exists():
                paso(f"*** MINUTO {R.U['minuto'][1]} SIN LISTA DE {mes} Y SIN RESPALDO QUE SIRVA (ids que no coinciden o sin mes "
                     f"anterior): hay que esperar al titular ***")
                return
            shutil.copy(entregas / f"lista_{mes}_respaldo.csv", entregas / f"lista_{mes}.csv")
            shutil.copy(entregas / f"prediccion_{mes}_respaldo.csv", entregas / f"prediccion_{mes}.csv")
            est.reloj_vencio = est.minuto_entrega = round((time.time() - t0) / 60, 1)
            paso(f"*** MINUTO {R.U['minuto'][1]}: no salió la lista del titular; ENTREGA {mes}: el respaldo -> {entregas / f'lista_{mes}.csv'} ***")

    reloj = threading.Timer(max(0.0, R.U["minuto"][1] * 60 - (time.time() - t0)), vence)
    reloj.daemon = True
    reloj.start()
    return reloj


def anticipar_respaldo(est, mes, t0, regla):
    """Si antes de entrenar las reglas ya piden el respaldo (B2: filas de menos o bajas falsas, o su arrastre), sale ahora
    y no cuando termina el titular (con 39 % de filas de menos el titular tardó 13 min). El
    titular entrena igual, para el tablero, y no la pisa."""
    with ENTREGA:
        entregas = est.lista
        shutil.copy(entregas / f"lista_{mes}_respaldo.csv", entregas / f"lista_{mes}.csv")
        shutil.copy(entregas / f"prediccion_{mes}_respaldo.csv", entregas / f"prediccion_{mes}.csv")
        est.entrega_previa, est.minuto_entrega = regla["regla_que_decidio"], round((time.time() - t0) / 60, 1)
    paso(f"ENTREGA {mes}: el respaldo, ya ({regla['motivo']}) -> {entregas / f'lista_{mes}.csv'}; el titular entrena para el tablero")


def primera_entrega(est, mes, usar, envios):
    """La lista tiene que salir aunque las reglas fallen: en el aula hay una sola oportunidad por mes. Si ya hay una lista
    del mes (el reloj entregó el respaldo, o alguien lo hizo a mano con `entregar`), el titular no la pisa: queda fija
    hasta que `entregar --usar` la cambie a mano. El respaldo que B2 entregó al llegar el mes es
    provisorio; las reglas se evalúan con el titular ya listo y, si salió antes del minuto límite, lo reemplaza."""
    with ENTREGA:
        hay = (est.lista / f"lista_{mes}.csv").exists()
    if hay and est.entrega_previa == "B2" and not est.reloj_vencio:
        dec = est.decisiones[str(mes)]
        r = sin_cortar("las reglas (D1)", reevaluar, est, mes, envios, True)
        if r and r["entrega"] != "respaldo":
            dec["d1"] = dict(respaldo_minuto=est.minuto_entrega, titular_minuto=dec["tiempos"]["minuto_lista"], entrega=r["entrega"])
            est.guardar()
            paso(f"D1: la lista del titular salió al minuto {dec['tiempos']['minuto_lista']}, antes del {R.U['minuto'][1]}: "
                 f"ENTREGA {mes}: {r['entrega']} en lugar del respaldo del minuto {est.minuto_entrega}")
            return
    with ENTREGA:
        if (est.lista / f"lista_{mes}.csv").exists():
            dec = est.decisiones[str(mes)]
            origen = est.entrega_previa or ("reloj" if est.reloj_vencio else "a_mano")
            dec.update(estrategia="respaldo", regla=origen, lista_fija=True,
                       envios=len((est.lista / f"lista_{mes}.csv").read_text().split()))
            dec["tiempos"]["minuto_entrega"] = est.minuto_entrega
            paso(f"la lista del titular salió después de entregado el respaldo ({origen}): queda el respaldo "
                 f"(`entregar --usar modelo` la cambia a mano)")
            sin_cortar("las reglas", reevaluar, est, mes, None, False, False)
            return
    try:
        reevaluar(est, mes, envios, primera=True)
    except Exception as e:
        paso(f"*** las reglas fallaron ({type(e).__name__}: {e}); se entrega {usar}")
        poner(est, mes, usar, envios)


def armar_tabla(scores, puntaje_respaldo):
    """Una columna por estrategia; el respaldo es el puntaje del mes anterior (-1 para los clientes nuevos)."""
    tabla = pd.DataFrame(scores)
    if puntaje_respaldo is not None:
        tabla["respaldo"] = puntaje_respaldo.reindex(tabla.index)
    return tabla


def registrar(est, mes, tabla, nuevas, probs):
    """Lo que se calcula sin etiquetas cuando hay puntajes: señales de las estrategias `nuevas` y lo que depende de todas
    (concordancias, esperado). `probs` es {estrategia: probabilidades por semilla}. `agregar_estrategia` lo vuelve a llamar."""
    dec = est.decisiones[str(mes)]
    ks = {n: c["modelo"] for n, c in dec["cortes"].items() if n in tabla}
    previo = Z.previo_de(est, mes)
    senales, hist = dec.setdefault("sin_etiquetas", {}), dec.setdefault("hist_score", {})
    for n in nuevas:
        senales[n] = Z.senales(tabla[n], ks[n], previo, probs.get(n))
        hist[n] = np.histogram(np.log10(np.clip(tabla[n], 1e-5, 1)), bins=40, range=(-5, 0))[0].tolist()
    dec["estrategias"] = Z.estrategias(tabla)
    dec["concordancia"] = Z.concordancias(tabla, ks)
    dec["esperado"] = Z.esperado(est, mes, dec["estrategias"], ks)
    if dec.get("respaldo"):
        dec["respaldo"]["coincidencia"] = dec["concordancia"].get("modelo|respaldo")


def agregar_estrategia(est, mes, nombre, puntaje, experimento, semillas=0, entrena=(), probs=None, evaluar=True):
    """Suma una estrategia que llega después de la lista del titular: "grande" (la predicción del grande sola) o "retador" (E2: el chico con el grande reordenando los puestos 1.500-10.000). `puntaje`: Series indexada por
    número de cliente, todos los clientes del mes, mayor es primero. Va a los puntajes del mes con el mismo corte que las
    demás, calcula sus señales y, con `evaluar`, evalúa las reglas y regenera el tablero. `probs` (semillas x clientes, en
    el orden de `puntaje`) es opcional. Se entrega con `entregar --usar <nombre>`."""
    ruta = est.predicciones / f"{mes}.parquet"
    dec = est.decisiones[str(mes)]
    tabla = pd.read_parquet(ruta)
    puntaje = puntaje.reindex(tabla.index)
    if puntaje.isna().any():
        raise ValueError(f"{nombre} no puntuó a {int(puntaje.isna().sum())} clientes de {mes}")
    tabla[nombre] = puntaje
    tabla.to_parquet(ruta)
    tabla.rename_axis(C.ID).to_csv(est.lista / f"scores_{mes}.csv")
    if nombre in CUATRO:
        sin_cortar(f"la lista {CUATRO[nombre]}", lista_de, est, mes, nombre, tabla[nombre], dec["corte"]["k"])
    dec["cortes"][nombre] = {"modelo": dec["corte"]["k"]}
    dec["entrenamiento"][nombre] = dict(experimento=experimento, entrena=list(entrena), semillas=semillas)
    registrar(est, mes, tabla, [nombre], {} if probs is None else {nombre: probs})
    if not evaluar:
        est.guardar()
        return
    # E2 llega cuando la lista del titular ya pudo haberse subido; las reglas se evalúan (el tablero
    # muestra lo que recomiendan) pero la lista no cambia sola: se cambia a mano con `entregar --usar`
    r = sin_cortar("las reglas", reevaluar, est, mes, None, False, False)
    if r and r["entrega"] != dec["estrategia"]:
        dec["aviso_entrega"] = (f"las reglas recomiendan {r['entrega']} ({r['regla_que_decidio']}); sigue entregada "
                                f"{dec['estrategia']}: se cambia a mano con `entregar --usar {r['entrega']} --motivo ...`")
        dec["motivo"] = f"{dec['aviso_entrega']}. {dec['motivo']}"
        paso(f"*** {mes}: {dec['aviso_entrega']}")
    est.guardar()
    tablero(est, dec["modo"])


def grande_listo(est, mes):
    """El JSON que deja aula/grande_mes.py si su puntaje de `mes` ya está escrito; si no, None."""
    ruta = est.predicciones / f"grande_{mes}.json"
    info = C.leer_json(ruta) if ruta.exists() else {}
    return info if info.get("estado") == "listo" else None


def lanzar_grande(est, mes):
    """Arranca el grande de `mes` como proceso aparte, con menos prioridad que el chico. Devuelve el proceso (o None)."""
    if not est.config.get("grande"):
        return None
    sal = est.predicciones
    sal.mkdir(exist_ok=True)
    for viejo in sal.glob(f"grande_{mes}.*"):   # un "listo" de otra corrida de este mes no le gana al proceso nuevo
        viejo.unlink()
    cmd = [sys.executable, str(Path(__file__).with_name("grande_mes.py")), "--estado", str(est.r), "--mes", str(mes),
           "--semillas", str(est.config.get("grande_semillas", 1))] + (["--sin-escala"] if getattr(est, "sin_escala", False) else [])
    with open(sal / f"grande_{mes}.log", "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    paso(f"grande de {mes} ({est.config['grande']}): corriendo aparte")
    return proc


def esperar_grande(est, mes, proc):
    """Espera el puntaje del grande hasta que termine (no se corta solo; se corta con Ctrl-C). Devuelve
    si llegó."""
    while not grande_listo(est, mes):
        if proc.poll() is not None:
            break
        time.sleep(2)
    return grande_listo(est, mes) is not None


def sumar_retador(est, mes, proc, t0, modo_mes):
    """Cuando termina el grande, dos estrategias más: "grande" (su predicción sola) y "retador" (E2: el orden del chico
    con los puestos 1.500-10.000 reordenados por la mezcla 50/50 de puestos con el grande, aula/medio.py). Si el grande no
    llegó, ese mes no hay ninguna de las dos."""
    llego = esperar_grande(est, mes, proc)
    dec = est.decisiones[str(mes)]
    minuto = round((time.time() - t0) / 60, 1)
    if not llego:
        dec["grande"] = dict(usado=None, experimento=est.config["grande"], minuto=minuto,
                             motivo="el grande falló (ver predicciones/grande_*.log)")
        paso(f"*** sin grande ni retador en {mes}: {dec['grande']['motivo']}")
        est.guardar()
        return
    info = grande_listo(est, mes)
    grande = pd.read_parquet(est.predicciones / f"grande_{mes}.parquet")["grande"]
    chico = pd.read_parquet(est.predicciones / f"{mes}.parquet")["modelo"]
    dec["grande"] = dict(usado="fresco", experimento=est.config["grande"], minuto=minuto, segundos=info["segundos"],
                         semillas=info["semillas"], entrena=info["entrena"], modelo_de=mes)
    agregar_estrategia(est, mes, "grande", grande, est.config["grande"], info["semillas"], info["entrena"], evaluar=False)
    agregar_estrategia(est, mes, "retador", MEDIO.medio(chico, grande), f"{est.config['modelo']} + {est.config['grande']}",
                       info["semillas"], info["entrena"])
    paso(f"grande y retador de {mes}: el grande listo al minuto {minuto}")


def _llega(est, d, mes, cols, args, fuente, entrada):
    entrada = dict(entrada, filas=len(d))
    # el reloj de la clase corre desde que llega el archivo; con --t0 (un reenvío que rehace el mes), desde que llegó el primero
    t = getattr(args, "t0", None) or time.time() - entrada.get("tiempo_lectura", 0)
    T = {"lectura": entrada["tiempo_lectura"]} if "tiempo_lectura" in entrada else {}
    d = tipos(d)
    if str(mes) in est.decisiones:
        raise SystemExit(f"{mes} ya está procesado en {est.r}")
    previos = est.meses()
    if previos and mes != C.sumar_meses(previos[-1], 1):
        raise SystemExit(f"el último mes del estado es {previos[-1]}: el próximo tiene que ser {C.sumar_meses(previos[-1], 1)}")
    paso(f"== llega {mes} ({len(d):,} clientes) {fuente}")
    with etapa(T, "guardas"):
        estructura = M.estructura(est, d, mes)
    entrada.update({k: estructura[k] for k in ("filas_previo", "bajas_aparentes", "nuevos")} if estructura else {})
    k_mes, corte, ks_sombras = corte_del_mes(est, d, mes, args)
    with etapa(T, "respaldo"):
        respaldo, puntaje_respaldo = M.respaldo(est, d, mes, k_mes)   # antes que nada: si algo se cae, hay una lista
    sirve = bool(respaldo) and respaldo["envios"] >= k_mes / 2 and not ((estructura or {}).get("recomendacion") or {}).get("ids_reasignados")
    if respaldo:
        respaldo["sirve"] = sirve   # lo miran el reloj, B2 y B3
    shutil.rmtree(est.lista / str(mes), ignore_errors=True)   # las de un intento anterior del mes no se mezclan
    if respaldo and (est.lista / f"lista_{mes}_respaldo.csv").exists():
        sin_cortar("la lista E4", lista_de, est, mes, "respaldo")
    est.reloj_vencio, est.escala, est.entrega_previa, est.minuto_entrega = None, None, None, None   # antes del Timer
    est.reloj = armar_reloj(est, mes, t, args.modo, sirve)
    with etapa(T, "parte"):
        parte = sin_cortar("el parte de datos", parte_de_datos, est, d, mes)
    with etapa(T, "calidad"):
        ref = sin_cortar("la referencia de la calidad", M.referencia, est, mes, cols)
        q = sin_cortar("la calidad", M.calidad, d, ref, cols) if ref else None
        saltos = sin_cortar("los saltos de escala", saltos_de_escala, est, d, mes) or []
        anular = [v for v in (args.anular or "").split(",") if v]
        if args.anular_rotas and q is not None:
            anular += q.loc[q.rota, "variable"].tolist()
        for v in anular:
            d[v] = np.nan
        if q is not None:
            q.insert(0, "mes", mes)
            q["salto_escala"] = q.variable.map(dict(saltos))
            q.to_csv(est.alertas / f"calidad_{mes}.csv", index=False)
            paso(f"calidad: {int(q.rota.sum())} variables rotas, {len(saltos)} montos con salto de escala contra el mes anterior"
                 + (f", anuladas a mano: {', '.join(anular)}" if anular else ""))
        d.to_parquet(est.r / "crudo" / f"{mes}.parquet")
    with etapa(T, "controlador"):
        alertas = sin_cortar("el controlador", CONTROL.controlar, est, d, mes, entrada, estructura, q, cols)
    if alertas:
        paso(f"controlador {mes}: {alertas['color']} · " + " · ".join(f"{k} {alertas[k]['estado']}" for k in
                                                                  ("tipos", "columnas", "filas", "vacios_ceros", "drift"))
             + f" (alertas/alertas_{mes}.json)")
    est.proceso = None   # el grande arranca cuando sale la lista (abajo): no le saca Mac al chico
    cache_clase = {}
    with etapa(T, "medicion"):
        medidas = M.medir(est, mes, cache_clase)
        M.temprana(est, mes, cache_clase)
        sin_cortar("la medición ampliada", Z.ampliar, est, mes, cache_clase)
    if medidas:
        e = medidas[0]["mes"]
        r = est.decisiones[str(e)]["real"]
        paso(f"medido {e}: tapado (modo ensayo)" if args.modo == "ensayo" else
             f"medido {e}: la lista entregada ({r['envios']:,}) ganó {r['ganancia'] / 1e6:,.1f} M con {r['aciertos']} de {r['positivos']} BAJA+2")
    semillas = H.semillas("final", semillas_del_mes(est, mes, args.semillas))
    rotas = rupturas(est, mes, estructura)
    igual = mismo_modelo(est)
    notas = [f"corte: {corte['aviso']}"] if corte["guarda"] else []
    calidad = None if q is None else dict(rotas=q.loc[q.rota, "variable"].tolist(), psi_alto=int(q.psi_alto.sum()),
                                          salto_nulos=int(q.salto_nulos.sum()), salto_ceros=int(q.salto_ceros.sum()))
    disponibles = {n: {"modelo": k_mes} for n in ESTRATEGIAS if est.config.get(n) and not (igual and n == "alternativa")} | ({"respaldo": {"modelo": respaldo["envios"]}} if respaldo else {})
    # lo que se sabe antes de entrenar: el archivo, los saltos de escala, lo medido de m - 2 (el PSI y el reloj vienen después)
    previa = dict(mes=mes, modo=args.modo, entrada=entrada, estructura=estructura, respaldo=respaldo, tiempos=T, saltos_escala=saltos,
                  calidad=calidad, alternativa_igual=igual, cortes=disponibles)
    usar, regla = decidir(args, est, previa)
    cambio_a_mano = previa.get("cambio_a_mano")
    if regla["entrega"] == "respaldo" and respaldo:
        anticipar_respaldo(est, mes, t, regla)
    # La que se entrega se entrena primero y la lista sale apenas está (en el aula hay 15 minutos); la otra se entrena
    # después, para el tablero y para poder cambiar con `entregar --usar`. Si son el mismo train.py, se entrena una sola vez.
    orden = sorted((n for n in ESTRATEGIAS if est.config.get(n)), key=lambda n: n != usar)
    if igual:
        orden = orden[:1]
    scores, cortes, info, probs, fallaron = {}, {}, {}, {}, set()
    if respaldo:
        cortes["respaldo"] = {"modelo": respaldo["envios"]}
    base = dict(entrada=entrada, estructura=estructura, respaldo=respaldo, tiempos=T, modo=args.modo, alternativa_igual=igual)
    for nombre in orden:
        exp_id = est.config[nombre]
        try:
            mod = modulo(est, nombre)
            with etapa(T, nombre):
                s, k, meses_train, probs[nombre] = puntuar(est, mod, mes, semillas, cache_clase, PARALELO, rotas, nombre)
            T.update(getattr(est, "subtiempos", {}))
        except Exception as e:
            # En el aula hay una sola oportunidad: si falla la que se iba
            # a entregar, se entrega la otra; si falla la del tablero, la lista ya está entregada.
            fallaron.add(nombre)
            otra = [n for n in orden if n not in fallaron and n not in scores]
            if nombre == usar and not otra:
                raise
            paso(f"*** {nombre} ({exp_id}) falló: {type(e).__name__}: {e}"
                 + (f" -> se entrega {otra[0]}" if nombre == usar else " (la lista ya está entregada)"))
            if nombre == usar:
                notas.append(f"{nombre} ({exp_id}) falló ({type(e).__name__}), va {otra[0]}; la regla decía: {regla['motivo']}")
                usar = otra[0]
            continue
        scores[nombre], cortes[nombre] = s, {"modelo": k_mes}
        info[nombre] = dict(experimento=exp_id, entrena=meses_train, semillas=len(semillas), envios_train=int(k))
        np.save(est.predicciones / f"{mes}_semillas_{nombre}.npy", probs[nombre])
        paso(f"{nombre} ({exp_id}): entrenado con {meses_train}, {len(semillas)} semillas, el train.py proponía {k:,} envíos; se entregan {k_mes:,}")
        if igual:
            info["alternativa"] = dict(info[nombre], experimento=est.config.get("alternativa", exp_id), reusa=nombre)
            paso("la alternativa es el mismo train.py que el modelo: se reusa su predicción, no se entrena de nuevo")
        tabla = armar_tabla(scores, puntaje_respaldo)
        tabla.to_parquet(est.predicciones / f"{mes}.parquet")
        # el puntaje de cada estrategia por cliente, por si en clase se sube (numero_de_cliente, score) y no la lista
        tabla.rename_axis(C.ID).to_csv(est.lista / f"scores_{mes}.csv")
        if nombre == "modelo":
            sin_cortar("la lista E1", lista_de, est, mes, "modelo", tabla["modelo"], k_mes)
        if nombre == usar:
            est.decisiones[str(mes)] = dict(mes=mes, clientes=len(tabla), estrategia=usar, regla="modelo", envios=k_mes, motivo=regla["motivo"],
                                            cortes=cortes, entrenamiento=info, calibrado={}, fuente=fuente, anuladas=anular,
                                            saltos_escala=saltos, recomendada=regla["recomendada"], corte=corte, sombras=ks_sombras, parte=parte,
                                            calidad=calidad, calidad_vars=None if q is None else variables_con_alerta(q), alertas=alertas, notas=notas,
                                            segundos=round(time.time() - t, 1), escala=est.escala, **base)
            if cambio_a_mano:
                est.decisiones[str(mes)]["cambio_a_mano"] = cambio_a_mano
            marcar_minuto(est.decisiones[str(mes)], t)
            primera_entrega(est, mes, usar, args.envios)
            est.proceso = lanzar_grande(est, mes)   # con el grande de fondo, el chico tarda 13 min en vez de 8
        sin_cortar("las señales sin etiquetas", registrar, est, mes, tabla, [nombre], probs)
        sin_cortar("las reglas", reevaluar, est, mes)   # ya con el PSI y el reloj
        est.guardar()
        tablero(est, args.modo)
    if "modelo" in scores:   # las variables que más pesan en el titular (el tablero muestra 5)
        imp = sin_cortar("la importancia", CONTROL.importancia_por_variable, est, mes)
        if imp is not None:
            est.decisiones[str(mes)]["importancia"] = [dict(variable=v, pct=round(float(x), 2)) for v, x in imp.head(10).items()]
    if est.proceso and "modelo" in scores:
        with etapa(T, "espera_grande"):
            sin_cortar("el retador", sumar_retador, est, mes, est.proceso, t, args.modo)
    dec = est.decisiones[str(mes)]
    T["total"] = dec["segundos_total"] = round(time.time() - t, 1)
    est.guardar()
    tablero(est, args.modo)   # otra vez, con el total del mes (la copia por mes se había hecho antes)
    if est.reloj:
        est.reloj.cancel()


def entregar(est, mes, usar=None, envios=None, modo=None, motivo=None):
    """Cambia la lista de un mes ya procesado. Con `usar` es un cambio a mano (queda marcado, con su motivo) y las reglas
    se evalúan de nuevo; sin `usar` sólo cambian los envíos de la lista que está."""
    if str(mes) not in est.decisiones:   # sólo hay lista de respaldo (el mes no terminó de procesarse)
        return entregar_respaldo(est, mes, envios)
    dec = est.decisiones[str(mes)]
    if usar:
        dec.pop("lista_fija", None)
        dec["cambio_a_mano"] = dict(usar="modelo" if usar == "alternativa" and dec.get("alternativa_igual") else usar,
                                    motivo=motivo or f"{usar} elegida a mano con entregar" + (f", {envios:,} envíos" if envios else ""))
        reevaluar(est, mes, envios, primera=True)
    else:
        poner(est, mes, dec["estrategia"], envios)
        reevaluar(est, mes, poner_lista=False)
    tablero(est, modo)


def lista_de(est, mes, nombre, puntaje=None, k=None):
    """Las cuatro listas de cada mes en lista/<mes>/<estrategia>.csv (los ids, como lista_<mes>.csv) y
    <estrategia>_prediccion.csv (0/1 por cliente), cada una apenas sale; se elige a mano cuál sube. E4 es la de respaldo, ya
    hecha al llegar el mes; las demás, los `k` de arriba de `puntaje` (Series por cliente, mayor primero)."""
    carpeta = est.lista / str(mes)
    carpeta.mkdir(exist_ok=True)
    base = carpeta / CUATRO[nombre]
    if nombre == "respaldo":
        shutil.copy(est.lista / f"lista_{mes}_respaldo.csv", f"{base}.csv")
        shutil.copy(est.lista / f"prediccion_{mes}_respaldo.csv", f"{base}_prediccion.csv")
        k = len(Path(f"{base}.csv").read_text().split())
    else:
        lista = puntaje.sort_values(ascending=False, kind="mergesort").index[:k]
        pd.Series(lista).to_csv(f"{base}.csv", index=False, header=False)
        pd.DataFrame({C.ID: puntaje.index, "Predicted": puntaje.index.isin(lista).astype(int)}).to_csv(
            f"{base}_prediccion.csv", index=False)
    paso(f"LISTA {CUATRO[nombre]} de {mes}: {k:,} clientes -> {base}.csv")


def escribir_lista(est, mes, usar, envios=None):
    """Escribe lista_<mes>.csv y prediccion_<mes>.csv con la estrategia `usar` y los envíos del corte del mes (o `envios`)."""
    dec = est.decisiones[str(mes)]
    if usar == "alternativa" and dec.get("alternativa_igual"):
        usar = "modelo"   # es el mismo train.py: no hay otra columna de puntajes
    if usar not in dec["cortes"]:
        raise SystemExit(f"{usar} no tiene puntajes en {mes} (tiene: {', '.join(dec['cortes'])})")
    tabla = pd.read_parquet(est.predicciones / f"{mes}.parquet")
    k = int(envios) if envios else dec["cortes"][usar]["modelo"]
    if envios:
        dec["cortes"][usar]["a_mano"] = dec["envios_a_mano"] = k
    dec.update(estrategia=usar, regla="a_mano" if envios else "modelo", envios=k)
    lista = tabla[usar].sort_values(ascending=False, kind="mergesort").index[:k]
    pd.Series(lista).to_csv(est.lista / f"lista_{mes}.csv", index=False, header=False)
    pd.DataFrame({C.ID: tabla.index, "Predicted": tabla.index.isin(lista).astype(int)}).to_csv(est.lista / f"prediccion_{mes}.csv", index=False)
    est.guardar()
    paso(f"ENTREGA {mes}: {k:,} clientes ({usar}) -> {est.lista / f'lista_{mes}.csv'}")


def entregar_respaldo(est, mes, envios):
    """Entrega la lista de respaldo que se hizo al llegar el mes (sirve aunque el mes no haya terminado de procesarse)."""
    if envios:
        raise SystemExit("--envios no se combina con --usar respaldo: esa lista ya tiene su corte")
    entregas = est.lista
    origen = entregas / f"lista_{mes}_respaldo.csv"
    if not origen.exists():
        raise SystemExit(f"no hay lista de respaldo de {mes} en {entregas}")
    shutil.copy(origen, entregas / f"lista_{mes}.csv")
    shutil.copy(entregas / f"prediccion_{mes}_respaldo.csv", entregas / f"prediccion_{mes}.csv")
    k = len(origen.read_text().split())
    previo = C.sumar_meses(mes, -1)
    if str(mes) in est.decisiones:
        est.decisiones[str(mes)].update(estrategia="respaldo", regla="respaldo", envios=k)
        est.guardar()
    paso(f"ENTREGA {mes}: {k:,} clientes (respaldo: el puntaje de {previo} aplicado a los clientes que siguen) -> {entregas / f'lista_{mes}.csv'}")


class Estado(M.Estado):
    def __init__(self, ruta):
        super().__init__(ruta)
        cfg = self.r / "config.json"
        self.config = C.leer_json(cfg) if cfg.exists() else {}


def llega(est, d, mes, cols, args, fuente="", entrada=None):
    try:
        _llega(est, d, mes, cols, args, fuente, entrada or {})
    except BaseException:
        if isinstance(sys.exc_info()[1], KeyboardInterrupt):
            signal.signal(signal.SIGINT, signal.SIG_IGN)   # un segundo Ctrl-C no corta la limpieza (V10)
        if getattr(est, "reloj", None):
            est.reloj.cancel()
        p = getattr(est, "proceso", None)   # el grande no sigue corriendo si el mes se cae
        if p is not None and p.poll() is None:
            p.terminate()
        ruta = est.r / "decisiones.json"
        if not (ruta.exists() and str(mes) in C.leer_json(ruta)):
            M.deshacer(est, mes)   # la lista de respaldo queda: es lo que hay si el mes no salió
            print(f"\n*** falló {mes}: se deshizo lo de ese mes; el estado quedó como antes ***", flush=True)
        if isinstance(sys.exc_info()[1], KeyboardInterrupt):
            # Ctrl-C (o el corredor con un reenvío): salir ya, sin esperar a los hilos de LightGBM que siguen entrenando
            print(f"*** {mes} cortado a mano ***", flush=True)
            os._exit(130)
        raise


def ocupado(est):
    """Ninguna corrida se corta sola, así que el grande de un mes puede seguir corriendo cuando llega el
    siguiente. Dos `llega` sobre el mismo estado se pisarían decisiones.json (y el segundo limpiaría "a medias" el mes del
    primero): el segundo no arranca y avisa."""
    f = est.r / "llega.pid"
    texto = f.read_text().strip() if f.exists() else ""
    if not texto.isdigit() or int(texto) <= 0:
        return
    try:
        os.kill(int(texto), 0)
    except ProcessLookupError:   # quedó de un Ctrl-C (sale con os._exit) o de una terminal cerrada
        return
    except PermissionError:
        pass
    raise SystemExit(f"*** hay otro `llega` corriendo sobre {est.r} (pid {texto}), seguramente el grande del mes anterior. "
                     f"Esperá a que diga 'listo' o cortalo con Ctrl-C en su terminal (lo que ya salió queda en lista/<mes>/); "
                     f"después, otra vez este comando.")


def ultimo_entregable(est, usar):
    """El último mes procesado; con respaldo, el último que tiene su lista (aunque el mes no haya terminado)."""
    if usar == "respaldo":
        meses = [int(p.name.split("_")[1]) for p in est.lista.glob("lista_*_respaldo.csv")]
        if not meses:
            raise SystemExit("no hay ninguna lista de respaldo")
        return max(meses)
    return max(int(k) for k in est.decisiones)


def iniciar(est, hasta):
    d = pd.read_parquet(C.DATASET, filters=[(C.MES, "<=", hasta)])
    for m, g in tipos(d).groupby(C.MES):
        g.to_parquet(est.r / "crudo" / f"{m}.parquet")
    paso(f"historia previa {min(d[C.MES])}-{hasta} cargada (sin tocar: los modelos traen su propio tratamiento)")


def precalcular(est, meses_clase=3):
    """Deja calculadas (aula/guardadas.py) las variables de los meses de entrenamiento de las ventanas de los próximos
    `meses_clase` meses, del chico y del grande (cada uno con su ventana): en clase sólo falta calcular el mes que llega.
    Si un mes de la clase trae presencia falsa, su ventana es otra y se calcula entera, como siempre."""
    ultimo = est.meses()[-1]
    for nombre in ("modelo", "alternativa", "grande"):
        if not script(est, nombre).exists() or (nombre == "alternativa" and mismo_modelo(est)):
            continue
        mod = modulo(est, nombre)
        if "guardadas" not in inspect.signature(mod.make_features).parameters:
            continue
        n = int(getattr(mod, "MESES_ENTRENAMIENTO", 4))
        for j in range(1, meses_clase + 1):
            mes = C.sumar_meses(ultimo, j)
            entrenar = [C.sumar_meses(mes, -k) for k in range(n + 1, 1, -1)]   # lo que da ventana() sin presencia falsa
            desde = C.sumar_meses(entrenar[0], -int(getattr(mod, "HISTORIA_MESES", 2)) - int(getattr(mod, "HISTORIA_EXTRA", 0)))
            ya = [m for m in entrenar if m in est.meses()]
            if not ya:
                continue
            t = time.time()
            sub = corregir_escala(est, mod, pd.concat([est.crudo(m) for m in est.meses() if desde <= m <= ultimo],
                                                      ignore_index=True))
            variables(est, mod, nombre, sub, ya, desde)
            paso(f"precalcular {nombre} para {mes}: {ya[0]}-{ya[-1]} con la ventana desde {desde} ({time.time() - t:.0f} s)")


def hora_de_inicio(texto):
    """--t0: HH:MM[:SS] de hoy (lo que se anota en clase) o segundos epoch (lo que pasa el corredor)."""
    if ":" not in texto:
        return float(texto)
    hoy = dt.datetime.now()
    partes = [int(x) for x in texto.split(":")] + [0]
    return hoy.replace(hour=partes[0], minute=partes[1], second=partes[2], microsecond=0).timestamp()


def main():
    # Ctrl-C siempre corta, también si el proceso arrancó con SIGINT ignorado (lanzado en segundo plano): sin esto el corte de un reenvío esperaba a que el mes terminara solo
    signal.signal(signal.SIGINT, signal.default_int_handler)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("accion", choices=["simular", "llega", "entregar", "rehacer", "tablero", "precalcular"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--estado", default=str(C.RAIZ / "aula_estado"))
    ap.add_argument("--modelo", default="modelo_chico", help="CARPETA o CARPETA/ID (sólo al simular)")
    ap.add_argument("--grande", help="CARPETA o CARPETA/ID del grande que arma el retador, p. ej. modelo_grande/GE53 (sólo al simular)")
    ap.add_argument("--ritmo", type=float, help="simular: minutos entre la llegada de un mes y la del siguiente, como en "
                    "clase (por defecto, uno detrás del otro)")
    ap.add_argument("--grande-semillas", type=int, default=5, help="(sólo al simular)")
    ap.add_argument("--alternativa", help="CARPETA o CARPETA/ID; por defecto la de vigente.json del modelo (sólo al simular)")
    ap.add_argument("--desde", type=int, default=201912)
    ap.add_argument("--hasta", type=int, default=202006)
    ap.add_argument("--semillas", type=int, help=f"semillas del titular (por defecto {SEMILLAS}, o las que pidió C3 el mes anterior)")
    ap.add_argument("--usar", choices=ELEGIBLES, help="qué lista entregar (por defecto lo deciden las reglas de aula/reglas.py; esto las pisa y queda marcado); "
                    "grande, retador y respaldo sólo con entregar")
    ap.add_argument("--mes", type=int, help="llega: el mes de todo el archivo, sea cual sea su foto_mes; entregar: qué mes (por defecto el último)")
    ap.add_argument("--modo", choices=["simulacion", "ensayo", "aula"], help="se anota en decisiones (por defecto: simulacion al simular, aula al llegar)")
    ap.add_argument("--motivo", help="con --usar: por qué se cambia a mano la lista (queda en el tablero)")
    ap.add_argument("--envios", type=int, help="cantidad de envíos a mano (cambia el corte del mes)")
    ap.add_argument("--corte", type=float, help="fracción de los clientes del mes que se entrega (por defecto la de config.json, 0,028)")
    ap.add_argument("--anular", help="variables a pasar a NA en el mes que llega, separadas por comas")
    ap.add_argument("--anular-rotas", action="store_true", help="pasar a NA las variables que la calidad marca como rotas")
    ap.add_argument("--t0", type=hora_de_inicio, help="llega: desde cuándo corre el reloj del mes: HH:MM[:SS] de hoy (la hora en que "
                    "liberaron el archivo; en un reenvío, la del primero) o segundos epoch")
    ap.add_argument("--sin-escala", action="store_true", help="llega: no corregir saltos de escala aunque el train.py lo pida (CORREGIR_ESCALA)")
    a = ap.parse_args()
    if a.usar in ("grande", "retador", "respaldo") and a.accion != "entregar":
        ap.error(f"--usar {a.usar} sólo va con la acción entregar")
    if a.corte is not None and not 0 < a.corte < 0.2:
        ap.error("--corte es una fracción de los clientes, por ejemplo 0.028")
    if a.accion in ("simular", "llega"):
        a.modo = a.modo or ("simulacion" if a.accion == "simular" else "aula")
    columnas = [c for c in M.columnas_referencia() if c != C.CLASE]
    cols = [c for c in columnas if c not in (C.ID, C.MES)]
    if a.accion == "simular":
        if Path(a.estado).exists():
            shutil.rmtree(a.estado)
        est = Estado(a.estado)
        est.config = {"modelo": congelar(est, "modelo", a.modelo),
                      "alternativa": congelar(est, "alternativa", a.alternativa or a.modelo.split("/")[0],
                                              alternativa=not a.alternativa),
                      "corte": a.corte or Z.CORTE}
        if a.grande:
            est.config.update(grande=congelar(est, "grande", a.grande), grande_semillas=a.grande_semillas)
        C.guardar_json(est.config, est.r / "config.json")
        describir_estrategias(est)
        iniciar(est, C.sumar_meses(a.desde, -1))
        m = a.desde
        while m <= a.hasta:
            # las bandas del parte con lo que se sabía antes de que llegue m (fuera del reloj del mes)
            P.escribir_bandas(est.r, C.sumar_meses(m, -1))
            t_mes = time.time()
            llega(est, pd.read_parquet(C.DATASET, filters=[(C.MES, "==", m)]), m, cols, a, "dataset")
            if a.ritmo and m < a.hasta:
                time.sleep(max(0.0, a.ritmo * 60 - (time.time() - t_mes)))
            m = C.sumar_meses(m, 1)
        paso(f"bandas del parte de datos: {len(P.escribir_bandas(est.r, a.hasta)['variables'])} variables hasta {a.hasta}")
        precalcular(est)
    elif a.accion == "llega":
        est = Estado(a.estado)
        est.sin_escala = a.sin_escala
        ocupado(est)
        (est.r / "llega.pid").write_text(str(os.getpid()))
        M.limpiar_a_medias(est)   # un kill -9 anterior
        t = time.time()
        d, archivos, entrada = M.leer_entrada(a.args, columnas)
        nuevos, viejos = M.asignar_mes(est, d, a.mes, entrada)
        entrada["tiempo_lectura"] = round(time.time() - t, 1)
        for archivo in map(Path, a.args):   # el archivo tal como llegó queda en entrada/ (si no se lo dejó ahí)
            if archivo.resolve().parent != est.entrada.resolve():
                shutil.copy2(archivo, est.entrada / archivo.name)
        for m in sorted(viejos):
            M.comparar_reenviado(est, viejos[m], m, ", ".join(archivos))
        if not nuevos:
            paso("el archivo no trae ningún mes nuevo")
        for m in sorted(nuevos):
            llega(est, nuevos[m], m, cols, a, ", ".join(archivos), entrada)
            entrada["tiempo_lectura"] = 0   # se leyó una sola vez
        (est.r / "llega.pid").unlink(missing_ok=True)
    elif a.accion == "entregar":
        est = Estado(a.estado)
        entregar(est, a.mes or ultimo_entregable(est, a.usar), a.usar, a.envios, a.modo, a.motivo)
    elif a.accion == "rehacer":
        M.rehacer(Estado(a.estado), a.mes)
    elif a.accion == "precalcular":
        precalcular(Estado(a.estado))
    else:
        tablero(Estado(a.estado), a.modo)
    paso("listo")


if __name__ == "__main__":
    main()
