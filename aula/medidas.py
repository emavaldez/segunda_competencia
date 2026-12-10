"""Lo que aula.py calcula alrededor de la entrega, aparte de entrenar: el corte del mes y sus sombras, las señales que se
pueden calcular sin etiquetas (al entregar) y la medición ampliada de lo entregado hace dos meses (al llegar la verdad).

Los números de la medición salen de `banda` (acá mismo) y de `comun/prepare.py: ganancia_suavizada`. Nada de acá lee
archivos fuera del estado; lo que se guarda en `decisiones[mes]` son los diccionarios que arman estas funciones.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import util as C
import mes as M

sys.path.insert(0, str(C.RAIZ / "comun"))
import prepare as H  # noqa: E402

GAN, COSTO = C.GAN_ACIERTO, C.COSTO_ESTIMULO
# Corte: 2,8 % de los clientes del mes; si el mes cambia de tamaño más de 10 % contra el anterior, la cantidad fija
# FIJO (3,3 % de 131.700 clientes).
CORTE, FIJO, CAMBIO_MAX = 0.028, 4346, 0.10
SOMBRAS = {"3.3": 0.033, "3.0": 0.030, "2.5": 0.025}   # se guardan, no se entregan; además de FIJO
GRILLA = (0.025, 0.028, 0.030, 0.033, 0.036)
CURVA = range(1, 20001, 25)   # puestos de la curva fina (el HTML pesa menos de 2 MB)
REMUESTREOS, BLOQUE, SEMILLA = 200, 50, 20261201
ORDEN = ("modelo", "alternativa", "grande", "retador", "respaldo")   # el titular siempre primero
TITULAR = "modelo"


def corte(n, n_previo, fraccion=CORTE):
    """Cantidad de envíos del mes: round(fracción · n), n = clientes únicos del mes. Devuelve (k, aviso o None)."""
    if n_previo and abs(n / n_previo - 1) > CAMBIO_MAX:
        return FIJO, (f"el mes tiene {n:,} clientes contra {n_previo:,} el anterior ({100 * (n / n_previo - 1):+.1f} %, más de "
                      f"{100 * CAMBIO_MAX:.0f} %): el corte fijo no vale y se entregan {FIJO:,} (la cantidad de 2019)")
    return int(round(fraccion * n)), None


def sombras(n):
    return {r: int(round(f * n)) for r, f in SOMBRAS.items()} | {str(FIJO): FIJO}


def top(serie, k):
    """Los ids de los k de mayor puntaje, con el mismo desempate que la entrega."""
    return serie.sort_values(ascending=False, kind="mergesort").index[:k]


def estrategias(tabla):
    return [n for n in ORDEN if n in tabla]


# ---------------------------------------------------------------- señales sin etiquetas (al entregar)

def previo_de(est, mes):
    """(puntajes, cortes) del mes anterior, o None si no se guardaron."""
    p = C.sumar_meses(mes, -1)
    ruta = est.predicciones / f"{p}.parquet"
    if str(p) not in est.decisiones or not ruta.exists():
        return None
    return pd.read_parquet(ruta), est.decisiones[str(p)]["cortes"]


def senales(serie, k, previo, probs=None):
    """Para un puntaje: media, PSI contra el mes anterior (deciles del mes anterior), % de la lista que ya estaba en la
    del mes anterior y, si hay probabilidades por semilla (semillas x clientes), cuánto coincide cada semilla con el ensamble."""
    s = dict(media=float(serie.mean()))
    if previo is not None and serie.name in previo[0]:
        tabla, cortes = previo
        ant = tabla[serie.name].to_numpy(np.float64)
        bordes = C.bordes_psi(ant)
        s["psi_puntaje"] = C.psi(C.proporciones_psi(ant, bordes), C.proporciones_psi(serie.to_numpy(np.float64), bordes))
        s["lista_repetida"] = len(top(serie, k).intersection(top(tabla[serie.name], cortes[serie.name]["modelo"]))) / k
    if probs is not None:
        ens = np.argsort(-serie.to_numpy(), kind="mergesort")[:k]
        s["concordancia_semillas"] = float(np.mean([len(np.intersect1d(np.argsort(-p, kind="mergesort")[:k], ens)) / k for p in probs]))
    return s


def concordancias(tabla, ks):
    """Cuánto coinciden las listas de cada par de estrategias (clientes en las dos / k)."""
    cols = estrategias(tabla)
    listas = {n: top(tabla[n], ks[n]) for n in cols}
    return {f"{a}|{b}": len(listas[a][:min(ks[a], ks[b])].intersection(listas[b][:min(ks[a], ks[b])])) / min(ks[a], ks[b])
            for i, a in enumerate(cols) for b in cols[i + 1:] if min(ks[a], ks[b]) > 0}   # un respaldo vacío (ids nuevos) no tiene lista


def esperado(est, mes, nombres, ks):
    """Lo que se espera ganar con cada estrategia, sólo con lo medido hasta m - 2: centro con la precisión media de los últimos
    3 meses medidos; rango con la mejor y la peor de toda la historia. Es memoria, no una medición."""
    hasta = C.sumar_meses(mes, -2)
    out = {}
    for n in nombres:
        h = [d["medido"][n]["precision"] for m, d in sorted(est.decisiones.items()) if int(m) <= hasta and n in d.get("medido", {})]
        out[n] = None if not h or n == "respaldo" else dict(
            centro=_ganancia_esperada(np.mean(h[-3:]), ks[n]), bajo=_ganancia_esperada(min(h), ks[n]),
            alto=_ganancia_esperada(max(h), ks[n]), meses=min(3, len(h)))
    return {n: v for n, v in out.items() if v}


def _ganancia_esperada(precision, k):
    return float(k * (GAN + COSTO) * precision - COSTO * k)


# ---------------------------------------------------------------- medición ampliada (al llegar la verdad)

def banda(orden_p, y):
    """Promedio de la ganancia acumulada para cortes entre el 2 % y el 5 % de los clientes del mes: lo que se cobra cuando
    no se sabe dónde cae el pico; menos ruidosa que la ganancia en un solo corte."""
    o = np.argsort(-orden_p, kind="stable")
    g = np.cumsum(np.where(np.asarray(y)[o], GAN, -COSTO))
    a, b = int(round(0.02 * len(y))), int(round(0.05 * len(y)))
    return float(g[a - 1:b].mean())


def medir_estrategia(p, y, k, o, ks_sombras):
    """Todo lo que se sabe de un puntaje cuando se conoce la clase: lista, banda, meseta, AUC, lift, recall, precisión, la
    ganancia con la grilla de cortes y con las sombras. `o` es el orden por puntaje (de mayor a menor)."""
    n, P = len(y), int(y.sum())
    cur = np.cumsum(np.where(y[o], GAN, -COSTO))
    acum = np.cumsum(y[o])
    tasa = max(P, 1) / n
    lift = lambda f: float(acum[max(int(n * f), 1) - 1] / max(int(n * f), 1) / tasa)
    tp = int(acum[k - 1])
    return dict(lista=float(cur[k - 1]), banda=banda(p, y), meseta=float(H.ganancia_suavizada(p, y)[0]), auc=C.auc(y, p),
                lift_1=lift(0.01), lift_5=lift(0.05), aciertos=tp, envios=k, positivos=P, techo=P * GAN,
                recall=tp / max(P, 1), precision=tp / k,
                grilla={f"{100 * f:.1f}": float(cur[int(round(f * n)) - 1]) for f in GRILLA},
                sombras={r: dict(envios=kk, aciertos=int(acum[kk - 1]), ganancia=float(cur[kk - 1])) for r, kk in ks_sombras.items()}), cur


def remuestrear(ordenes, y, ks, rng, veces=REMUESTREOS):
    """Remuestreo de clientes con pesos Poisson(1), el mismo para todas las estrategias (por eso las diferencias son
    pareadas). Devuelve {estrategia: {lista, banda}}, un valor por remuestreo. La banda se calcula como `banda`, pero con
    pesos, sólo sobre el 7 % de arriba, que es donde caen los cortes de 2 a 5 %."""
    n = len(y)
    val = np.where(y, GAN, -COSTO)
    m = {e: max(int(0.07 * n) + 1, ks[e]) for e in ordenes}
    out = {e: dict(lista=[], banda=[]) for e in ordenes}
    for _ in range(0, veces, BLOQUE):
        W = rng.poisson(1.0, (BLOQUE, n))
        total = W.sum(axis=1)[:, None]
        for e, o in ordenes.items():
            w = W[:, o[:m[e]]].astype(np.float64)
            v = val[o[:m[e]]]
            out[e]["lista"].append(w[:, :ks[e]] @ v[:ks[e]])
            c = np.cumsum(w, axis=1)
            sel = (c >= 0.02 * total) & (c <= 0.05 * total) & (w > 0)
            out[e]["banda"].append((w * np.cumsum(w * v, axis=1) * sel).sum(axis=1) / (w * sel).sum(axis=1))
    return {e: {k: np.concatenate(v) for k, v in d.items()} for e, d in out.items()}


def pareado(medido, rep):
    """Cada estrategia contra el titular: diferencia observada (lista y banda), su desvío por remuestreo pareado, el
    intervalo de 95 % y la proporción de remuestreos a favor."""
    out = {}
    for e in rep:
        if e == TITULAR or TITULAR not in rep:
            continue
        out[f"{e}|{TITULAR}"] = {}
        for que in ("lista", "banda"):
            d = rep[e][que] - rep[TITULAR][que]
            out[f"{e}|{TITULAR}"][que] = dict(dif=medido[e][que] - medido[TITULAR][que], desvio=float(d.std()),
                                              lo=float(np.quantile(d, 0.025)), hi=float(np.quantile(d, 0.975)), p_favor=float((d > 0).mean()))
    return out


def ampliar(est, mes_llega, cache_clase):
    """Con la clase de m - 2 completa: lo medido de cada estrategia (incluido el respaldo), sus curvas finas, las
    diferencias pareadas y lo que se agrega a `real`. Devuelve el mes medido o None."""
    e = C.sumar_meses(mes_llega, -2)
    ruta = est.predicciones / f"{e}.parquet"
    if not ruta.exists() or str(e) not in est.decisiones or "real" not in est.decisiones[str(e)]:
        return None
    s = pd.read_parquet(ruta)
    dec = est.decisiones[str(e)]
    cl = M.clase(est, e, mes_llega, cache_clase).reindex(s.index)
    y = (cl == "BAJA+2").to_numpy()
    n = len(y)
    ks = {c: int(dec["cortes"].get(c, {}).get("modelo", dec["envios"])) for c in s.columns}
    ks_sombras = dec.get("sombras") or sombras(n)
    ordenes = {c: np.argsort(-s[c].to_numpy(), kind="stable") for c in s.columns}
    medido, curvas = {}, {}
    for c in estrategias(s):
        medido[c], cur = medir_estrategia(s[c].to_numpy(), y, ks[c], ordenes[c], ks_sombras)
        x = list(CURVA)[:max(1, (min(n, 20000) - 1) // 25 + 1)]
        curvas[c] = dict(x=x, g=[int(round(v, -3)) for v in cur[np.array(x) - 1]])
    rep = remuestrear(ordenes, y, ks, np.random.default_rng(SEMILLA))
    for c in medido:
        medido[c]["desvio"] = float(rep[c]["lista"].std())
    dec.update(medido=medido, curvas=curvas, pareado=pareado(medido, rep))
    real = dec["real"]
    P = real["positivos"]
    lista = pd.read_csv(est.lista / f"lista_{e}.csv", header=None)[0].to_numpy()
    val = np.where(cl.reindex(lista).to_numpy() == "BAJA+2", GAN, -COSTO)
    w = np.random.default_rng(SEMILLA).poisson(1.0, (REMUESTREOS, len(val)))
    real.update(techo=P * GAN, recall=real["aciertos"] / max(P, 1), precision=real["aciertos"] / max(real["envios"], 1), desvio=float((w @ val).std()))
    if "respaldo" in medido:
        real["ganancia_respaldo"] = medido["respaldo"]["lista"]
    return e
