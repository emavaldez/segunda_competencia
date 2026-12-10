"""Piezas del aula que usa aula.py: el estado (meses que llegaron, decisiones), la lectura de la entrada, la calidad de
datos, la clase con lo que se sabe, la medición de lo entregado, las guardas de estructura, el respaldo y deshacer un mes.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import util as C

VENTANA = 6   # meses anteriores con que se arma la referencia de la calidad

T0 = time.time()


def paso(t):
    print(f"[{time.time() - T0:6.1f}s] {t}", flush=True)


# El pipeline: el archivo del mes va a entrada/ y su lectura a crudo/ (la historia, un parquet por mes);
# el controlador deja alertas/; las variables de cada mes van a fe_historico/; estrategias/ tiene el script de
# reentrenamiento y predicción de cada estrategia; salen lista/ (los entregables), predicciones/ (el histórico de
# probabilidades de todas las estrategias) y dashboard/ (los tableros).
CARPETAS = ("entrada", "crudo", "alertas", "fe_historico", "estrategias", "lista", "predicciones", "dashboard")


class Estado:
    def __init__(self, ruta):
        self.r = Path(ruta)
        for sub in CARPETAS:
            (self.r / sub).mkdir(parents=True, exist_ok=True)
        self.entrada, self.alertas, self.fe_historico, self.estrategias, self.lista, self.predicciones, self.dashboard = (
            self.r / s for s in CARPETAS if s != "crudo")
        self.decisiones = C.leer_json(self.r / "decisiones.json") if (self.r / "decisiones.json").exists() else {}
        s = self.r / "seguimiento.csv"
        # sin meses medidos todavía, to_csv deja un archivo sin columnas (un salto de línea)
        self.seguimiento = pd.read_csv(s) if s.exists() and s.stat().st_size > 1 else pd.DataFrame()

    def meses(self):
        # sólo AAAAMM.parquet: una copia con tar o zip desde la Mac trae archivos ocultos "._AAAAMM.parquet"
        return sorted(int(p.stem) for p in (self.r / "crudo").glob("*.parquet") if p.stem.isdigit())

    def crudo(self, m, columnas=None):
        return pd.read_parquet(self.r / "crudo" / f"{m}.parquet", columns=columnas)

    def ids(self, m):
        return set(self.crudo(m, [C.ID])[C.ID].tolist())

    def guardar(self):
        C.guardar_json(self.decisiones, self.r / "decisiones.json")
        tmp = self.r / "seguimiento.csv.tmp"   # atómico, como guardar_json
        self.seguimiento.to_csv(tmp, index=False)
        tmp.replace(self.r / "seguimiento.csv")


def columnas_referencia():
    import pyarrow.parquet as pq
    return pq.read_schema(C.DATASET).names


def clase(est, mes, hasta, cache=None):
    """Clase de `mes` sabiendo hasta `hasta`: completa, sólo BAJA+1 o nada."""
    cache = {} if cache is None else cache
    for k in (mes, C.sumar_meses(mes, 1), C.sumar_meses(mes, 2)):
        if k <= hasta and k not in cache and k in est.meses():
            cache[k] = est.ids(k)
    base = est.crudo(mes, [C.ID])[C.ID].to_numpy()
    m1, m2 = C.sumar_meses(mes, 1), C.sumar_meses(mes, 2)
    out = np.full(len(base), None, dtype=object)
    if m2 <= hasta:
        en1 = np.fromiter((c in cache[m1] for c in base), bool, len(base))
        en2 = np.fromiter((c in cache[m2] for c in base), bool, len(base))
        out = np.where(~en1, "BAJA+1", np.where(~en2, "BAJA+2", "CONTINUA")).astype(object)
    elif m1 <= hasta:
        en1 = np.fromiter((c in cache[m1] for c in base), bool, len(base))
        out[~en1] = "BAJA+1"
    return pd.Series(out, index=base, name=C.CLASE)


def referencia(est, mes, cols):
    previos = [m for m in est.meses() if m < mes][-VENTANA:]
    if not previos:
        return None
    r = pd.concat([est.crudo(m, cols) for m in previos], ignore_index=True)
    if len(r) > 400_000:
        r = r.sample(400_000, random_state=1)
    ref = C.referencia_calidad(r, cols)
    ref["mediana"] = {c: (float(np.nanmedian(r[c])) if r[c].notna().any() else None) for c in cols}
    ref["meses"] = previos
    return ref


def calidad(d, ref, cols):
    filas = []
    for c in cols:
        x = d[c].to_numpy(dtype=np.float64)
        nul, cer = float(np.mean(~np.isfinite(x))), float(np.mean(x == 0))
        p = C.psi(np.asarray(ref["proporciones"][c]), C.proporciones_psi(x, np.asarray(ref["bordes"][c])))
        filas.append(dict(variable=c, nulos=nul, nulos_ref=ref["nulos"][c], ceros=cer, ceros_ref=ref["ceros"][c], psi=p,
                          mediana=float(np.nanmedian(x)) if np.isfinite(x).any() else None, mediana_ref=ref["mediana"][c]))
    q = pd.DataFrame(filas)
    q["rota"] = ((q.ceros >= 0.99) & (q.ceros_ref < 0.9)) | ((q.nulos >= 0.99) & (q.nulos_ref < 0.9))
    q["salto_nulos"] = (q.nulos - q.nulos_ref).abs() >= 0.2
    q["salto_ceros"] = (q.ceros - q.ceros_ref).abs() >= 0.2
    q["psi_alto"] = q.psi >= 0.25
    q["cambio_mediana"] = (q.mediana / q.mediana_ref.where(q.mediana_ref.abs() > 0)).round(3)
    return q


def medir(est, mes_llega, cache_clase):
    """Con el mes que llega se completa la clase de dos meses antes: se mide todo lo que se entregó para ese mes."""
    e = C.sumar_meses(mes_llega, -2)
    ruta = est.predicciones / f"{e}.parquet"
    if not ruta.exists() or str(e) not in est.decisiones:
        return []
    s = pd.read_parquet(ruta)
    cl = clase(est, e, mes_llega, cache_clase).reindex(s.index)
    y2 = (cl == "BAJA+2").to_numpy()
    yc = cl.isin(["BAJA+1", "BAJA+2"]).to_numpy()
    dec = est.decisiones[str(e)]
    filas, curvas = [], {}
    for n in s.columns:
        met, curva = C.metricas(y2, s[n].to_numpy(), ychurn=yc)
        paso_c = max(1, len(curva) // 400)
        curvas[n] = {"x": list(range(1, len(curva) + 1, paso_c)), "g": curva[::paso_c].round(0).tolist()}
        for regla, k in dec["cortes"].get(n, {}).items():
            filas.append(dict(mes=e, conocido_en=mes_llega, estrategia=n, regla=regla, envios=int(k),
                              ganancia=float(curva[max(int(k), 1) - 1]), auc=met["auc"], auc_baja12=met["auc_baja12"],
                              ganancia_meseta=met["ganancia_meseta"], envios_meseta=met["envios_meseta"],
                              frac_meseta=met["envios_meseta"] / met["filas"], ganancia_max=met["ganancia_max"],
                              envios_max=met["envios_max"], precision_media=met["precision_media"], ks=met["ks"],
                              lift_1pct=met["lift_1pct"], lift_5pct=met["lift_5pct"], positivos=met["positivos"],
                              filas=met["filas"], entregada=(n == dec["estrategia"] and regla == dec["regla"])))
    lista = pd.read_csv(est.lista / f"lista_{e}.csv", header=None)[0]
    real = cl.reindex(lista.to_numpy())
    dec["real"] = dict(ganancia=int((real == "BAJA+2").sum()) * C.GAN_ACIERTO - int((real != "BAJA+2").sum()) * C.COSTO_ESTIMULO,
                       aciertos=int((real == "BAJA+2").sum()), envios=len(lista), positivos=int(y2.sum()), conocido_en=mes_llega)
    dec["curvas"] = curvas
    est.seguimiento = pd.concat([est.seguimiento, pd.DataFrame(filas)], ignore_index=True)
    return filas


def temprana(est, mes_llega, cache_clase):
    """El mes anterior ya tiene BAJA+1: AUC contra BAJA+1 como aviso temprano."""
    e = C.sumar_meses(mes_llega, -1)
    ruta = est.predicciones / f"{e}.parquet"
    if not ruta.exists() or str(e) not in est.decisiones:
        return
    s = pd.read_parquet(ruta)
    y1 = (clase(est, e, mes_llega, cache_clase).reindex(s.index) == "BAJA+1").to_numpy()
    est.decisiones[str(e)]["auc_baja1"] = {n: C.auc(y1, s[n].to_numpy()) for n in s.columns}


def deshacer(est, mes):
    """Borra lo que dejó `mes` (la lista de respaldo queda: la borra `rehacer`). El archivo de entrada/ queda: es lo que
    llegó. fe_historico/ también: su clave lleva la huella del crudo, así que un reenvío no lo usa y un relanzamiento con
    el mismo archivo sí. El puntaje "listo" del grande del mes no vale para un reenvío."""
    for carpeta, patron in ((est.r / "crudo", f"{mes}.parquet"), (est.alertas, f"*_{mes}.*"),
                            (est.predicciones, f"{mes}.parquet"), (est.predicciones, f"{mes}_semillas_*.npy"),
                            (est.predicciones, f"*_{mes}.*"), (est.predicciones, f"*_{mes}_*"), (est.lista, f"*_{mes}.csv"),
                            (est.dashboard, f"tablero_{mes}.html")):
        for f in carpeta.glob(patron):
            f.unlink()
    for f in (est.lista / str(mes)).glob("E[123]_*"):   # las cuatro listas del mes (aula.lista_de); E4 queda, como el respaldo
        f.unlink()


def limpiar_a_medias(est):
    """Deshace los meses cuyo crudo está pero no su decisión (el proceso se mató sin poder deshacerlos). Devuelve cuáles."""
    a_medias = [m for m in est.meses() if m > max(int(k) for k in est.decisiones)]
    for m in a_medias:
        deshacer(est, m)
    if a_medias:
        paso(f"{', '.join(map(str, a_medias))} a medias: deshecho; el último mes del estado es {max(int(k) for k in est.decisiones)}")
    return a_medias


def rehacer(est, mes=None):
    """Deshace un mes como si no hubiera llegado (también lo que se midió con él). Con `mes` (el de la clase),
    sólo ése: si quedó a medias lo limpia; si no está, no toca nada (después de un Ctrl-C, `llega` ya lo deshizo);
    si no es el último, no lo deshace. Sin `mes`: el mes a medias si hay, si no el último."""
    if mes is not None and mes not in est.meses() and str(mes) not in est.decisiones:
        paso(f"{mes} no está en el estado: nada que deshacer (el último mes es {max(int(k) for k in est.decisiones)})")
        return
    if limpiar_a_medias(est):
        return
    ultimo = max(int(k) for k in est.decisiones)
    if mes is not None and mes != ultimo:
        raise SystemExit(f"{mes} no es el último mes del estado ({ultimo}): no se deshace")
    mes = ultimo
    deshacer(est, mes)
    for f in est.lista.glob(f"*_{mes}_respaldo.csv"):
        f.unlink()
    del est.decisiones[str(mes)]
    e2, e1 = str(C.sumar_meses(mes, -2)), str(C.sumar_meses(mes, -1))
    for k in ("real", "curvas", "medido", "pareado", "no_medible"):   # todo lo que se escribió de m − 2 al llegar m
        est.decisiones.get(e2, {}).pop(k, None)
    est.decisiones.get(e1, {}).pop("auc_baja1", None)
    if len(est.seguimiento):
        est.seguimiento = est.seguimiento[est.seguimiento.conocido_en != mes]
    est.guardar()
    paso(f"{mes} deshecho: el último mes del estado es {max(int(k) for k in est.decisiones)}")


def aviso(avisos, nivel, texto):
    """Un aviso de la entrada: se imprime y queda en decisiones (nivel: info, amarillo o rojo)."""
    avisos.append(dict(nivel=nivel, texto=texto))
    paso(f"[{nivel}] {texto}")


def leer_entrada(rutas, columnas):
    """Lee los archivos y avisa lo que hubo que arreglar. El mes queda sin interpretar (ver asignar_mes)."""
    d, archivos, info = C.leer(rutas, columnas)
    avisos = []
    for a in info["archivos"]:
        formato = a["formato"] if a["formato"] != "csv" else f"csv {a['codificacion']}, separador {a['separador']!r}, decimal {a['decimal']!r}" + (f", miles {a['miles']!r}" if a["miles"] else "")
        aviso(avisos, "info", f"{a['archivo']}: {formato}")
    if info["faltan"]:
        aviso(avisos, "amarillo", f"faltan {len(info['faltan'])} columnas (quedan vacías): {info['faltan'][:10]}")
    if info["sobran"] or info["renombradas"]:
        aviso(avisos, "info", f"sobran {info['sobran'][:10]}; renombradas {dict(list(info['renombradas'].items())[:10])}")
    if info["ids_prefijo"]:
        aviso(avisos, "amarillo", f"{info['ids_prefijo']:,} ids con prefijo de texto: se sacó el prefijo")
    if info["filas_basura"] or info["lineas_descartadas"]:
        aviso(avisos, "amarillo", f"filas basura descartadas: {info['filas_basura']} sin id numérico, ~{info['lineas_descartadas']} con otra cantidad de campos")
    if info["no_parseable"]:
        peor, pct = next(iter(info["no_parseable"].items()))
        aviso(avisos, "rojo" if pct > 1 else "amarillo",
              f"{len(info['no_parseable'])} columnas con celdas que no se entienden como número (pasan a vacío); la peor: {peor} {pct} %")
    info["avisos"] = avisos
    return d, archivos, info


def asignar_mes(est, d, forzado, info):
    """A qué mes pertenece cada fila. Sin --mes, el esperado es el siguiente al último del estado: lo que traiga un
    foto_mes raro (vacío, 202107, 20200731, 2020-07) se fuerza al esperado y se avisa; los meses que el estado ya tiene
    se separan para compararlos con lo guardado, y los dos siguientes al esperado pasan tal cual. Devuelve los meses
    nuevos y los ya procesados, cada uno como DataFrame con foto_mes entero y sin duplicados."""
    avisos = info["avisos"]
    previos = est.meses()
    esperado = forzado or (C.sumar_meses(previos[-1], 1) if previos else None)
    leido = C.parsear_mes(d[C.MES])
    if esperado is None:
        if leido.isna().all():
            raise SystemExit("el estado está vacío y el archivo no trae un foto_mes legible: pasá --mes")
        esperado = int(leido.mode()[0])
    if forzado:
        mes = pd.Series(forzado, index=d.index)
    else:
        ya_esta = leido.isin(previos)
        siguiente = leido.between(esperado, C.sumar_meses(esperado, 2))
        mes = leido.where(ya_esta | siguiente, esperado)
    cambiadas = d[C.MES].astype(str).fillna("(vacío)")[mes != leido.fillna(-1)]
    if len(cambiadas):
        vistos = cambiadas.str.strip().value_counts().head(3).to_dict()
        aviso(avisos, "amarillo", f"foto_mes raro en {len(cambiadas):,} filas {vistos}: se fuerzan a {esperado}")
    formato = d[C.MES].astype(str).str.strip()[(mes == leido) & (mes == esperado)]
    if (formato != str(esperado)).any():
        aviso(avisos, "amarillo", f"foto_mes de {esperado} no venía como {esperado} sino como {formato[formato != str(esperado)].iloc[0]!r}: se lo interpretó")
    d = d.assign(**{C.MES: mes.astype(np.int64)})
    dup = int(d.duplicated([C.ID, C.MES]).sum())
    if dup:
        aviso(avisos, "amarillo", f"{dup:,} filas duplicadas (cliente, mes): queda la última")
        d = d.drop_duplicates([C.ID, C.MES], keep="last")
    info["duplicados"] = dup
    info["foto_mes"] = dict(esperado=esperado, forzado_a_mano=bool(forzado), filas_forzadas=int(len(cambiadas)),
                            vistos=cambiadas.str.strip().value_counts().head(5).to_dict())
    partes = {int(m): g.reset_index(drop=True) for m, g in d.groupby(C.MES)}
    return ({m: g for m, g in partes.items() if m not in previos}, {m: g for m, g in partes.items() if m in previos})


def comparar_reenviado(est, d, mes, fuente=""):
    """Un mes ya procesado que llega de nuevo (corregido, reenviado): no se reprocesa. Se compara celda a celda con lo
    guardado y el informe va a decisiones[mes]['reenvios']; el humano decide si hay que rehacer desde ese mes."""
    guardado = est.crudo(mes).set_index(C.ID)
    anuladas = est.decisiones.get(str(mes), {}).get("anuladas", [])
    cols = [c for c in guardado.columns if c not in (C.MES, *anuladas)]
    nuevo = d.set_index(C.ID)
    comunes = guardado.index.intersection(nuevo.index)
    a = guardado.loc[comunes, cols].to_numpy(dtype=np.float32)
    b = nuevo.loc[comunes, cols].to_numpy(dtype=np.float32)
    distinto = ~((a == b) | (np.isnan(a) & np.isnan(b)))
    por_col = distinto.sum(axis=0)
    columnas = [dict(variable=cols[j], distintas=int(por_col[j]), pct=round(100 * float(por_col[j]) / max(len(comunes), 1), 2),
                     ceros_antes=round(100 * float(np.mean(a[:, j] == 0)), 1), ceros_ahora=round(100 * float(np.mean(b[:, j] == 0)), 1),
                     vacios_antes=round(100 * float(np.mean(np.isnan(a[:, j]))), 1), vacios_ahora=round(100 * float(np.mean(np.isnan(b[:, j]))), 1))
                for j in np.argsort(-por_col)[:30] if por_col[j]]
    informe = dict(mes=mes, fuente=fuente, filas_archivo=len(nuevo), filas_guardadas=len(guardado), solo_en_archivo=len(nuevo.index.difference(guardado.index)),
                   solo_en_estado=len(guardado.index.difference(nuevo.index)), celdas_distintas=int(distinto.sum()),
                   columnas_distintas=int((por_col > 0).sum()), peores=columnas)
    if str(mes) in est.decisiones:
        est.decisiones[str(mes)].setdefault("reenvios", []).append(informe)
        est.guardar()
    paso(f"{mes} ya estaba procesado y llegó de nuevo ({len(nuevo):,} filas contra {len(guardado):,} guardadas): "
         + (f"{informe['columnas_distintas']} columnas distintas, {informe['celdas_distintas']:,} celdas; la peor: "
            f"{columnas[0]['variable']} ({columnas[0]['pct']} % de los clientes, ceros {columnas[0]['ceros_antes']} -> {columnas[0]['ceros_ahora']} %)"
            if columnas else "igual a lo guardado"))
    return informe


EDAD, ANTIGUEDAD = "cliente_edad", "cliente_antiguedad"
# (hasta dónde es verde, hasta dónde es amarillo). Lo medido en 201902-202006: nuevos 0,5-2,9 % de las filas (de ellos,
# 74-89 % con antigüedad > 2: no son clientes recién nacidos, aparecen en el dataset por primera vez), edad igual o +1 en 99,99 % y antigüedad +1 en 100 % de los que siguen.
MAXIMOS = dict(filas_pct=(5, 10), bajas_aparentes_pct=(1, 2), nuevos_pct=(4, 8), nuevos_antig_pct=(3, 6))
MINIMOS = dict(edad_ok_pct=(99, 90), antig_mas1_pct=(99, 90))
PEOR = {"verde": 0, "amarillo": 1, "rojo": 2}


def color(valor, verde, amarillo, minimo=False):
    if valor is None:
        return "verde"
    v = -valor if minimo else abs(valor)
    lim = (-verde, -amarillo) if minimo else (verde, amarillo)
    return "verde" if v <= lim[0] else "amarillo" if v <= lim[1] else "rojo"


def estructura(est, d, mes):
    """Guardas de estructura contra el mes anterior. Si faltan filas o cambian los ids, la clase que sale de la presencia
    (BAJA+1 de m-1, BAJA+2 de m-2) es falsa. Se guardan los valores, un semáforo por guarda y una recomendación con su
    motivo; no cambian la entrega solos (eso lo evalúa aula/reglas.py)."""
    previo = C.sumar_meses(mes, -1)
    if previo not in est.meses():
        return None
    p = est.crudo(previo, [C.ID, EDAD, ANTIGUEDAD]).set_index(C.ID)
    x = d.set_index(C.ID)[[EDAD, ANTIGUEDAD]]
    siguen, nuevos = x.index.intersection(p.index), x.index.difference(p.index)
    dif = x.loc[siguen] - p.loc[siguen]
    # Los "nuevos" contra m - 1 que estaban en m - 2 faltaron un mes (filas de menos en m - 1) y vuelven: no son ids
    # reasignados. Sin esto, el mes que sigue a uno cortado parece de ids nuevos y B2 entrega el titular con la clase
    # falsa. Con ids reasignados de verdad, los nuevos tampoco están en m - 2.
    antes = [m for m in (C.sumar_meses(mes, -k) for k in (2, 3, 4)) if m in est.meses()]   # tolera dos cortes seguidos
    vuelven = nuevos.intersection(pd.Index(np.unique(np.concatenate([est.crudo(m, [C.ID])[C.ID].to_numpy() for m in antes])))) if antes else nuevos[:0]

    def pct_de(serie, valores):
        """% de los que siguen con ese salto; 0 si no sigue nadie; None si la columna no trae datos (no se puede juzgar)."""
        ok = serie.notna()
        if not len(serie):
            return 0.0
        return round(100 * float(serie[ok].isin(valores).mean()), 3) if ok.any() else None

    v = dict(filas=len(d), filas_previo=len(p), filas_pct=round(100 * (len(d) / len(p) - 1), 2), bajas_aparentes=len(p) - len(siguen),
             siguen_pct=round(100 * len(siguen) / len(p), 3), bajas_aparentes_pct=round(100 * (1 - len(siguen) / len(p)), 3),
             nuevos=len(nuevos), nuevos_pct=round(100 * len(nuevos) / len(d), 3),
             vuelven=len(vuelven), nuevos_antig_mayor_2=int((x.loc[nuevos.difference(vuelven), ANTIGUEDAD] > 2).sum()),
             edad_ok_pct=pct_de(dif[EDAD], (0, 1)), antig_mas1_pct=pct_de(dif[ANTIGUEDAD], (1,)))
    v["nuevos_antig_pct"] = round(100 * v["nuevos_antig_mayor_2"] / len(d), 3)
    sem = {k: color(v[k], *lim) for k, lim in MAXIMOS.items()} | {k: color(v[k], *lim, minimo=True) for k, lim in MINIMOS.items()}
    # filas de más (clientes nuevos o que vuelven) no falsean la clase: sólo las que faltan
    clase_falsa = sem["bajas_aparentes_pct"] == "rojo" or (sem["filas_pct"] == "rojo" and v["filas_pct"] < 0)
    # ids reasignados: la edad Y la antigüedad no siguen a los mismos clientes, o hay muchos nuevos con antigüedad. Una
    # sola de las dos en rojo es una columna rota, no ids
    ids = (sem["edad_ok_pct"] == "rojo" and sem["antig_mas1_pct"] == "rojo") or sem["nuevos_antig_pct"] == "rojo"
    motivos = []
    if clase_falsa:
        motivos.append(f"filas {v['filas_pct']:+.1f} % y bajas aparentes {v['bajas_aparentes_pct']} % contra {previo}: la clase de {previo} y de {C.sumar_meses(mes, -2)} sale falsa")
    if ids:
        motivos.append(f"los ids no coinciden con {previo} (edad igual o +1 en {v['edad_ok_pct']} % de los que siguen, nuevos con antigüedad > 2: {v['nuevos_antig_pct']} % de las filas): "
                       "probables ids reasignados, en parte o todos; el enlace de ids no está en el aula y el respaldo sólo puntúa a los que conservan su id")
    elif sem["antig_mas1_pct"] == "rojo":
        motivos.append(f"la antigüedad sube de a 1 mes en sólo {v['antig_mas1_pct']} % de los que siguen: ¿otra unidad (años)?")
    elif sem["edad_ok_pct"] == "rojo":
        motivos.append(f"la edad sigue igual o +1 en sólo {v['edad_ok_pct']} % de los que siguen: cliente_edad rota (los ids sí coinciden)")
    # si no sigue ni la mitad con su id, el respaldo no puntúa a casi nadie: no hay mejor lista que la del modelo
    usar = "respaldo" if clase_falsa and v["siguen_pct"] >= 50 else "modelo"
    if usar == "respaldo":
        motivos.append(f"recomendado: el respaldo (puntaje de {previo})")
    reco = dict(usar=usar, clase_falsa=clase_falsa, ids_reasignados=ids,
                motivo="; ".join(motivos) or "estructura normal contra el mes anterior")
    v.update(semaforos=sem, color=max(sem.values(), key=PEOR.get), recomendacion=reco)
    paso(f"estructura contra {previo}: {v['color']} (filas {v['filas_pct']:+.2f} %, bajas aparentes {v['bajas_aparentes_pct']} %, nuevos {v['nuevos_pct']} %, "
         f"edad ok {v['edad_ok_pct']} %, antigüedad +1 {v['antig_mas1_pct']} %)" + (f"; recomendación: {reco['usar']}: {reco['motivo']}" if motivos else ""))
    return v


def respaldo(est, d, mes, k):
    """La lista de emergencia, en el primer minuto: el puntaje que dio el mes anterior, aplicado a los clientes que
    siguen, con los mismos `k` envíos que el corte del mes. Los clientes nuevos no tienen puntaje y quedan al final.
    Devuelve (resumen, puntaje de cada cliente del mes con -1 para los nuevos) o (None, None) si no hay mes anterior."""
    previo = C.sumar_meses(mes, -1)
    ruta = est.predicciones / f"{previo}.parquet"
    if str(previo) not in est.decisiones or not ruta.exists():
        return None, None
    dec, tabla = est.decisiones[str(previo)], pd.read_parquet(ruta)
    # el puntaje del titular del mes anterior si está (después de un mes roto, el titular ya entrena limpio y puntúa a
    # todos; el respaldo de entonces deja sin puntaje a los que volvieron); si no, el entregado
    col = "modelo" if "modelo" in tabla else dec["estrategia"] if dec["estrategia"] in tabla else tabla.columns[0]
    puntaje = tabla[col].reindex(d[C.ID].to_numpy())
    lista = puntaje.dropna().sort_values(ascending=False, kind="mergesort").index[:k]
    pd.Series(lista).to_csv(est.lista / f"lista_{mes}_respaldo.csv", index=False, header=False)
    pd.DataFrame({C.ID: d[C.ID].to_numpy(), "Predicted": d[C.ID].isin(lista).astype(int).to_numpy()}).to_csv(
        est.lista / f"prediccion_{mes}_respaldo.csv", index=False)
    paso(f"respaldo: {len(lista):,} clientes con el puntaje de {previo} ({col}) -> lista/lista_{mes}_respaldo.csv")
    info = dict(envios=len(lista), mes_puntaje=previo, estrategia=col, clientes_sin_puntaje=int(puntaje.isna().sum()))
    return info, puntaje.fillna(-1.0)

