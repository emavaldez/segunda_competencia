"""El controlador del pipeline: el archivo que llegó contra la historia, antes de las variables.

Cinco chequeos, cada uno con su semáforo (verde / amarillo / rojo) y el detalle:
- tipos de datos: celdas que no se entienden como número (la lectura las pasa a vacío) y columnas que cambiaron de tipo
  contra el mes anterior (un conteo entero que llega con decimales o vacíos, por ejemplo);
- columnas: cuántas llegaron, cuáles faltan, sobran o vinieron con otro nombre;
- filas: cuántas contra el mes anterior, bajas aparentes y clientes nuevos (las guardas de estructura, mes.estructura);
- vacíos y ceros: variables que saltaron de vacíos o de ceros contra los 6 meses anteriores, y las rotas (casi todo
  vacío o en cero), con lo que dice la calidad (mes.calidad);
- drift: PSI de cada variable contra los 6 meses anteriores, mirando primero las importantes: las que más ganancia le
  dieron al chico del mes anterior (predicciones/importancia_<mes>_modelo.csv), sumadas por variable cruda.

Sólo avisa: no cambia la entrega (eso lo deciden las reglas, aula/reglas.py). Queda en alertas/alertas_<mes>.json y en
decisiones[mes]["alertas"], que dibuja el tablero.
"""
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import util as C

PEOR = {"verde": 0, "amarillo": 1, "rojo": 2}
IMPORTANTES = 20          # cuántas variables crudas cuentan como importantes
PSI_AMARILLO, PSI_ROJO = 0.10, 0.25   # los de la calidad (mes.calidad: psi_alto desde 0,25)
NO_PARSEABLE_ROJO = 1.0   # % de celdas que no se entienden como número: más que esto en una columna es rojo


def peor(*colores):
    return max(colores, key=PEOR.get)


def importancia_por_variable(est, mes, nombre="modelo"):
    """Ganancia del modelo de `mes` sumada por variable cruda (las derivadas van a su variable: mcaja_ahorro_lag1 ->
    mcaja_ahorro; las combinadas quedan con su nombre), en % del total; None si no se guardó."""
    ruta = est.predicciones / f"importancia_{mes}_{nombre}.csv"
    if not ruta.exists():
        return None
    g = pd.read_csv(ruta, index_col=0).iloc[:, 0]
    crudas = sorted(pq.read_schema(est.r / "crudo" / f"{mes}.parquet").names, key=len, reverse=True)
    raiz = {f: next((c for c in crudas if f == c or f.startswith(c + "_")), f) for f in g.index}
    por_variable = g.groupby(pd.Series(raiz)).sum()
    return (100 * por_variable / g.sum()).sort_values(ascending=False)


def importancia_previa(est, mes, nombre="modelo"):
    """(mes del modelo, % de la ganancia por variable cruda) del último modelo entrenado antes de `mes`, o (None, None)."""
    previos = sorted(int(p.stem.split("_")[1]) for p in est.predicciones.glob(f"importancia_*_{nombre}.csv")
                     if int(p.stem.split("_")[1]) < mes)
    if not previos:
        return None, None
    return previos[-1], importancia_por_variable(est, previos[-1], nombre)


def tipos(est, d, mes, entrada):
    no_parseable = entrada.get("no_parseable") or {}
    previo = C.sumar_meses(mes, -1)
    cambian = []
    if previo in est.meses():
        antes = pq.read_schema(est.r / "crudo" / f"{previo}.parquet")
        for campo in antes:
            if campo.name in d.columns:
                a, h = str(campo.type), str(d[campo.name].dtype)
                tipo_a = "entero" if a.startswith("int") else "decimal" if a in ("float", "double") else a
                tipo_h = "entero" if h.startswith("int") else "decimal" if h.startswith("float") else h
                if tipo_a != tipo_h:
                    cambian.append(dict(columna=campo.name, antes=tipo_a, ahora=tipo_h))
    estado = ("rojo" if any(v > NO_PARSEABLE_ROJO for v in no_parseable.values()) else
              "amarillo" if no_parseable or cambian else "verde")
    return dict(estado=estado, no_parseable=no_parseable, cambian=cambian,
                texto=(f"{len(no_parseable)} columnas con celdas que no son número; " if no_parseable else "")
                + (f"{len(cambian)} cambiaron de tipo contra {previo}" if cambian else "tipos como el mes anterior"))


def columnas(d, entrada, cols):
    faltan, sobran, ren = entrada.get("faltan") or [], entrada.get("sobran") or [], entrada.get("renombradas") or {}
    estado = "rojo" if len(faltan) > 10 else "amarillo" if faltan or sobran or ren else "verde"
    return dict(estado=estado, llegaron=int(len(d.columns)), esperadas=len(cols) + 2, faltan=faltan, sobran=sobran,
                renombradas=ren, texto=f"{len(d.columns)} columnas; faltan {len(faltan)}, sobran {len(sobran)}, renombradas {len(ren)}")


def filas(d, entrada, estructura):
    if not estructura:
        return dict(estado="verde", filas=len(d), texto=f"{len(d):,} filas (sin mes anterior para comparar)")
    sem = estructura["semaforos"]
    estado = peor(sem["filas_pct"], sem["bajas_aparentes_pct"], sem["nuevos_pct"])
    if entrada.get("duplicados"):
        estado = peor(estado, "amarillo")
    return dict(estado=estado, filas=estructura["filas"], filas_previo=estructura["filas_previo"],
                filas_pct=estructura["filas_pct"], bajas_aparentes_pct=estructura["bajas_aparentes_pct"],
                nuevos_pct=estructura["nuevos_pct"], duplicados=int(entrada.get("duplicados") or 0),
                texto=f"{estructura['filas']:,} filas ({estructura['filas_pct']:+.2f} % contra el mes anterior), "
                      f"bajas aparentes {estructura['bajas_aparentes_pct']} %, nuevos {estructura['nuevos_pct']} %")


def vacios_ceros(q):
    if q is None:
        return dict(estado="verde", texto="sin referencia todavía")
    def lista(m, col, ref):
        return [dict(variable=r.variable, hoy=round(float(getattr(r, col)), 4), referencia=round(float(getattr(r, ref)), 4))
                for r in q[m].itertuples()]
    rotas, sn, sc = q.loc[q.rota, "variable"].tolist(), lista(q.salto_nulos, "nulos", "nulos_ref"), lista(q.salto_ceros, "ceros", "ceros_ref")
    estado = "rojo" if rotas else "amarillo" if sn or sc else "verde"
    return dict(estado=estado, rotas=rotas, salto_vacios=sn, salto_ceros=sc,
                texto=f"{len(rotas)} rotas, {len(sn)} con salto de vacíos y {len(sc)} de ceros (20 puntos o más contra los 6 meses anteriores)")


def drift(est, mes, q):
    if q is None:
        return dict(estado="verde", texto="sin referencia todavía")
    psi = q.set_index("variable").psi
    m, imp = importancia_previa(est, mes)
    if imp is not None:
        top = [v for v in imp.index if v in psi.index][:IMPORTANTES]
        importantes = [dict(variable=v, psi=round(float(psi[v]), 4), ganancia_pct=round(float(imp[v]), 2)) for v in top]
        alto = [x for x in importantes if x["psi"] >= PSI_ROJO]
        medio = [x for x in importantes if PSI_AMARILLO <= x["psi"] < PSI_ROJO]
        de = f"las {len(top)} con más ganancia en el chico de {m}"
    else:
        importantes, alto, medio, de = [], [], [], "sin importancia guardada todavía: todas las variables"
    psi_alto = psi[psi >= PSI_ROJO].sort_values(ascending=False)
    estado = ("rojo" if alto else "amarillo" if medio or len(psi_alto) >= 3 else "verde")
    return dict(estado=estado, importantes_de=de, importantes=importantes,
                psi_alto=[dict(variable=v, psi=round(float(x), 4)) for v, x in psi_alto.items()],
                texto=f"importantes ({de}): {len(alto)} con PSI ≥ {PSI_ROJO}, {len(medio)} entre {PSI_AMARILLO} y {PSI_ROJO}; "
                      f"en total {len(psi_alto)} variables con PSI ≥ {PSI_ROJO}")


def controlar(est, d, mes, entrada, estructura, q, cols):
    """Los cinco chequeos del mes que llegó. Escribe alertas/alertas_<mes>.json y devuelve el dict."""
    chequeos = dict(tipos=tipos(est, d, mes, entrada), columnas=columnas(d, entrada, cols),
                    filas=filas(d, entrada, estructura), vacios_ceros=vacios_ceros(q), drift=drift(est, mes, q))
    res = dict(mes=mes, color=peor(*(c["estado"] for c in chequeos.values())), **chequeos)
    (est.alertas / f"alertas_{mes}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=lambda o: o.item()
                                                                if isinstance(o, np.generic) else str(o)), encoding="utf-8")
    return res
