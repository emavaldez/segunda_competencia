"""
modelo_chico · CE143: LightGBM multiclase (5 clases) de 31 hojas y 500 árboles, reentrenado cada mes con la ventana del
escenario (clase completa de m - 5 a m - 2 y las BAJA+1 de m - 1). Ordena por P(BAJA+2) + P(BAJA+1).

Variables:
  - columnas rotas (tabla ROTAS más las que detecta `rotas_detectadas`) rellenas con el mes anterior del mismo cliente;
  - lags y deltas de 1 y 2 meses, razones y ventana de 3 meses, y resúmenes por cliente (combinadas, apagadas y bajas);
  - rango (máximo menos mínimo) de cada magnitud en 3, 6, 9 y 12 meses, y posición del valor de hoy en su rango de 6 y
    12 meses;
  - interanuales contra el mismo mes del año anterior;
  - BAJA+3 y BAJA+4 como clases propias (las CONTINUA que se van tarde);
  - corrección de escala ESCALA (comun/escala.py): corrige saltos de escala de un mes contra el anterior; con la data
    limpia no se dispara y con la modificada recupera más de la mitad de lo que se pierde.
Para armar las variables lee hasta m - 17 (HISTORIA_EXTRA). Las variables se calculan sólo para las filas que se piden
(`make_features(df, salida=meses)`) y LightGBM va por columnas (`force_col_wise`): mismo puntaje, menos tiempo.

Particularidades de estos datos (2019):
  - ROTAS: la tabla de variables rotas por mes es la de 2019; lo que se rompa después lo ve `rotas_detectadas`.
  - internet: en 2019 es binaria y 1 = usa homebanking (92 %). Su efecto se aprende sólo del último mes con clase (ver
    `preparar`).
  - CORTE: 3,3 % de los clientes del mes (el aula usa el suyo, 2,8 %).
"""
from concurrent.futures import ThreadPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- variables

# Empiezan con c pero no son conteos: edades (crecen solas: no llevan razones ni ventana; sí lags y deltas) y banderas 0/1.
NO_MAGNITUD = {
    "cliente_edad", "cliente_antiguedad",
    "cliente_vip", "cdescubierto_preacordado", "ccajas_transacciones", "cmobile_app_trx",
}


def es_magnitud(c: str) -> bool:
    """Montos (m*) y conteos (c*), del cliente o de sus tarjetas (Visa_m*, Master_c*): 128 de las 152 variables.

    Quedan afuera las fechas (F*, f*), las banderas y los códigos (t*, status, delinquency, internet, active_quarter):
    ahí una razón o un promedio no significan nada.
    """
    nombre = c.split("_", 1)[1] if c.startswith(("Visa_", "Master_")) else c
    return nombre[0] in "mc" and c not in NO_MAGNITUD


def razon(num, den):
    """num / den; con denominador 0 da NaN (nunca infinito)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den == 0, np.nan, num / den)


# Data Quality (tips de la cátedra): una variable rota en un mes se pasa a NA sólo en ese mes, antes de lags y deltas.
# Tabla fija, medida con los datos de 2019: la variable está casi toda en cero o vacía ese mes y en los demás no.
ROTAS = {
    "ccomisiones_otras": (201905, 201910,),
    "chomebanking_transacciones": (201910,),
    "cmobile_app_trx": (201901, 201902, 201903, 201904, 201905, 201906,),
    "ctarjeta_visa_debitos_automaticos": (201904,),
    "ctransferencias_recibidas": (201901, 201902, 201903, 201904, 201905,),
    "mactivos_margen": (201905, 201910,),
    "mcomisiones": (201905, 201910,),
    "mcomisiones_otras": (201905, 201910,),
    "mpasivos_margen": (201905, 201910,),
    "mrentabilidad": (201905, 201910,),
    "mrentabilidad_annual": (201905, 201910,),
    "mtransferencias_recibidas": (201901, 201902, 201903, 201904, 201905,),
    "mttarjeta_visa_debitos_automaticos": (201904,),
    "tmobile_app": (201901, 201902, 201903, 201904, 201905, 201906,),
}

# Data Drifting: montos cuya escala se corre de un mes a otro (aguinaldo, inflación) y que con el percentil dentro
# del mes quedan más parecidos entre el entrenamiento y el mes que se puntúa. Quedaron afuera los de pocos valores
# distintos o muchos empates, que el percentil empeora.
PERCENTIL_CERO_FIJO = [
    "mcuentas_saldo", "mpayroll", "mcaja_ahorro", "mpasivos_margen", "mtarjeta_visa_consumo", "mcuenta_corriente",
    "mtransferencias_recibidas", "mrentabilidad", "mcomisiones_otras", "mcomisiones", "Visa_msaldototal",
    "Visa_msaldopesos", "mautoservicio", "mtransferencias_emitidas",
]
# Corrimiento de calendario: son "días desde el último cierre" y el grupo mayoritario cambia de valor mes a mes. Se le
# resta la moda del mes: queda el grupo de cierre del cliente (0, 7, ...), igual todos los meses.
RESTAR_MODA = ["Visa_fultimo_cierre", "Master_fultimo_cierre"]
AGENTE = "abcdef"  # letras de las variables combinadas y los resúmenes por cliente (ver agregar_combinadas y apagadas_y_bajas)
RANGO = (3, 6, 9, 12)  # largos k del rango de cada magnitud (máximo menos mínimo de los últimos k meses)
POSICION = (6, 12)     # (x - mínimo) / (máximo - mínimo) de los últimos k meses (vacío si máximo = mínimo)
HILOS_FE = 14  # los percentiles por mes van columna por columna en hilos (pandas suelta el GIL al ordenar)


def percentil_cero_fijo(x: pd.Series, mes: pd.Series) -> pd.Series:
    """Percentil (0 a 100) dentro del mes: usa sólo las filas de ese mes, así que no mira ni adelante ni atrás.

    Los positivos se ordenan entre sí (0, 100], los negativos entre sí [-100, 0) y el cero queda en 0: se conservan el signo
    y el "no tiene", que es lo que el ranking simple borra.
    La escala 0-100 es para que el redondeo a centavos de la ventana no le coma resolución.
    """
    pos = x.where(x > 0).groupby(mes).rank(pct=True)
    neg = (-x).where(x < 0).groupby(mes).rank(pct=True)
    return (100 * (pos.fillna(0) - neg.fillna(0))).where(x.notna())


def rotas_detectadas(df: pd.DataFrame) -> list:
    """Variable-mes casi toda en cero o vacía (99% o más) cuando en los meses anteriores no lo estaba
    (mediana menor que 90%). Cada mes se compara sólo con los anteriores, así que no mira el futuro. La tabla ROTAS es de
    2019: lo que se rompa en 2020 sólo lo ve esto."""
    cols = [c for c in df.columns if c not in ("numero_de_cliente", "foto_mes")]
    meses = sorted(df.foto_mes.unique())
    ceros = (df[cols] == 0).groupby(df.foto_mes.to_numpy()).mean()
    nulos = df[cols].isna().groupby(df.foto_mes.to_numpy()).mean()
    rotas = []
    for i, m in enumerate(meses):
        if i < 2:
            continue
        rc, rn = ceros.loc[meses[:i]].median(), nulos.loc[meses[:i]].median()
        rota = ((ceros.loc[m] >= 0.99) & (rc < 0.9)) | ((nulos.loc[m] >= 0.99) & (rn < 0.9))
        rotas += [(m, c) for c in cols if rota[c]]
    return rotas


def _previa(ids: np.ndarray, filas: np.ndarray, k: int) -> np.ndarray:
    """Para las filas pedidas (posiciones en el cuadro ordenado por cliente y mes), la posición de la fila que está k
    lugares antes y es del mismo cliente, o -1: lo mismo que groupby(cliente).shift(k), sin calcularlo para todas."""
    p = filas - k
    ok = p >= 0
    ok[ok] = ids[p[ok]] == ids[filas[ok]]
    return np.where(ok, p, -1)


def _correr(x: np.ndarray, previa: np.ndarray) -> np.ndarray:
    """x en las posiciones previas, con NaN donde no hay fila y el dtype de groupby().shift() (los enteros pasan a float64)."""
    x = x if x.dtype.kind == "f" else x.astype(np.float64)
    out = x[np.maximum(previa, 0)]
    out[previa < 0] = np.nan
    return out


def base_preparada(df: pd.DataFrame) -> pd.DataFrame:
    """Lo que lags y deltas leen, para todas las filas, ordenado por cliente y mes: rotas (tabla y detectadas) rellenadas
    con el mes anterior del cliente, el percentil con cero fijo de los 14 montos y fultimo_cierre menos la moda del mes.
    Cada mes sólo usa ese mes y los anteriores."""
    df = df.loc[df.sort_values(["numero_de_cliente", "foto_mes"]).index]
    rotas_mes = [(m, c) for c, meses in ROTAS.items() for m in meses]
    for c, meses in ROTAS.items():
        df[c] = df[c].where(~df.foto_mes.isin(meses))
    for m, c in rotas_detectadas(df):
        df.loc[df.foto_mes == m, c] = np.nan
        rotas_mes.append((m, c))
    # Una variable rota en un mes toma el valor del mes anterior del mismo cliente (si también estaba rota o el
    # cliente no estaba, queda vacía). Así un mes roto no rompe los lags y deltas de los meses siguientes: en 202007, el
    # primero del aula, 202006 trae 32 variables en cero para todos.
    por_mes = {}
    for m, c in rotas_mes:
        por_mes.setdefault(m, set()).add(c)
    ids = df.numero_de_cliente.to_numpy()
    for m in sorted(por_mes):  # en orden: un mes roto detrás de otro arrastra el valor ya rellenado
        sel = (df.foto_mes == m).to_numpy()
        if not sel.any():
            continue
        previa = _previa(ids, np.flatnonzero(sel), 1)
        for c in sorted(por_mes[m]):
            df.loc[sel, c] = _correr(df[c].to_numpy(), previa)
    with ThreadPoolExecutor(HILOS_FE) as hilos:  # cada columna por su lado: el mismo cálculo, en paralelo
        pct = list(hilos.map(lambda c: percentil_cero_fijo(df[c], df.foto_mes), PERCENTIL_CERO_FIJO))
    for c, v in zip(PERCENTIL_CERO_FIJO, pct):
        df[c] = v
    for c in RESTAR_MODA:
        df[c] = df[c] - df.groupby("foto_mes")[c].transform(lambda v: v.mode().iloc[0])
    return df


def historia(x, l1, l2):
    """FE histórico de la cátedra para una variable, sobre la ventana que dejan 6 meses de datos: el mes actual (x),
    lag1 y lag2, con los que haya."""
    v = np.stack([x, l1, l2])
    # los montos traen centavos: se redondea para que lo que da 0 sea 0 exacto y no un resto de punto flotante
    prom = razon(np.nansum(v, axis=0).round(2), (~np.isnan(v)).sum(axis=0))
    maxi = np.fmax.reduce(v)  # fmax y fmin saltean los NaN
    return {
        # razones sin escala: un árbol no las arma solo y no se corren con la inflación
        "ratiolag1": razon(x, l1),
        "ratioavg3": razon(x, prom),
        "avg3": prom,
        "min3": np.fmin.reduce(v),
        "max3": maxi,
        "ratiomax3": razon(x, maxi),
    }


def variables(pre: pd.DataFrame, filas: np.ndarray, magnitudes: list) -> pd.DataFrame:
    """Las filas `filas` de `pre` (base_preparada) con todas las variables, en el orden de siempre: las crudas, lags y
    deltas de 1 y 2 meses, los resúmenes por cliente, la historia de 3 meses, rangos y posiciones, e interanuales. Todo
    mira sólo filas anteriores del mismo cliente."""
    ids = pre.numero_de_cliente.to_numpy()
    base = [c for c in pre.columns if c not in ("numero_de_cliente", "foto_mes")]
    hoy = pre.iloc[filas]
    lag = {k: {c: _correr(pre[c].to_numpy(), previa) for c in base}
           for k, previa in ((k, _previa(ids, filas, k)) for k in (1, 2))}
    nuevas = {}
    for k in (1, 2):
        nuevas.update({f"{c}_lag{k}": v for c, v in lag[k].items()})
        nuevas.update({f"{c}_delta{k}": hoy[c].to_numpy() - v for c, v in lag[k].items()})
    X = pd.concat([hoy[magnitudes]] + [pd.DataFrame({f"{c}_lag{k}": lag[k][c] for c in magnitudes}, index=hoy.index)
                                      for k in (1, 2)], axis=1)
    resumenes = apagadas_y_bajas(X, magnitudes)
    # La historia de 3 meses, fila a fila desde los lags. float32: al árbol le sobran 7 dígitos.
    hist = {f"{c}_{k}": a for c in magnitudes
            for k, a in historia(hoy[c].to_numpy(float), lag[1][c].astype(float), lag[2][c].astype(float)).items()}
    bloque = np.empty((len(hist), len(filas)), np.float32)  # una fila por columna: cada una se escribe seguida
    for i, a in enumerate(hist.values()):
        bloque[i] = a
    return pd.concat([hoy, pd.DataFrame(nuevas, index=hoy.index), pd.DataFrame(resumenes, index=hoy.index),
                      pd.DataFrame(bloque.T, index=hoy.index, columns=list(hist)),
                      rangos(pre, filas, magnitudes), interanuales(pre, filas, magnitudes)], axis=1)


def rangos(pre: pd.DataFrame, filas: np.ndarray, magnitudes: list) -> pd.DataFrame:
    """Rango de cada magnitud en los últimos k meses del cliente, con el actual (máximo menos mínimo; los
    meses que faltan se saltean, como en min3 y max3), y la posición del valor de hoy en ese rango. Por filas del
    cliente, como los lags. Sale en un solo bloque float32 (rango_k o pos_k de todas las magnitudes, en orden de k)."""
    ids = pre.numero_de_cliente.to_numpy()
    M = pre[magnitudes].to_numpy(np.float32)
    maxi = M[filas]
    mini, x0 = maxi.copy(), maxi.copy()
    bloques, nombres = [], []
    for k in range(2, max(RANGO + POSICION) + 1):
        previo = _correr(M, _previa(ids, filas, k - 1))
        maxi, mini = np.fmax(maxi, previo), np.fmin(mini, previo)
        if k in RANGO:
            bloques.append(maxi - mini)
            nombres += [f"{c}_rango{k}" for c in magnitudes]
        if k in POSICION:
            with np.errstate(divide="ignore", invalid="ignore"):
                bloques.append(np.where(maxi > mini, (x0 - mini) / (maxi - mini), np.nan).astype(np.float32))
            nombres += [f"{c}_pos{k}" for c in magnitudes]
    return pd.DataFrame(np.hstack(bloques), index=pre.index[filas], columns=nombres)


def interanuales(pre: pd.DataFrame, filas: np.ndarray, magnitudes: list) -> pd.DataFrame:
    """Variables interanuales: contra la fila del mismo cliente en el mes calendario t - 12 (por
    cliente y mes, no por filas). Sólo las magnitudes del cliente (sin Visa_ ni Master_), ya transformadas por
    base_preparada (rotas rellenadas, percentil de los 14 montos). Conteos y esos 14: delta y razón; los demás montos (en
    pesos): delta del percentil con cero fijo dentro de su mes, que no sufre la inflación. Sin el año anterior en el
    cuadro (todo 2019) quedan vacías."""
    banco = [c for c in magnitudes if not c.startswith(("Visa_", "Master_"))]
    directas = [c for c in banco if c[0] == "c" or c in PERCENTIL_CERO_FIJO]
    pesos = [c for c in banco if c[0] == "m" and c not in PERCENTIL_CERO_FIJO]
    meses = pre.foto_mes.to_numpy()
    clave = pd.MultiIndex.from_arrays([pre.numero_de_cliente.to_numpy(), meses])
    antes = clave.get_indexer(pd.MultiIndex.from_arrays([pre.numero_de_cliente.to_numpy()[filas], meses[filas] - 100]))
    # el percentil de los montos en pesos es dentro de cada mes: se calcula con todas las filas de los meses que se usan
    usados = np.isin(meses, np.unique(np.r_[meses[filas], meses[filas] - 100]))
    mes_usados = pre.foto_mes[usados]

    def pct_de(c):
        v = np.full(len(pre), np.nan)
        v[usados] = percentil_cero_fijo(pre[c][usados].astype(np.float64), mes_usados).to_numpy()
        return v

    with ThreadPoolExecutor(HILOS_FE) as hilos:
        pct = dict(zip(pesos, hilos.map(pct_de, pesos)))
    out = {}
    for c in directas:
        v = pre[c].to_numpy(np.float64)
        x, a = v[filas], _correr(v, antes)
        out[f"{c}_ia_delta"] = (x - a).astype(np.float32)
        out[f"{c}_ia_ratio"] = razon(x, a).astype(np.float32)
    for c in pesos:
        out[f"{c}_ia_delta"] = (pct[c][filas] - _correr(pct[c], antes)).astype(np.float32)
    return pd.DataFrame(out, index=pre.index[filas])


def make_features(df: pd.DataFrame, salida=None, guardadas=None) -> pd.DataFrame:
    """Recibe todas las filas de meses <= mes a puntuar (sin clase). Devuelve una fila por fila de entrada, con su índice;
    con `salida` (meses), sólo las filas de esos meses, con lo mismo que tendrían en la salida completa (el aula pide los
    meses de entrenamiento y el que puntúa: los demás meses sólo dan historia). `guardadas` (el aula): leer(mes) da las
    variables de un mes ya calculadas con esta misma ventana y estos mismos datos (o None) y guardar(mes, X) las deja."""
    magnitudes = [c for c in df.columns if es_magnitud(c)]
    agregar_combinadas(df)
    meses_df = df.foto_mes.to_numpy()
    pedidos = sorted(set(meses_df.tolist()) if salida is None else set(salida))
    listos = {m: guardadas.leer(m) for m in pedidos} if guardadas else {}
    faltan = [m for m in pedidos if listos.get(m) is None]
    if faltan:
        pre = base_preparada(df)
        filas = np.flatnonzero(np.isin(pre.foto_mes.to_numpy(), faltan))
        filas = filas[np.argsort(pre.index.to_numpy()[filas], kind="stable")]  # en el orden de df: no se reordena
        X = variables(pre, filas, magnitudes)
        if not guardadas:
            return X
        nuevos = {m: X[X.foto_mes.to_numpy() == m] for m in faltan}
        for m, x in nuevos.items():
            guardadas.guardar(m, x)
        if len(faltan) == len(pedidos):
            return X
        listos.update(nuevos)
    X = pd.concat([listos[m] for m in pedidos])
    X.index = df.index[np.isin(meses_df, pedidos)]  # el de df, como si se hubiera calculado acá
    return X


def _suma(df, cols):
    return df[list(cols)].sum(axis=1, min_count=1).to_numpy(np.float32)


def agregar_combinadas(df: pd.DataFrame) -> None:
    """a, b, e, f: columnas nuevas del mes, antes de la historia (así llevan lags y deltas como las crudas). Ninguna
    empieza con m o c, así que no llevan razones ni ventana."""
    nuevas = {"n_faltantes": df[[c for c in df.columns if c not in ("numero_de_cliente", "foto_mes")]].isna().sum(
        axis=1).to_numpy(np.float32)}  # e: antes de sumar columnas, para contar sólo las crudas
    tot = {  # a
        "tc_consumo": _suma(df, ["mtarjeta_visa_consumo", "mtarjeta_master_consumo"]),
        "tc_transacciones": _suma(df, ["ctarjeta_visa_transacciones", "ctarjeta_master_transacciones"]),
        "tc_limite": _suma(df, ["Visa_mlimitecompra", "Master_mlimitecompra"]),
        "tc_saldo": _suma(df, ["Visa_msaldototal", "Master_msaldototal"]),
        "tc_pagado": _suma(df, ["Visa_mpagado", "Master_mpagado"]),
        "tc_minimo": _suma(df, ["Visa_mpagominimo", "Master_mpagominimo"]),
        "prestamos_total": _suma(df, ["mprestamos_personales", "mprestamos_prendarios", "mprestamos_hipotecarios"]),
        "inversiones_total": _suma(df, ["mplazo_fijo_dolares", "mplazo_fijo_pesos", "minversion1_pesos",
                                        "minversion1_dolares", "minversion2"]),
        "transacciones_total": _suma(df, ["ctarjeta_debito_transacciones", "ctarjeta_visa_transacciones",
                                          "ctarjeta_master_transacciones", "chomebanking_transacciones",
                                          "ccajas_transacciones", "catm_trx", "catm_trx_other", "cmobile_app_trx"]),
    }
    nuevas.update(tot)
    prod = df["cproductos"].to_numpy(np.float32)
    edad = df["cliente_edad"].to_numpy(np.float32)
    nuevas.update({  # b
        "tc_uso_limite": razon(tot["tc_saldo"], tot["tc_limite"]),
        "tc_pago_sobre_saldo": razon(tot["tc_pagado"], tot["tc_saldo"]),
        "saldo_por_producto": razon(df["mcuentas_saldo"].to_numpy(np.float32), prod),
        "rentabilidad_por_producto": razon(df["mrentabilidad"].to_numpy(np.float32), prod),
        "antiguedad_sobre_edad": razon(df["cliente_antiguedad"].to_numpy(np.float32), edad * 12),
    })
    digital = _suma(df, ["chomebanking_transacciones", "cmobile_app_trx"])  # f
    nuevas["parte_digital"] = razon(digital, tot["transacciones_total"])
    for c, v in nuevas.items():
        df[c] = v


def apagadas_y_bajas(X: pd.DataFrame, magnitudes: list[str]) -> dict:
    """c y d: resúmenes por cliente sobre todos los montos y conteos (el árbol no puede contar columnas)."""
    M = X[magnitudes].to_numpy(np.float32)
    L1 = X[[f"{c}_lag1" for c in magnitudes]].to_numpy(np.float32)
    L2 = X[[f"{c}_lag2" for c in magnitudes]].to_numpy(np.float32)
    out = {"n_apagadas1": ((L1 > 0) & (M == 0)).sum(axis=1).astype(np.float32),
           "n_apagadas2": ((L2 > 0) & (M == 0)).sum(axis=1).astype(np.float32),
           "n_en_cero": (M == 0).sum(axis=1).astype(np.float32)}
    for k, L in ((1, L1), (2, L2)):
        ok = ~np.isnan(M) & ~np.isnan(L)
        out[f"frac_bajaron{k}"] = razon(((M < L) & ok).sum(axis=1).astype(np.float32), ok.sum(axis=1).astype(np.float32))
    return out


# ---------------------------------------------------------------- modelo

TRAIN_MONTHS_BACK = 4
MESES_ENTRENAMIENTO = 4  # la ventana entera: m - 5 a m - 2
HISTORIA_MESES = 2       # lags de 1 y 2 meses
HISTORIA_EXTRA = 10      # meses de datos de más detrás del primero de entrenamiento, para el rango de 12 meses
                         # y para que la fila de t - 12 (interanuales) esté en el cuadro (no se le piden a los meses de
                         # entrenamiento: prepare.datos_fold)
CORTE = {"tipo": "fraccion", "f": 0.033}

PARAMS = dict(
    objective="binary",  # sin efecto: base() lo pisa con "multiclass" de 5 clases
    learning_rate=0.027,
    num_leaves=31,
    min_data_in_leaf=200,
    feature_fraction=0.35,
    max_bin=255,
    verbosity=-1,
    num_threads=16,
    force_col_wise=True,  # mismo modelo que el modo que LightGBM elige solo (por filas), ~25 % menos por ronda
)
NUM_ROUNDS = 500
UNDERSAMPLING = 0.2  # fracción de CONTINUA que se conserva
PESO_BAJA1 = 0.5  # las BAJA+1 pesan la mitad: se van en un mes y no pagan; BAJA+2 es la clase que paga
PESO_BAJA2 = 1.0
TARDIAS = {3: (3, 1.0), 4: (4, 1.0)}  # {k: (clase, peso)}: las CONTINUA que faltan en t + k entran con
                                      # esa clase propia y ese peso, sólo si t + k se conoce al puntuar
CORREGIR_ESCALA = True  # corrige los saltos de escala de un mes contra el anterior antes de las variables (comun/escala.py)
RESTO_INTERNET = 1  # en 2019 el valor mayoritario de internet es 1 (usa homebanking)

HISTORIA = tuple(f"_{s}" for s in ("lag1", "delta1", "lag2", "delta2", "ratiolag1", "ratioavg3", "avg3", "min3", "max3", "ratiomax3",
                                    "ratiolag2", "ratio12", "lag3", "delta3", "acel", "rango3", "rango6", "rango9", "rango12", "pos3", "pos6", "pos9", "pos12", "rrel6", "rrel12", "dmax12", "dmin12"))


def historia_de_resumen(c: str) -> bool:
    """Historia derivada (lags, deltas, razones, ventana, rangos) del detalle del resumen de tarjeta (Visa_*, Master_*):
    no entra. Esas 44 variables son la foto del último resumen y dependen de en qué día cae el cierre, que se corre con el
    calendario: es el bloque que más cambia de distribución entre los meses de entrenamiento y el mes a puntuar. Entran
    crudas, y la historia del uso de la tarjeta queda en los agregados del cliente (ctarjeta_*_transacciones,
    mtarjeta_*_consumo), que sí conservan sus derivadas."""
    return c.startswith(("Visa_", "Master_")) and c.endswith(HISTORIA)


def _cols(train):
    return [c for c in train.columns if c not in ("clase_ternaria", "numero_de_cliente", "foto_mes") and not historia_de_resumen(c)]


def preparar(train: pd.DataFrame, seed: int, tard: pd.DataFrame):
    """Lo que ve el general: (filas, columnas, clase, pesos). Submuestreo de las CONTINUA (las tardías se quedan todas,
    como las bajas), BAJA+1 a medio peso y las tardías con su clase y su peso."""
    months = sorted(train.foto_mes.unique())[-TRAIN_MONTHS_BACK:]
    if len(months) < train.foto_mes.nunique():
        train = train[train.foto_mes.isin(months)]
    cols = _cols(train)
    sorteo = np.random.default_rng(seed).random(len(train))
    tc = tard.clase.reindex(train.index, fill_value=-1).to_numpy()
    tp = tard.peso.reindex(train.index, fill_value=1.0).to_numpy()
    tk = tc >= 0
    sigue = (sorteo < UNDERSAMPLING) | tk | (train.clase_ternaria != "CONTINUA").to_numpy()
    train, tc, tp, tk = train[sigue], tc[sigue], tp[sigue], tk[sigue]
    y = train.clase_ternaria.map({"CONTINUA": 0, "BAJA+1": 1, "BAJA+2": 2})
    w = np.select([train.clase_ternaria == "BAJA+1", train.clase_ternaria == "BAJA+2"], [PESO_BAJA1, PESO_BAJA2], 1.0)
    y = pd.Series(np.where(tk, tc, y), index=train.index)
    w = np.where(tk, tp, w)
    # internet cambió de régimen de un mes a otro en otro año: su efecto se aprende SÓLO del último mes con clase; en los
    # meses anteriores de entrenamiento va en el valor de la mayoría (no en NaN: "internet falta" marcaría el mes). El
    # assert es para que un cambio de nombres no deje el enmascarado vacío sin avisar.
    internet = [c for c in train.columns if c.startswith("internet")]
    assert len(internet) == 5, f"se esperaban 5 columnas de internet y hay {internet}"
    viejos = (train.foto_mes < months[-1]).to_numpy()
    train.loc[viejos, [c for c in internet if "_delta" not in c]] = RESTO_INTERNET
    train.loc[viejos, [c for c in internet if "_delta" in c]] = 0
    return train, cols, np.asarray(y), w


def base(train: pd.DataFrame, score: pd.DataFrame, seed: int, tard: pd.DataFrame) -> np.ndarray:
    """El general: multiclase de 5 clases. Devuelve P(BAJA+2) + P(BAJA+1) de cada fila de score."""
    train, cols, y, w = preparar(train, seed, tard)
    dtrain = lgb.Dataset(train[cols], label=y, weight=w, free_raw_data=True)
    clases = max(3, int(np.max(y)) + 1)
    model = lgb.train({**PARAMS, "objective": "multiclass", "num_class": clases, "seed": seed}, dtrain,
                      num_boost_round=NUM_ROUNDS)
    P = model.predict(score[cols])
    return P[:, 2] + P[:, 1]


def presentes_por_mes(*partes) -> dict:
    """{mes: clientes presentes} de los DataFrames dados."""
    out = {}
    for x in partes:
        if x is not None and len(x):
            for m, g in x.groupby("foto_mes").numero_de_cliente:
                out[int(m)] = set(g)
    return out


def _mas(mes: int, k: int) -> int:
    a, b = divmod(mes // 100 * 12 + mes % 100 - 1 + k, 12)
    return a * 100 + b + 1


def tardias(train: pd.DataFrame, score: pd.DataFrame, intermedio) -> pd.DataFrame:
    """(clase, peso) de las CONTINUA de entrenamiento que se van en t + k, k = 3, 4 (están de t + 1 a t + k - 1
    y faltan en t + k), según TARDIAS; clase -1 para el resto. Sólo para los t cuyo t + k se conoce al puntuar (está
    entre los meses de entrenamiento, el intermedio y el de score: nada posterior al que se puntúa). En los meses más
    nuevos de la ventana las que se van tarde siguen como CONTINUA: no se sabe todavía."""
    pres = presentes_por_mes(train, intermedio, score)
    meses = train.foto_mes.to_numpy()
    clase, peso = np.full(len(train), -1), np.ones(len(train))
    continua = (train.clase_ternaria == "CONTINUA").to_numpy()
    for m in np.unique(meses):
        f = np.flatnonzero((meses == m) & continua)
        ids = train.numero_de_cliente.to_numpy()[f]
        sigue = np.ones(len(f), bool)  # las CONTINUA están en t + 1 y t + 2
        for k in range(3, max(TARDIAS) + 1):
            tk = _mas(int(m), k)
            if tk not in pres:
                break
            esta = np.isin(ids, list(pres[tk]))
            if k in TARDIAS:
                c, p = TARDIAS[k]
                clase[f[sigue & ~esta]], peso[f[sigue & ~esta]] = c, p
            sigue &= esta
    return pd.DataFrame({"clase": clase, "peso": peso}, index=train.index)


def train_and_predict(train: pd.DataFrame, score: pd.DataFrame, seed: int, intermedio=None) -> np.ndarray:
    """`intermedio` (m - 1) sólo dice quién estaba ese mes, para las tardías."""
    return base(train, score, seed, tardias(train, score, intermedio))
