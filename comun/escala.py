"""Regla ESCALA: corrige saltos de escala que en datos normales no pasan, como los que puede traer la data modificada
del aula. Los umbrales salen de 2019, donde la regla no se dispara.

Mes por mes, en orden, contra el mes anterior ya corregido (sólo usa datos hasta m):
1. Por columna: r = mediana de los positivos del mes / la del anterior (con al menos MIN_POS positivos en cada uno).
   Si r > T_COL o r < 1/T_COL, la columna del mes se multiplica por 1/r (en 2019 la razón natural más extrema es 5).
2. Montos juntos: R = mediana de las r de los montos, después del paso 1. Si R > T_MONTOS o R < 1/T_MONTOS, todos los
   montos del mes se multiplican por 1/R (en 2019, R va de 0,965 a 1,075).

Multiplicar una columna-mes por un factor positivo escala su mediana de positivos por lo mismo, así que la regla corre
sobre la tabla de medianas y los factores se aplican al final.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

T_COL, T_MONTOS, MIN_POS = 8.0, 1.15, 100
EXCLUIR = ("numero_de_cliente", "foto_mes", "clase_ternaria")
HILOS = 12   # las medianas van de a grupos de columnas en hilos: cada columna es independiente (pandas suelta el GIL)


def es_monto(c: str) -> bool:
    return c.startswith(("m", "Visa_m", "Master_m"))


def _medianas(df: pd.DataFrame, cols: list, mes: str) -> tuple:
    pos = df[cols].where(df[cols] > 0)
    return pos.groupby(df[mes]).median(), pos.notna().groupby(df[mes]).sum()


def factores(df: pd.DataFrame, mes: str = "foto_mes") -> tuple[dict, list]:
    """{(mes, columna): factor} y la lista de disparos [(mes, columna o "montos", razón)]."""
    cols = [c for c in df.columns if c not in EXCLUIR and pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])]
    k = -(-len(cols) // HILOS)
    with ThreadPoolExecutor(HILOS) as hilos:
        partes = list(hilos.map(lambda cs: _medianas(df, cs, mes), [cols[i:i + k] for i in range(0, len(cols), k)]))
    med = pd.concat([p[0] for p in partes], axis=1)
    n = pd.concat([p[1] for p in partes], axis=1)
    med = med.where(n >= MIN_POS)
    montos = [c for c in cols if es_monto(c)]
    f = pd.DataFrame(1.0, index=med.index, columns=cols)
    disparos = []
    meses = list(med.index)
    for a, m in zip(meses, meses[1:]):
        previo = med.loc[a] * f.loc[a]
        r = med.loc[m] / previo
        solas = list(r.index[(r > T_COL) | (r < 1 / T_COL)])
        for c in solas:
            f.loc[m, c] = 1 / r[c]
            disparos.append((int(m), c, float(r[c])))
        rm = (med.loc[m, montos] * f.loc[m, montos] / previo[montos]).dropna()
        if len(rm):
            R = float(rm.median())
            if R > T_MONTOS or R < 1 / T_MONTOS:
                resto = [c for c in montos if c not in solas]  # las del paso 1 ya quedaron en la escala del anterior
                f.loc[m, resto] /= R
                disparos.append((int(m), "montos", R))
    return {(int(m), c): float(v) for m, fila in f.iterrows() for c, v in fila.items() if v != 1.0}, disparos


def corregir(df: pd.DataFrame, mes: str = "foto_mes", log=print, calculados=None) -> pd.DataFrame:
    """df con los factores aplicados. `calculados`: lo que ya devolvió factores(df) (así no se calcula dos veces)."""
    fac, disparos = calculados or factores(df, mes)
    for m, c, r in disparos:
        log(f"  ESCALA {m}: {c} x{r:.3f} contra el mes anterior: se corrige")
    if not fac:
        return df
    df = df.copy()
    meses = df[mes].to_numpy()
    for (m, c), v in fac.items():
        sel = meses == m
        if not np.issubdtype(df[c].dtype, np.floating):
            df[c] = df[c].astype(np.float32)
        df.loc[sel, c] = (df.loc[sel, c].to_numpy() * v).astype(df[c].dtype)
    return df


# Regla VACIAS: la versión parcial del relleno de rotas. En 2019 la fracción de vacíos de una columna sube como mucho
# 0,044 de un mes al siguiente.
T_VACIAS = 0.10


def rellenar_vacias(df: pd.DataFrame, mes: str = "foto_mes", cliente: str = "numero_de_cliente", log=print):
    """Mes por mes, en orden: si la fracción de vacíos de una columna sube más de T_VACIAS contra el mes anterior, las
    celdas vacías del mes toman el valor del mismo cliente en el mes anterior (ya rellenado). Sólo usa datos hasta m."""
    cols = [c for c in df.columns if c not in EXCLUIR]
    fr = df[cols].isna().groupby(df[mes]).mean()
    copiado = False
    meses = list(fr.index)
    for a, m in zip(meses, meses[1:]):
        salto = fr.loc[m] - fr.loc[a]  # contra el anterior ya rellenado
        for c in salto.index[salto > T_VACIAS]:
            if not copiado:
                df, copiado = df.copy(), True
            previo = df.loc[df[mes] == a, [cliente, c]].set_index(cliente)[c]
            sel = ((df[mes] == m) & df[c].isna()).to_numpy()
            df.loc[sel, c] = df.loc[sel, cliente].map(previo).to_numpy()
            fr.loc[m, c] = df.loc[(df[mes] == m).to_numpy(), c].isna().mean()
            log(f"  VACIAS {m}: {c} sube {salto[c]:.1%} de vacíos: se rellenan {int(sel.sum()):,} con el mes anterior "
                f"(quedan {int(df.loc[sel, c].isna().sum()):,})")
    return df
