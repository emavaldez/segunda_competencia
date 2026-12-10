"""El "parte de datos" del aula: el mes que llega contra el anterior, cliente por cliente, variable por variable.

No entrena nada: lee dos meses, calcula unas pocas estadísticas pareadas por variable, las compara con la banda que esa
variable tuvo en la historia (`bandas.json`, se arma con los meses <= 202006) y dice qué cambió de forma
anormal, qué parece ser y qué hacer. Tarda segundos.

Los umbrales van por variable y contra su propia historia: un umbral único marca lo real (`mcaja_ahorro` x1,23, límites
de tarjeta x2,5) o deja pasar lo roto (`ctrx_quarter` x0,655 en 202006).

Acciones, en tres niveles (se definen de antemano):
  A  automática: rotas totales (valor del último mes sano).
  B  automática si la razón pasa su chequeo: razón pareada fuera de banda (unidad, inflación común, degradada), dividir por la razón.
  C  aviso con comando sugerido: parciales, centinelas, signo, reloj, barajada, constantes.

Uso:
  python aula/parte.py ARCHIVO --estado DIR [--anterior ARCHIVO_O_MES] [--mes M] [--guardar]
  python aula/parte.py --estado DIR --armar-bandas [--hasta 202006]
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import util as C

OK, AVISO, ROJO = "ok", "aviso", "rojo"
SEMAFORO = {OK: "VERDE", AVISO: "AMARILLO", ROJO: "ROJO"}
MIN_PARES = 50           # clientes comunes para correlación y diferencias
MIN_PARES_RAZON = 500    # con menos (cheques rechazados, fechas de mora) la razón es ruido: 202004 y 202005 la mueven x2 y x0,6
MUESTRA_SPEARMAN = 40_000
RACHA_ESTABLE = 2        # pares mes contra mes seguidos dentro de la banda para aceptar un nivel nuevo
MIN_HISTORIA = 3         # meses con dato para que una banda exista
MARGEN_RAZON = 1.25      # sobre la banda de la historia; con 1,15 salta la cuarentena de 202004 en 5 variables
MARGEN_FACTOR = 1.05     # el factor común normal es 1,000-1,032; la alarma va en 0,93-1,08
TOL_SUBE = dict(cero=0.10, nan=0.10, pasa_cero=0.10, pasa_vacio=0.10, neg=0.03, fuera=0.05, igual=0.0)
# La correlación puede bajar bajo su banda hasta la mitad de lo que ya le falta a 1 (mín. 0,05): Master_mpagado y
# Visa_status bajan 0,1-0,16 por calendario sin estar rotos, y una variable de 0,99 que cae a 0,9 sí es noticia.
TOL_SPEARMAN = 0.6
REL_SUBE = dict(neg=0.15)  # los negativos de `*_fultimo_cierre` y `mrentabilidad*` se mueven con el calendario y el tiempo
ROJO_EXTRA = 1.25        # fuera de banda por MARGEN_RAZON * ROJO_EXTRA es rojo, no aviso
# Variables con reloj: diferencia esperada contra el mes anterior (la modal de la historia manda; esto es sólo la lista).
RELOJ = ("cliente_edad", "cliente_antiguedad")
# Rotas ya conocidas que la banda no debe aprender: (mes, variable). ctrx_quarter llega con un mes del trimestre en cero.
CONOCIDAS = {(202006, "ctrx_quarter")}
ES_MONTO = re.compile(r"^(?:Master_|Visa_)?m[a-z_]+$")
STATS = ("razon", "igual", "pasa_cero", "pasa_vacio", "spearman", "cero", "nan", "neg", "fuera", "distintos", "dif_moda",
         "dif_frac")
GLOBALES = ("filas", "siguen", "nuevos", "edad_ok", "antig_ok", "duplicados", "factor")


def montos(cols):
    return [c for c in cols if c != C.MES and ES_MONTO.match(c)]


def fmt(x, d=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{x:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def pct(x, d=1):
    return fmt(100 * x, d) + " %"


# ---------------------------------------------------------------- estadísticas pareadas

def con_indice(d):
    """Un cliente por fila, índice = id (el último si viene repetido). Devuelve (tabla, duplicados)."""
    if C.ID in d.columns:
        d = d.set_index(C.ID)
    dup = int(d.index.duplicated().sum())
    return d[~d.index.duplicated(keep="last")], dup


def _razon(a, b):
    """Mediana de a/b entre los clientes con los dos > 0; en conteos chicos (mediana < 5) la razón de sumas."""
    ok = (a > 0) & (b > 0)
    if ok.sum() < MIN_PARES_RAZON:
        return np.nan
    a, b = a[ok], b[ok]
    return float(a.sum() / b.sum()) if np.median(a) < 5 else float(np.median(a / b))


def _spearman(a, b, idx):
    a, b = a[idx], b[idx]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < MIN_PARES or len(np.unique(a[ok])) < 2 or len(np.unique(b[ok])) < 2:
        return np.nan
    return float(np.corrcoef(rankdata(a[ok]), rankdata(b[ok]))[0, 1])


def _dif_moda(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < MIN_PARES:
        return np.nan, np.nan
    v, n = np.unique(a[ok] - b[ok], return_counts=True)
    return float(v[n.argmax()]), float(n.max() / ok.sum())


def _stats_columna(c, x, pa, pb, idx):
    """x: la columna del mes completo; pa, pb: la misma columna de los clientes comunes (nuevo, anterior)."""
    ok = np.isfinite(x)
    fin = np.isfinite(pa) & np.isfinite(pb)
    pre = pb[np.isfinite(pb)]
    antes = pb[np.isfinite(pb) & (pb != 0)]
    s = dict(razon=_razon(pa, pb), cero=float((x == 0).mean()), nan=float((~ok).mean()), neg=float((x < 0).mean()),
             distintos=float(len(np.unique(x[ok]))), spearman=_spearman(pa, pb, idx),
             igual=float((pa[fin] == pb[fin]).mean()) if fin.any() else np.nan,
             pasa_cero=float(((pa == 0) & (pb != 0) & fin).sum() / max(len(antes), 1)),
             pasa_vacio=float((~np.isfinite(pa) & np.isfinite(pb)).sum() / max(len(pre), 1)),
             fuera=float(((x[ok] < pre.min()) | (x[ok] > pre.max())).mean()) if len(pre) and ok.any() else np.nan,
             dif_moda=np.nan, dif_frac=np.nan)
    if c in RELOJ:
        s["dif_moda"], s["dif_frac"] = _dif_moda(pa, pb)
    return s


def estadisticas(nuevo, anterior, cols=None):
    """Tabla (una fila por variable) y globales del mes `nuevo` contra `anterior`, sobre los clientes comunes."""
    nuevo, dup = con_indice(nuevo)
    anterior, _ = con_indice(anterior)
    cols = [c for c in (cols or nuevo.columns) if c in anterior.columns and c in nuevo.columns and c not in (C.MES, C.CLASE)]
    comunes = nuevo.index.intersection(anterior.index)
    idx = np.random.default_rng(0).choice(len(comunes), min(len(comunes), MUESTRA_SPEARMAN), replace=False)
    filas = {}
    for c in cols:
        filas[c] = _stats_columna(c, nuevo[c].to_numpy(np.float64), nuevo.loc[comunes, c].to_numpy(np.float64),
                                  anterior.loc[comunes, c].to_numpy(np.float64), idx)
    t = pd.DataFrame.from_dict(filas, orient="index")[list(STATS)]
    return t, _globales(t, nuevo, anterior, comunes, dup)


def _globales(t, nuevo, anterior, comunes, dup):
    g = dict(filas=len(nuevo) / len(anterior), siguen=len(comunes) / len(anterior), nuevos=1 - len(comunes) / len(nuevo),
             duplicados=dup, edad_ok=np.nan, antig_ok=np.nan)
    if len(comunes) and "cliente_edad" in nuevo.columns:
        de = nuevo.loc[comunes, "cliente_edad"].to_numpy() - anterior.loc[comunes, "cliente_edad"].to_numpy()
        g["edad_ok"] = float(np.isin(de, [0, 1]).mean())
    if len(comunes) and "cliente_antiguedad" in nuevo.columns:
        da = nuevo.loc[comunes, "cliente_antiguedad"].to_numpy() - anterior.loc[comunes, "cliente_antiguedad"].to_numpy()
        g["antig_ok"] = float((da == 1).mean())
    m = [c for c in montos(t.index) if t.at[c, "razon"] == t.at[c, "razon"] and t.at[c, "cero"] < 0.99]
    g["factor"] = float(np.median(t.loc[m, "razon"])) if m else np.nan
    return g


# ---------------------------------------------------------------- bandas

def _rota(t, normal_cero, normal_nan):
    """Rota = casi todo cero (o vacío) cuando lo normal de esa variable no lo es (como detectar_rotas)."""
    return ((t.cero >= 0.99) & (normal_cero < 0.9)) | ((t.nan >= 0.99) & (normal_nan < 0.9))


def tabla_historia(leer, meses):
    """Estadísticas de cada par de meses consecutivos de `meses`. `leer(m)` devuelve el mes (id en índice o columna)."""
    out, prev = {}, None
    for m in meses:
        d = leer(m)
        if prev is not None and C.sumar_meses(prev[0], 1) == m:
            out[m] = estadisticas(d, prev[1])
        prev = (m, d)
    return out


def resumir(historia, hasta=None):
    """Bandas [mínimo, máximo] por variable y estadística, y de los globales, con los pares <= hasta.

    Los pares donde la variable está rota (en cualquiera de los dos meses) o es una rota conocida no entran: la banda
    describe lo normal, no lo que ya sabemos que vino mal.
    """
    meses = [m for m in sorted(historia) if hasta is None or m <= hasta]
    normal = {s: pd.DataFrame({m: historia[m][0][s] for m in meses}).median(axis=1) for s in ("cero", "nan")}
    rotas = {m: _rota(historia[m][0], normal["cero"], normal["nan"]) for m in meses}
    excluidos = [(m, v) for m in meses for v in historia[m][0].index
                 if (m, v) in CONOCIDAS or rotas[m][v] or rotas.get(C.sumar_meses(m, -1), rotas[m]).get(v, False)]
    por_stat = {s: pd.DataFrame({m: historia[m][0][s] for m in meses}) for s in STATS}
    for m, v in excluidos:
        for s in STATS:
            por_stat[s].at[v, m] = np.nan
    variables = {}
    for v in por_stat["razon"].index:
        variables[v] = {s: _banda(por_stat[s].loc[v].to_numpy(float)) for s in STATS}
    glob = {g: _banda(np.array([historia[m][1][g] for m in meses], float)) for g in GLOBALES}
    return dict(hasta=meses[-1], meses=meses, variables=variables, globales=glob, montos=montos(list(variables)),
                excluidos=[[m, v] for m, v in excluidos if (m, v) in CONOCIDAS or rotas[m][v]])


def _banda(x):
    x = x[np.isfinite(x)]
    return [float(x.min()), float(x.max())] if len(x) >= MIN_HISTORIA else None


def bandas(leer, meses, hasta=None):
    return resumir(tabla_historia(leer, meses), hasta)


def escribir_bandas(est_dir, hasta=202006):
    """Arma bandas.json en el estado con los meses <= hasta que tenga. Es lo que hay que llamar al simular."""
    est_dir = Path(est_dir)
    meses = sorted(int(p.stem) for p in (est_dir / "crudo").glob("*.parquet") if int(p.stem) <= hasta)
    b = bandas(lambda m: pd.read_parquet(est_dir / "crudo" / f"{m}.parquet"), meses)
    C.guardar_json(b, est_dir / "bandas.json")
    return b


# ---------------------------------------------------------------- reglas: qué es cada cosa

class Caso:
    """Una variable del mes: sus estadísticas, su banda, el factor común de los montos y los meses de distancia."""

    def __init__(self, v, s, b, fc, fc_fuera, g):
        self.v, self.s, self.b, self.fc, self.fc_fuera, self.g = v, s, b, fc, fc_fuera, g

    def banda(self, stat):
        b = self.b.get(stat)
        if not b:
            return None
        lo, hi = b
        if stat == "razon":
            return lo ** self.g, hi ** self.g
        ancho = 0.05 * (self.g - 1)  # cada mes de distancia al mes sano ensancha la banda
        if stat == "spearman":
            return lo - ancho, hi
        return (lo, hi + ancho) if stat in TOL_SUBE else (lo, hi)

    def hi(self, stat, defecto=0.0):
        b = self.banda(stat)
        return b[1] if b else defecto

    def lo(self, stat, defecto=1.0):
        b = self.banda(stat)
        return b[0] if b else defecto

    def sube(self, stat):
        x = self.s[stat]
        return self.banda(stat) is not None and x == x and x > self.hi(stat) * (1 + REL_SUBE.get(stat, 0)) + TOL_SUBE[stat]

    def razon_fuera(self, margen=MARGEN_RAZON):
        r, b = self.s["razon"], self.banda("razon")
        return b is not None and r == r and r > 0 and (r > b[1] * margen or r < b[0] / margen)


def _potencia_de_10(r):
    k = np.log10(r)
    return abs(k - round(k)) < 0.1 and round(k) != 0 and 10.0 ** round(k)


def _tiempo(r):
    return next((f for f in (12.0, 1 / 12) if abs(r / f - 1) < 0.1), False)


# Reglas en orden: la primera que acepta decide. Cada una devuelve None, o (estadística que la explica, factor o None).
def _se_vacio(c):
    """Pasó a tener un solo valor siendo una variable con valores: cuando era casi todo cero (cheques, cajas) la banda de
    ceros no lo separa, los valores distintos sí."""
    return c.s["distintos"] <= 1 and c.lo("distintos", 0) > 1


def _vacia(c):
    return ("nan", None) if c.s["nan"] >= 0.99 and (c.hi("nan") < 0.9 or _se_vacio(c)) else None


def _ceros(c):
    return ("cero", None) if c.s["cero"] >= 0.99 and (c.hi("cero") < 0.9 or _se_vacio(c)) else None


def _constante(c):
    return ("distintos", None) if _se_vacio(c) else None


def _reloj(c):
    b = c.banda("dif_moda")
    d = c.s["dif_moda"]
    if c.v in RELOJ and b and d == d and c.s["dif_frac"] >= 0.5 and not b[0] <= d <= b[1]:
        return "dif_moda", d - (b[0] + b[1]) / 2
    return None


def _tiempo_(c):
    r = c.s["razon"]
    return ("razon", f) if c.razon_fuera() and r == r and (f := _tiempo(r)) else None


def _unidad(c):
    r = c.s["razon"]
    return ("razon", f) if c.razon_fuera() and r == r and r > 0 and (f := _potencia_de_10(r)) else None


def _signo(c):
    s = c.s["spearman"]
    return ("spearman", None) if s == s and s < -0.5 and c.lo("spearman") > 0.5 else None


def _barajada(c):
    s = c.s["spearman"]
    return ("spearman", None) if s == s and s < 0.2 and c.lo("spearman") >= 0.8 else None


def _inflacion(c):
    """Todos los montos con el mismo factor: la razón de la variable, sacado el factor, vuelve a su banda."""
    r, b = c.s["razon"], c.banda("razon")
    if not (c.fc_fuera and ES_MONTO.match(c.v) and b and r == r and r > 0):
        return None
    return ("razon", c.fc) if b[0] / MARGEN_RAZON <= r / c.fc <= b[1] * MARGEN_RAZON else None


def _degradada(c):
    return ("razon", c.s["razon"]) if c.razon_fuera() else None


def _parcial_cero(c):
    return ("pasa_cero", None) if c.sube("pasa_cero") else None


def _parcial_vacio(c):
    return ("pasa_vacio", None) if c.sube("pasa_vacio") else None


def _ruido(c):
    """Correlación por debajo de su banda; la tolerancia es chica en las muy estables (0,99) y grande en las flojas."""
    s, lo = c.s["spearman"], c.lo("spearman")
    return ("spearman", None) if s == s and c.banda("spearman") and s < lo - max(0.05, TOL_SPEARMAN * (1 - lo)) else None


def _negativos(c):
    return ("neg", None) if c.sube("neg") else None


def _identica(c):
    return ("igual", None) if c.s["igual"] >= 0.99 and c.hi("igual", 1.0) < 0.9 else None


def _centinela(c):
    return ("fuera", None) if c.sube("fuera") else None


def _nivel_ceros(c):
    return ("cero", None) if c.sube("cero") or c.s["cero"] < c.lo("cero", 0) - TOL_SUBE["cero"] else None


def _nivel_vacios(c):
    return ("nan", None) if c.sube("nan") else None


# (tipo, regla, estado, nivel, acción). {f} = factor; {v} = variable.
REGLAS = (
    ("vacía", _vacia, ROJO, "A", "valor del último mes sano"),
    ("rota total (ceros)", _ceros, ROJO, "A", "valor del último mes sano"),
    ("constante", _constante, ROJO, "C", "pasar a vacío y usar el valor anterior; o --anular {v}"),
    ("reloj corrido", _reloj, ROJO, "C", "{r} a {v}"),
    ("unidad de tiempo", _tiempo_, ROJO, "B", "multiplicar {v} por {i}"),
    ("cambio de unidad", _unidad, ROJO, "B", "dividir {v} por {f}"),
    ("signo invertido", _signo, ROJO, "C", "multiplicar {v} por -1"),
    ("barajada", _barajada, ROJO, "C", "--anular {v}"),
    ("inflación común", _inflacion, ROJO, "B", "dividir {v} por {f} (todos los montos)"),
    ("escala degradada", _degradada, AVISO, "B", "dividir {v} por {f}"),
    ("parcial a cero", _parcial_cero, AVISO, "C", "las celdas que pasaron a cero toman el valor anterior"),
    ("parcial a vacío", _parcial_vacio, AVISO, "C", "las celdas vacías toman el valor anterior"),
    ("ruido / correlación baja", _ruido, AVISO, "C", "--anular {v} si la correlación < 0,2"),
    ("igual al mes anterior", _identica, AVISO, "C", "revisar: trae el valor anterior"),
    ("negativos nuevos", _negativos, AVISO, "C", "centinela o signo: pasar a vacío (--anular {v})"),
    ("valores fuera de lo visto", _centinela, AVISO, "C", "centinela: pasar a vacío (--anular {v})"),
    ("% de ceros fuera de banda", _nivel_ceros, AVISO, "C", "mirar; puede ser real (como las cajas en 202004)"),
    ("% de vacíos fuera de banda", _nivel_vacios, AVISO, "C", "mirar"),
)
# Fuera de banda por mucho más que el margen: la degradada pasa de aviso a rojo.
DETALLE = dict(razon="razón", igual="idénticos", pasa_cero="pasa a cero", pasa_vacio="pasa a vacío", spearman="correlación",
               cero="ceros", nan="vacíos", neg="negativos", fuera="fuera de lo visto", distintos="valores distintos",
               dif_moda="diferencia modal")
EN_PCT = ("igual", "pasa_cero", "pasa_vacio", "cero", "nan", "neg", "fuera")


def _detalle(stat, x, banda):
    f = (lambda y: pct(y)) if stat in EN_PCT else (lambda y: fmt(y, 2 if stat != "distintos" else 0))
    return f"{DETALLE[stat]} {f(x)}" + (f" (banda {f(banda[0])} a {f(banda[1])})" if banda else "")


def _factor(f):
    """El factor como se dice en voz alta: 0,65 también es "x1,53" (lo que hay que multiplicar)."""
    if f is None:
        return ""
    if f >= 10 and abs(f - round(f)) < 1e-9:
        return fmt(f, 0)
    return fmt(f, 2) + (f" (= x{fmt(1 / f, 2)})" if 0 < f < 0.95 else "")


def clasificar(caso):
    for tipo, regla, estado, nivel, accion in REGLAS:
        r = regla(caso)
        if r is None:
            continue
        stat, f = r
        if tipo == "escala degradada" and caso.razon_fuera(MARGEN_RAZON * MARGEN_RAZON * ROJO_EXTRA):
            estado = ROJO
        return dict(estado=estado, tipo=tipo, nivel=nivel, factor=f if f is None else float(f), stat=stat,
                    detalle=_detalle(stat, caso.s[stat], caso.banda(stat)),
                    accion=accion.format(v=caso.v, f=_factor(f), i=_factor(1 / f if f else None),
                                         r=("restar " if (f or 0) > 0 else "sumar ") + fmt(abs(f or 0), 0)))
    return dict(estado=OK, tipo="", nivel="", factor=None, stat="", detalle="", accion="")


# ---------------------------------------------------------------- el parte

def _estado_global(g, b):
    """Líneas de los globales: clientes, edad, antigüedad, duplicados, factor común de los montos."""
    def lim(stat, lo_tol=0.0, hi_tol=0.0):
        x, bb = g[stat], b.get(stat)
        if not bb or x != x:
            return OK
        return OK if bb[0] - lo_tol <= x <= bb[1] + hi_tol else AVISO

    res = {
        "filas": lim("filas", 0.01, 0.01),
        "siguen": lim("siguen", 0.003, 1.0),
        "nuevos": lim("nuevos", 1.0, 0.01),
        "edad_ok": lim("edad_ok", 0.001, 1.0),
        "antig_ok": lim("antig_ok", 0.001, 1.0),
        "duplicados": AVISO if g["duplicados"] else OK,
        "factor": lim("factor", 0.0, 0.0),
    }
    fb = b.get("factor")
    if fb and g["factor"] == g["factor"]:
        res["factor"] = OK if fb[0] / MARGEN_FACTOR <= g["factor"] <= fb[1] * MARGEN_FACTOR else ROJO
    graves = dict(filas=lambda x: not 0.9 <= x <= 1.1, siguen=lambda x: x < 0.985, edad_ok=lambda x: x < 0.9,
                  antig_ok=lambda x: x < 0.9)
    for k, f in graves.items():
        if g[k] == g[k] and f(g[k]):
            res[k] = ROJO
    return res


def parte(nuevo, anterior, bandas, ultimo_sano=None, mes=None, rachas=None):
    """El parte del mes `nuevo` contra `anterior`.

    ultimo_sano: {variable: (mes, Series con el valor por cliente)} para las variables que el anterior trajo rotas;
    esas se comparan contra su último mes sano, con la banda ensanchada por los meses de distancia.
    rachas: {variable: pares seguidos mes contra mes dentro de la banda} de esas variables. Con RACHA_ESTABLE pares el
    nivel nuevo es el normal (como `chomebanking_transacciones`, x10 desde 201911): la variable deja de compararse con su
    último mes sano y desde ese mes vale la comparación contra el anterior. Una rota de un solo mes no llega a la racha.
    Devuelve un dict: mes, estado, globales, tabla (DataFrame, una fila por variable), decisiones (lo que va al tablero).
    """
    t0 = time.time()
    mes = mes or _mes_de(nuevo)
    t, g = estadisticas(nuevo, anterior, list(bandas["variables"]))
    sano = dict(ultimo_sano or {})
    fb = bandas["globales"].get("factor")
    fc = g["factor"]
    fc_fuera = bool(fb and fc == fc and not fb[0] / MARGEN_FACTOR <= fc <= fb[1] * MARGEN_FACTOR)
    rachas_ant = rachas or {}
    rachas_ahora = {}
    for v in [v for v in sano if v in t.index]:
        corta = clasificar(Caso(v, t.loc[v].to_dict(), bandas["variables"][v], fc, fc_fuera, 1))
        racha = rachas_ant.get(v, 0) + 1 if corta["estado"] == OK else 0
        if racha >= RACHA_ESTABLE:
            del sano[v]  # su nivel de ahora es el normal: sigue con las estadísticas contra el mes anterior
        else:
            rachas_ahora[v] = racha
    for v, (m_sano, serie) in sano.items():
        if v in t.index:
            solo = pd.DataFrame({v: serie})
            nuevo_i, _ = con_indice(nuevo)
            t.loc[v] = estadisticas(nuevo_i[[v]], solo, [v])[0].loc[v]
    filas = []
    for v in t.index:
        distancia = max(C.mes_a_indice(mes) - C.mes_a_indice(sano[v][0]), 1) if v in sano else 1
        r = clasificar(Caso(v, t.loc[v].to_dict(), bandas["variables"][v], fc, fc_fuera, int(distancia)))
        filas.append(dict(variable=v, contra=sano[v][0] if v in sano else None, **r, **t.loc[v].to_dict()))
    tabla = pd.DataFrame(filas).set_index("variable")
    prev = C.sumar_meses(mes, -1)
    # Lo que el mes siguiente tiene que comparar contra un mes sano: las rotas y las degradadas (no los avisos de lo
    # que puede ser real, como las cajas en 202004).
    malas = tabla.index[(tabla.estado == ROJO) | (tabla.tipo == "escala degradada")]
    proximos = {v: int(sano[v][0]) if v in sano else prev for v in malas}
    rachas_ahora = {v: n for v, n in rachas_ahora.items() if v in proximos and n}
    glob = dict(valores=g, estados=_estado_global(g, bandas["globales"]), factor_fuera=fc_fuera)
    estado = _peor([*glob["estados"].values(), *tabla.estado])
    return dict(mes=mes, estado=estado, globales=glob, tabla=tabla, bandas_hasta=bandas["hasta"],
                segundos=round(time.time() - t0, 1), proximos=proximos, rachas=rachas_ahora,
                sanos={v: m for v, (m, _) in sano.items()})


def _mes_de(d):
    if C.MES in d.columns:
        return int(d[C.MES].mode().iloc[0])
    raise ValueError("el mes no está en los datos: pasar mes=")


def _peor(estados):
    estados = set(estados)
    return ROJO if ROJO in estados else AVISO if AVISO in estados else OK


# ---------------------------------------------------------------- texto y decisiones

def _linea_clientes(p):
    g = p["globales"]["valores"]
    return (f"clientes  filas {'+' if g['filas'] >= 1 else ''}{fmt((g['filas'] - 1) * 100, 1)} %"
            f" · siguen del mes anterior {pct(g['siguen'])} · edad {pct(g['edad_ok'], 2)}"
            f" · antigüedad +1: {pct(g['antig_ok'], 1)} · duplicados {g['duplicados']}")


DETALLADAS = 3


def texto(p, maximo=12):
    """El parte para la pantalla: cabecera, clientes, montos, lo marcado por variable y cómo deshacer."""
    t, g = p["tabla"], p["globales"]
    marcadas = t[t.estado != OK]
    out = [f"PARTE {p['mes']} · {SEMAFORO[p['estado']]} · {fmt(p['segundos'], 1)} s · bandas hasta {p['bandas_hasta']}",
           _linea_clientes(p) + _marcas_globales(g)]
    f = g["valores"]["factor"]
    out.append(f"montos    factor común x{fmt(f, 3)}" + ("  -> INFLACIÓN: A/B dividir todos los montos por "
               f"{fmt(f, 2)}" if g["factor_fuera"] else "  (en banda)"))
    infl = marcadas[marcadas.tipo == "inflación común"]
    resto = marcadas.drop(infl.index)
    for tipo, grupo in resto.groupby("tipo", sort=False):
        filas = list(grupo.iterrows())
        con_detalle = "; ".join(f"{v} ({r.detalle})" for v, r in filas[:DETALLADAS])
        sin_detalle = ", ".join(v for v, _ in filas[DETALLADAS:maximo])
        out.append(f"{tipo} [{len(grupo)}]: {con_detalle}" + (f"; también {sin_detalle}" if sin_detalle else "")
                   + (f" y {len(grupo) - maximo} más" if len(grupo) > maximo else ""))
        out.append(f"   -> nivel {grupo.nivel.iloc[0]}: {grupo.accion.iloc[0]}"
                   + ("" if len(grupo) == 1 else " (idem las demás)"))
    if len(infl):
        out.append(f"inflación {len(infl)} montos con el factor común (nivel B)")
    if p["sanos"]:
        meses = sorted(set(p["sanos"].values()))
        out.append(f"contra    {len(p['sanos'])} variables contra su último mes sano ({', '.join(map(str, meses))}): "
                   + ", ".join(list(p["sanos"])[:4]) + ("..." if len(p["sanos"]) > 4 else ""))
    if not len(marcadas) and p["estado"] == OK:
        out.append("variables todas dentro de su banda")
    out.append("deshacer  --sin-escala · --anular a,b · entregar --usar respaldo")
    return "\n".join(out)


def _marcas_globales(g):
    malos = [k for k, e in g["estados"].items() if e != OK and k != "factor"]
    return "  <- revisar: " + ", ".join(malos) if malos else ""


def decisiones(p):
    """Lo que se guarda en `decisiones[mes]['parte']` y lee el tablero. Sólo tipos simples (JSON)."""
    t = p["tabla"]
    marcadas = t[t.estado != OK]
    return dict(
        estado=p["estado"], segundos=p["segundos"], factor_montos=p["globales"]["valores"]["factor"],
        inflacion=bool(p["globales"]["factor_fuera"]),
        globales={k: (None if v != v else float(v)) for k, v in p["globales"]["valores"].items()},
        globales_estado=p["globales"]["estados"],
        n_rojas=int((t.estado == ROJO).sum()), n_avisos=int((t.estado == AVISO).sum()),
        variables={v: dict(estado=r.estado, tipo=r.tipo, nivel=r.nivel, accion=r.accion, detalle=r.detalle,
                           factor=None if pd.isna(r.factor) else float(r.factor),
                           contra=None if pd.isna(r.contra) else int(r.contra))
                   for v, r in marcadas.iterrows()},
        sanos={v: int(m) for v, m in p["sanos"].items()}, proximos=p["proximos"], rachas=p["rachas"])


# ---------------------------------------------------------------- estado y CLI

def _leer_mes(est_dir, m, columnas=None):
    return pd.read_parquet(Path(est_dir) / "crudo" / f"{m}.parquet", columns=columnas)


def _series_sanas(est_dir, proximos):
    return {v: (int(m), _leer_mes(est_dir, m, [C.ID, v]).set_index(C.ID)[v]) for v, m in proximos.items()}


def sanos_del_estado(est_dir, anterior_mes, bandas_, atras=2):
    """Variables que el mes anterior trajo mal -> ({variable: (último mes sano, sus valores)}, {variable: racha}).

    Se rearma yendo hacia adelante desde `atras` meses antes: cada mes se compara con el anterior (y con el sano de las
    variables marcadas) y una variable marcada conserva el mes sano que tenía. Si el estado guardó el parte de ese mes
    (`alertas/parte_<mes>.json`, con --guardar) se usa su lista y no se recalcula.
    """
    est_dir = Path(est_dir)
    meses = sorted(int(p.stem) for p in (est_dir / "crudo").glob("*.parquet"))
    cadena = [m for m in meses if C.sumar_meses(anterior_mes, -atras) <= m <= anterior_mes]
    sanos, rachas = {}, {}
    for prev, m in zip(cadena, cadena[1:]):
        guardado = est_dir / "alertas" / f"parte_{m}.json"
        if guardado.exists():
            p = C.leer_json(guardado)
        else:
            p = parte(_leer_mes(est_dir, m), _leer_mes(est_dir, prev), bandas_, sanos, mes=m, rachas=rachas)
        sanos, rachas = _series_sanas(est_dir, p["proximos"]), p.get("rachas", {})
    return sanos, rachas


def cargar_nuevo(ruta, referencia):
    """El archivo que llega, con la lectura tolerante del aula (util.leer): columnas por nombre, coma decimal, ids limpios."""
    d, _, info = C.leer([ruta], list(referencia))
    d[C.MES] = C.parsear_mes(d[C.MES])
    return d


def del_estado(est_dir, nuevo, mes, ant_mes=None, atras=2):
    """El parte de `nuevo` (DataFrame ya leído, mes `mes`) contra `ant_mes` del estado (por defecto el último anterior)."""
    est_dir = Path(est_dir)
    b = C.leer_json(est_dir / "bandas.json")
    ant_mes = ant_mes or max(int(p.stem) for p in (est_dir / "crudo").glob("*.parquet") if int(p.stem) < mes)
    sanos, rachas = sanos_del_estado(est_dir, ant_mes, b, atras)
    return parte(nuevo, _leer_mes(est_dir, ant_mes), b, sanos, mes=mes, rachas=rachas)


def correr(archivo, est_dir, anterior=None, mes=None, atras=2):
    """CLI: lee el archivo, lo compara con `anterior` (archivo o mes del estado) y arma el parte."""
    est_dir = Path(est_dir)
    ultimo = max(int(p.stem) for p in (est_dir / "crudo").glob("*.parquet"))
    referencia = _leer_mes(est_dir, ultimo).columns
    nuevo = cargar_nuevo(archivo, referencia)
    mes = mes or (int(nuevo[C.MES].mode().iloc[0]) if nuevo[C.MES].notna().any() else C.sumar_meses(ultimo, 1))
    if anterior is not None and not str(anterior).isdigit():
        return parte(nuevo, cargar_nuevo(anterior, referencia), C.leer_json(est_dir / "bandas.json"), None, mes=mes)
    return del_estado(est_dir, nuevo, mes, int(anterior) if anterior else None, atras)


def guardar(est_dir, p):
    ruta = Path(est_dir) / "alertas"
    ruta.mkdir(parents=True, exist_ok=True)
    C.guardar_json(decisiones(p), ruta / f"parte_{p['mes']}.json")
    p["tabla"].to_csv(ruta / f"parte_{p['mes']}.csv")


def main():
    ap = argparse.ArgumentParser(description="Parte de datos: el mes que llega contra el anterior, sin entrenar.")
    ap.add_argument("archivo", nargs="?")
    ap.add_argument("--estado", required=True)
    ap.add_argument("--anterior", help="archivo o mes del estado (por defecto, el último del estado)")
    ap.add_argument("--mes")
    ap.add_argument("--atras", type=int, default=2, help="meses hacia atrás para buscar el último mes sano")
    ap.add_argument("--guardar", action="store_true", help="escribe estado/alertas/parte_<mes>.json y .csv")
    ap.add_argument("--armar-bandas", action="store_true")
    ap.add_argument("--hasta", type=int, default=202006)
    a = ap.parse_args()
    if a.armar_bandas:
        b = escribir_bandas(a.estado, a.hasta)
        print(f"bandas.json: {len(b['variables'])} variables, {len(b['meses'])} pares hasta {b['hasta']}")
        return
    if not a.archivo:
        ap.error("falta el ARCHIVO")
    p = correr(a.archivo, a.estado, a.anterior, int(a.mes) if a.mes else None, a.atras)
    print(texto(p))
    if a.guardar:
        guardar(a.estado, p)


if __name__ == "__main__":
    main()
