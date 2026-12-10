"""Las reglas de decisión: deciden qué se entrega cada mes y alimentan los semáforos, las reglas y el veredicto del tablero.

    evaluar(dec_mes, historia, config) -> dict

`dec_mes` es decisiones[mes] (puede estar a medio armar: lo que falte da estado gris), `historia` es el diccionario
decisiones completo (los meses van como texto, "202001") y `config` el config.json del estado. Estrategias: titular =
"modelo" (la de config["modelo"]), "retador", "respaldo" y "alternativa" (sólo cuenta como alternativa robusta si config
declara `alternativa_robusta`). Devuelve:

    reglas      lista de reglas con id, nombre, umbral, valor de hoy, estado, acción, si disparó (forma de aula/tablero_aula.py)
    semaforos   {datos, modelo, reloj}: el peor estado de sus reglas
    veredicto   Seguir / Vigilar / Revisar la receta
    entrega     la estrategia a entregar (la de la primera regla que dispara y esté disponible, o la elegida a mano)
    recomendada lo que decía la regla aunque se haya cambiado a mano
    regla_que_decidio, motivo, siguiente (lo que C1-C3 dejan para el mes siguiente) y efectos (m - 2 no medible)

Cambio a mano: si dec_mes["cambio_a_mano"] = {usar, motivo}, ese `usar` gana y queda marcado; la regla se sigue calculando.
El corte no se mueve nunca desde acá: C2 sólo informa.
"""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

import util as C

TITULAR = "modelo"
ROJO, AMARILLO, VERDE, GRIS = "rojo", "amarillo", "verde", "gris"
PESO = {GRIS: 0, VERDE: 1, AMARILLO: 2, ROJO: 3}
M = 1e6

# Un solo lugar para los umbrales (también los lee el tablero). Los de estructura (nuevos con antigüedad, edad,
# antigüedad +1) están en aula/mes.py y llegan por dec["estructura"].
UMBRALES = dict(
    # filas contra el mes anterior: la cartera creció 0,3 a 2,4 % por mes [medido]; ±5 % es holgura, ±10 % es otra cartera
    filas=(0.05, 0.10),
    # bajas aparentes sobre el mes anterior: las BAJA+1 reales fueron 0,14 a 0,57 % de los clientes; 2 % no es churn, son filas que faltan
    bajas=(0.01, 0.02),
    # PSI del puntaje contra el mes anterior: típico < 0,02, 0,06 a 0,09 en 202003-04, 0,15 en 201908; con datos modificados 0,27 y 0,32
    psi=(0.10, 0.25),
    # montos con salto de escala (mediana fuera de [0,8; 1,25]): 20 o más es rojo
    saltos=20,
    # lista repetida contra el mes anterior, con el corte de 2,8 %: 63,2 a 71,3 % medido en 201912-202006;
    # normal = mínimo − 5 a máximo + 5 puntos; con datos modificados no se movió; bajo 40 % cambiaron los ids
    repetida=(0.58, 0.76, 0.40),
    # concordancia de cada semilla con el ensamble: 91,5 a 93,3 % en la historia
    semilla=(0.90, 0.85),
    # recall de la lista medido en m - 2, con el corte de 2,8 %: 53,1 a 66,0 % en 201912-202004 con ±2 a 3,5
    # puntos de azar; verde = mínimo − 1, rojo bajo mínimo − 6 (con 3,3 % eran 55 y 50: el corte más chico baja el recall solo)
    recall=(0.52, 0.47),
    # minuto de la lista del titular: CE143 con 10 semillas tardó 7,3 a 8,9 min en las pruebas de tiempo;
    # verde hasta 11 (8,9 + 25 %); al 13 el aula entrega el respaldo si no hay lista
    # (disparador en aula.py) y quedan 2 min para subir; 15 es el límite
    minuto=(11, 13, 15),
    # chico contra grande: puntos por debajo del mínimo medido (84,5 % recién nacido; 73,3 % a los 4 meses)
    chico_grande=(0.03, 0.10),
    # C1, regla para pasar el retador a titular: meses medidos mínimos, errores estándar de la media entre meses, proporción de
    # meses a favor, remuestreo pareado, y los últimos meses con media > 0 y cuántos a favor. Con ±5-9 M por mes y un efecto
    # de 1,5 a 3 M, un mes solo no dice nada
    c1=dict(meses=6, errores=2.5, a_favor=0.75, remuestreo=0.975, ultimos=3, ultimos_a_favor=2),
    # C2, provisional: la diferencia entre 2,5 y 3,3 % tiene ±5,5 M por mes; 19 M son 2 desvíos de la suma de tres meses.
    # Sólo informa: el corte vigente no se mueve en el aula
    c2=dict(ultimos=3, suma=19 * M),
    # C3: sólo avisa si la lista salió pasado el minuto verde; ninguna corrida se achica sola
    c3=dict(semillas=None),
)
U = UMBRALES


# ---------------------------------------------------------------- formato

def num(v, d=1, signo=False):
    return f"{v:+,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".") if signo else f"{v:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def pct(v, d=1, signo=False):
    return "sin dato" if v is None else num(100 * v, d, signo) + " %"


def millones(v):
    return num(v / M, 1, True) + " M"


def menor_es_mejor(v, verde, rojo):
    """Verde hasta `verde`, amarillo hasta `rojo`, rojo después; gris sin dato."""
    return GRIS if v is None else VERDE if v <= verde else AMARILLO if v <= rojo else ROJO


def mayor_es_mejor(v, verde, rojo):
    """Verde desde `verde`, amarillo desde `rojo`, rojo por debajo; gris sin dato."""
    return GRIS if v is None else VERDE if v >= verde else AMARILLO if v >= rojo else ROJO


def peor(*estados):
    return max(estados, key=PESO.get)


# ---------------------------------------------------------------- contexto

MEDIDO_PREVIO = Path(__file__).with_name("medido_previo.json")


def medido_previo():
    """Lo medido antes del primer mes del estado, simulado igual que la clase ({mes: {"estrategia", "medido", "pareado"}}):
    con eso C1 y C2 deciden desde el primer mes en vez de esperar a juntar sus meses. Sin el archivo, nada."""
    return json.loads(MEDIDO_PREVIO.read_text(encoding="utf-8")) if MEDIDO_PREVIO.exists() else {}


def _medidos(c):
    """Los meses con la clase ya conocida al decidir en `c.mes` (hasta m − 2), en orden: los previos y los del estado (si
    un mes está en los dos, vale el del estado)."""
    tope = C.sumar_meses(c.mes, -2)
    return [(int(m), d) for m, d in sorted({**c.previa, **c.hist}.items()) if int(m) <= tope]


@dataclass
class Ctx:
    dec: dict
    hist: dict
    config: dict
    previa: dict = field(default_factory=dict)   # medido_previo(): lo medido antes del primer mes del estado

    @property
    def mes(self):
        return int(self.dec["mes"])

    def de(self, k):
        """decisiones del mes `mes + k` (k negativo), o None."""
        return self.hist.get(str(C.sumar_meses(self.mes, k)))

    @property
    def disp(self):
        return set(self.dec.get("cortes") or {})

    @property
    def respaldo_sirve(self):
        """Hay respaldo y sirve: coinciden los ids y tiene al menos la mitad de los envíos (aula.py lo anota al llegar)."""
        return "respaldo" in self.disp and (self.dec.get("respaldo") or {}).get("sirve", True)

    @property
    def robusta(self):
        return bool(self.config.get("alternativa_robusta")) and "alternativa" in self.disp and not self.dec.get("alternativa_igual")

    @property
    def senales(self):
        return (self.dec.get("sin_etiquetas") or {}).get(TITULAR) or {}

    @property
    def minuto(self):
        return (self.dec.get("tiempos") or {}).get("minuto_lista")

    def medido_m2(self):
        """Lo medido del titular, del respaldo y del retador en m - 2, o None (todavía no hay verdad o quedó no medible)."""
        d = self.de(-2)
        if not d or d.get("no_medible") or not (d.get("medido") or {}).get(TITULAR):
            return None
        return d["medido"]


def res(valor, estado, disparo=False, entrega=(), nota=None, efecto=None):
    return dict(valor=valor, estado=estado, disparo=bool(disparo), entrega=tuple(entrega), nota=nota, efecto=efecto)


# ---------------------------------------------------------------- reglas B (deciden la entrega, en este orden)

def _b1(c):
    en = c.dec.get("entrada") or {}
    avisos = [t for t, k in (("faltan columnas", "faltan"), ("columnas de más", "sobran"), ("renombradas", "renombradas"), ("filas duplicadas", "duplicados")) if en.get(k)]
    return res(f"mes {c.mes}, único" + (f"; {', '.join(avisos)}" if avisos else ""), AMARILLO if avisos else VERDE)


ARRASTRE = 4   # la clase del mes j sale de la presencia en j + 1 y j + 2, y la ventana del chico usa j de m − 5 a m − 2


def clase_falsa_previa(c):
    """El último mes k de m − 4 a m − 1 en que B2 disparó por filas o bajas aparentes (su clase salió falsa), o None.
    Mientras la ventana de entrenamiento use la clase de k − 2 o k − 1 (hasta k + 4), el titular entrena con bajas falsas."""
    desde = C.sumar_meses(c.mes, -ARRASTRE)
    ks = [int(k) for k, d in c.hist.items() if desde <= int(k) < c.mes
          and any(f["id"] == "B2" and f.get("efecto") == "clase_falsa" for f in d.get("reglas") or [])]
    return max(ks) if ks else None


def no_medible(c, med):
    """El mes cuya medición sale de una clase falsa: m − 2 si B2 disparó este mes por filas o bajas; m − 2 = k − 1 si
    el mes anterior (k) fue el que disparó (la BAJA+1 de k − 1 sale de la presencia en k)."""
    if med["B2"]["efecto"] == "clase_falsa" or clase_falsa_previa(c) == C.sumar_meses(c.mes, -1):
        return C.sumar_meses(c.mes, -2)
    return None


def _b2(c):
    en, es = c.dec.get("entrada") or {}, c.dec.get("estructura") or {}
    fp = en.get("filas_previo")
    if not fp:
        return res("sin mes anterior", GRIS)
    filas = en["filas"] / fp - 1
    bajas = None if en.get("bajas_aparentes") is None else en["bajas_aparentes"] / fp
    # filas de más (clientes nuevos o que vuelven después de un mes cortado) no falsean la clase: rojo sólo si faltan
    clase_falsa = (filas < 0 and menor_es_mejor(-filas, *U["filas"]) == ROJO) or menor_es_mejor(bajas, *U["bajas"]) == ROJO
    ids = bool((es.get("recomendacion") or {}).get("ids_reasignados"))
    k = None if clase_falsa else clase_falsa_previa(c)
    valido = c.respaldo_sirve and not ids and es.get("siguen_pct", 100) >= 50
    estado = ROJO if clase_falsa or ids else AMARILLO if k else peor(min(AMARILLO, menor_es_mejor(abs(filas), *U["filas"]), key=PESO.get),
                                                                         menor_es_mejor(bajas, *U["bajas"]))
    valor = f"filas {pct(filas, 2, True)}; bajas aparentes {pct(bajas, 2)}" + ("; ids reasignados" if ids else "")
    # el respaldo sale al llegar el mes; el titular, que entrena con la ventana limpia, lo reemplaza si su lista sale
    # antes del minuto límite (fuera del aula el reloj no decide, como en B3)
    m = c.minuto
    titular_a_tiempo = (TITULAR in (c.dec.get("entrenamiento") or {}) and m is not None
                        and (m < U["minuto"][1] or c.dec.get("modo") not in ("ensayo", "aula")))
    nota = None
    if ids:
        nota = "los ids no coinciden con el mes anterior: el respaldo no sirve, se entrega el titular"
    elif (clase_falsa or k) and not valido:
        nota = "no hay respaldo que sirva (sin mes anterior puntuado o siguen menos de la mitad de los clientes): se entrega el titular"
    elif clase_falsa and titular_a_tiempo:
        nota = (f"el respaldo salió al llegar el mes; el titular (ventana limpia) salió al minuto {num(m)}, antes del "
                f"{U['minuto'][1]}, y lo reemplaza")
    elif clase_falsa and m is not None:
        nota = f"el titular salió al minuto {num(m)}, pasado el {U['minuto'][1]}: queda el respaldo"
    elif k:
        valor += f"; arrastra {k}"
        nota = (f"{k} llegó con filas de menos o bajas falsas: el titular entrena sin {C.sumar_meses(k, -2)} y "
                f"{C.sumar_meses(k, -1)} (su clase salió de esa presencia) y se entrega")
    return res(valor, estado, clase_falsa and valido and not titular_a_tiempo, ("respaldo",), nota,
               efecto="clase_falsa" if clase_falsa else None)


def _b3(c):
    m = c.minuto
    en_clase = c.dec.get("modo") in ("ensayo", "aula")   # en otros modos (simulación) los minutos no son los del aula
    estado = menor_es_mejor(m, U["minuto"][0], U["minuto"][1])
    nota = "en la simulación el reloj no decide" if estado == ROJO and not en_clase else None
    opciones = ("retador",) + (("respaldo",) if c.respaldo_sirve else ())   # un respaldo vacío (ids nuevos) no se entrega
    return res("sin tiempo todavía" if m is None else f"lista a los {num(m)} min", estado, en_clase and estado == ROJO, opciones, nota)


def _b4(c):
    saltos, psi = len(c.dec.get("saltos_escala") or []), c.senales.get("psi_puntaje")
    estado = ROJO if saltos >= U["saltos"] or (psi or 0) >= U["psi"][1] else AMARILLO if (psi or 0) >= U["psi"][0] else VERDE
    nota = "no hay alternativa robusta: se anota y se entrega el titular" if estado == ROJO and not c.robusta else None
    return res(f"{saltos} montos con salto; PSI {'sin dato' if psi is None else num(psi, 3)}", estado, estado == ROJO and c.robusta, ("alternativa",), nota)


def _b5(c):
    med = c.medido_m2()
    if med is None:
        return res("sin medir", GRIS)
    t, r = med[TITULAR], med.get("respaldo")
    piso = None if r is None else t["lista"] - r["lista"]
    # rojo por el respaldo sólo si le gana al titular en ≥ 97,5 % de los remuestreos pareados (con ±8,5 M por
    # mes, un mes al revés por azar no es un freno); sin pareado, la comparación directa
    p_resp = ((c.de(-2).get("pareado") or {}).get(f"respaldo|{TITULAR}") or {}).get("lista", {}).get("p_favor")
    pierde = (p_resp >= 0.975) if p_resp is not None else (piso is not None and piso <= 0)
    estado = peor(mayor_es_mejor(t["recall"], *U["recall"]), GRIS if piso is None else ROJO if pierde else VERDE)
    ret = med.get("retador")
    pasa = bool(ret) and ret["recall"] >= U["recall"][1] and (r is None or ret["lista"] > r["lista"])
    valor = f"recall {pct(t['recall'])}; " + ("sin respaldo medido" if piso is None else f"titular − respaldo {millones(piso)}")
    nota = "el retador no pasó las dos condiciones ese mes: se entrega el titular" if estado == ROJO and not pasa else None
    return res(valor, estado, estado == ROJO, ("retador",) if pasa else (), nota)


B = ("B1", "B2", "B3", "B4", "B5")


# ---------------------------------------------------------------- señales (no deciden; alimentan semáforos y veredicto)

def _s1(c):
    v = c.senales.get("lista_repetida")
    lo, hi, piso = U["repetida"]
    return res(pct(v), GRIS if v is None else ROJO if v < piso else VERDE if lo <= v <= hi else AMARILLO)


def _s2(c):
    v = c.senales.get("concordancia_semillas")
    return res(pct(v), mayor_es_mejor(v, *U["semilla"]))


def _s3(c):
    med = c.medido_m2()
    v = None if med is None else med[TITULAR]["recall"]
    return res("sin medir" if v is None else pct(v), mayor_es_mejor(v, *U["recall"]))


def _s4(c):
    """Chico contra grande (titular y retador): contra el mínimo de lo que ya se vio en el estado, menos 3 y 10 puntos."""
    v = (c.dec.get("concordancia") or {}).get(f"{TITULAR}|retador")
    previos = [d["concordancia"][f"{TITULAR}|retador"] for m, d in c.hist.items() if int(m) < c.mes and f"{TITULAR}|retador" in (d.get("concordancia") or {})]
    if v is None or not previos:
        return res("sin retador" if v is None else f"{pct(v)}; sin meses anteriores para comparar", GRIS)
    piso = min(previos)
    return res(f"{pct(v)} (mínimo anterior {pct(piso)})", mayor_es_mejor(v, piso - U["chico_grande"][0], piso - U["chico_grande"][1]))


def _d1(c):
    """Variables rotas: amarillo si hay más que el máximo de la historia del estado (no se hace nada: el modelo las rellena)."""
    cal = c.dec.get("calidad")
    if cal is None:
        return res("sin calidad", GRIS)
    n = len(cal.get("rotas") or [])
    previas = [len((d.get("calidad") or {}).get("rotas") or []) for m, d in c.hist.items() if int(m) < c.mes and d.get("calidad")]
    return res(f"{n} rotas" + (f" (máximo anterior {max(previas)})" if previas else ""), AMARILLO if previas and n > max(previas) else VERDE)


# ---------------------------------------------------------------- reglas C (para el mes siguiente)

def _c1(c):
    cfg = U["c1"]
    clave = f"retador|{TITULAR}"
    meses = [(m, d["pareado"][clave]["banda"]) for m, d in _medidos(c) if not d.get("no_medible") and clave in (d.get("pareado") or {})]
    pares = [p for _, p in meses]
    if not pares:
        return res(f"Todavía no hay meses medidos con E2 (la regla decide con {cfg['meses']}).", GRIS)
    dif, ds = np.array([p["dif"] for p in pares]), np.array([p["desvio"] for p in pares])
    n, a_favor = len(dif), int((dif > 0).sum())
    resumen = (f"E2 contra E1 (banda de cortes 2-5 %), {meses[0][0]}-{meses[-1][0]}: {millones(dif.mean())} por mes en promedio; "
               f"E2 ganó {a_favor} de {n} meses.")
    if n < cfg["meses"]:
        # con menos meses que los que pide la regla se muestra lo medido, pero no decide
        k = cfg["meses"] - n
        return res(f"{resumen}\n{'Falta 1 mes medido' if k == 1 else f'Faltan {k} meses medidos'} para que la regla decida.", GRIS)
    errores = dif.mean() / (dif.std(ddof=1) / math.sqrt(len(dif))) if dif.std(ddof=1) > 0 else math.inf * np.sign(dif.mean())
    remuestreo = 0.5 * (1 + math.erf(dif.sum() / math.sqrt((ds ** 2).sum()) / math.sqrt(2)))
    ult = dif[-cfg["ultimos"]:]
    pruebas = {"media": errores > cfg["errores"], "meses a favor": (dif > 0).mean() >= cfg["a_favor"], "remuestreo": remuestreo >= cfg["remuestreo"],
               "últimos": ult.mean() > 0 and (ult > 0).sum() >= cfg["ultimos_a_favor"]}
    falta = [k for k, ok in pruebas.items() if not ok]
    valor = (f"{resumen}\n{num(errores)} errores estándar; remuestreo {num(remuestreo, 3)}; últimos {len(ult)}: {millones(ult.mean())} por mes.\n"
             + (f"No pasa ({', '.join(falta)}): E1 sigue de titular." if falta else "Pasa todas las pruebas."))
    return res(valor, VERDE if falta else AMARILLO, not falta)


def _c2(c):
    cfg = U["c2"]
    vig = f"{100 * ((c.dec.get('corte') or {}).get('fraccion') or c.config.get('corte') or 0.028):.1f}"
    medidos = [(m, d["medido"][TITULAR]["grilla"]) for m, d in _medidos(c) if (d.get("medido") or {}).get(TITULAR, {}).get("grilla")]
    medidos = medidos[-cfg["ultimos"]:]
    ms = [g for _, g in medidos]
    if len(ms) < cfg["ultimos"] or vig not in ms[0]:
        return res(f"{len(ms)} de {cfg['ultimos']} meses medidos (la regla compara los últimos {cfg['ultimos']}).", GRIS)
    difs = {g: sum(m[g] - m[vig] for m in ms) for g in ms[0] if g != vig}
    mejores = {g: s for g, s in difs.items() if s > cfg["suma"] and all(m[g] > m[vig] for m in ms)}
    coma = lambda g: g.replace(".", ",")
    detalle = (f"Cuánto habría ganado cada corte de más (+) o de menos (−) que el {coma(vig)} %, sumando {medidos[0][0]}-{medidos[-1][0]}: "
               + " · ".join(f"{coma(g)} %: {millones(s)}" for g, s in sorted(difs.items())))
    if mejores:
        g = max(mejores, key=mejores.get)
        return res(f"El {coma(g)} % le ganó al {coma(vig)} % los {len(ms)} meses, por {millones(mejores[g])}. Sólo informa: el corte no se mueve.\n{detalle}",
                   AMARILLO, True, nota=g)
    return res(f"Sigue el {coma(vig)} %: ningún corte le ganó los {len(ms)} meses por más de {num(cfg['suma'] / M, 0)} M.\n{detalle}", VERDE)


def _c3(c):
    m = c.minuto
    if m is None:
        return res("sin tiempo todavía", GRIS)
    tarde = m > U["minuto"][0]
    return res(f"lista a los {num(m)} min" + (": tarde (el mes siguiente va igual con todas las semillas)" if tarde else ""), AMARILLO if tarde else VERDE, tarde)


# ---------------------------------------------------------------- la tabla de reglas

@dataclass(frozen=True)
class Regla:
    id: str
    nombre: str
    semaforo: str
    umbral: str
    accion: str
    medir: Callable
    usa_verdad: bool = False


def _u(k):
    return tuple(round(100 * x) if isinstance(x, float) else x for x in U[k])


REGLAS = (
    Regla("B1", "Archivo válido", "datos", "mes único e igual al esperado; están el id y el mes",
          "Si no, no se procesa: se corrige el archivo y se relanza. Columnas que faltan, de más o duplicados: se anota y sigue.", _b1),
    Regla("B2", "Integridad", "datos",
          f"filas ±{_u('filas')[0]} % verde, ±{_u('filas')[1]} % rojo; bajas aparentes {_u('bajas')[0]} % verde, {_u('bajas')[1]} % rojo",
          f"En rojo se entrega el respaldo al llegar el mes; si la lista del titular (ventana limpia) sale antes del minuto "
          f"{U['minuto'][1]}, lo reemplaza. El mes m − 2 queda no medible (su clase sale falsa). En los meses siguientes el "
          "titular entrena sin los meses cuya clase salió de esa presencia.", _b2),
    Regla("B3", "Reloj", "reloj", f"lista del titular: verde hasta el minuto {U['minuto'][0]}, amarillo hasta el {U['minuto'][1]}",
          f"Pasado el minuto {U['minuto'][1]} sin lista se entrega el respaldo (E2 sale después de la lista del chico, así que "
          f"todavía no está; si llega, cambiarla es a mano).", _b3),
    Regla("B4", "Datos modificados", "datos", f"{U['saltos']} o más montos con salto de escala, o PSI del puntaje ≥ {num(U['psi'][1], 2)}",
          "Se entrega la alternativa robusta si config la declara; si no, el titular, que corrige los saltos de escala contra el "
          "mes anterior (ESCALA, en CE143). Siempre se anota.", _b4),
    Regla("B5", "Freno del modelo (lo medido de m − 2)", "modelo", f"recall < {_u('recall')[1]} %, o el respaldo le gana al titular en ≥ 97,5 % de los remuestreos pareados",
          "Se entrega el retador si ese mes pasó las dos condiciones; si no, el titular. Veredicto: Revisar la receta.", _b5, True),
    Regla("S1", "Lista repetida", "datos", f"{_u('repetida')[0]} a {_u('repetida')[1]} % normal; rojo bajo {_u('repetida')[2]} %",
          "Control de cordura: si cae a casi cero, cambiaron los ids.", _s1),
    Regla("S2", "Semilla contra ensamble", "modelo", f"verde desde {_u('semilla')[0]} %; rojo bajo {_u('semilla')[1]} %",
          "Si baja, el titular está inestable: más semillas.", _s2),
    Regla("S3", "Recall de la lista (m − 2)", "modelo", f"verde desde {_u('recall')[0]} %; rojo bajo {_u('recall')[1]} %",
          f"Bajo {_u('recall')[1]} % dispara el freno B5.", _s3, True),
    Regla("S4", "Chico contra grande", "modelo",
          f"verde hasta {_u('chico_grande')[0]} puntos bajo el mínimo ya visto; rojo desde {_u('chico_grande')[1]}", "Si baja, el retador ve otra cosa que el titular: mirar el mes.", _s4),
    Regla("D1", "Variables rotas", "datos", "amarillo si hay más rotas que el máximo del estado", "Nada: el modelo las rellena con el mes anterior. Se anota.", _d1),
)
SIGUIENTE = (
    Regla("C1", "El retador pasa a titular (mes siguiente)", "", f"banda pareada media > {U['c1']['errores']} errores estándar, ≥ {int(100 * U['c1']['a_favor'])} % de meses a favor, "
          f"remuestreo ≥ {num(U['c1']['remuestreo'], 3)}, últimos {U['c1']['ultimos']} con media > 0 y {U['c1']['ultimos_a_favor']} a favor; al menos {U['c1']['meses']} meses medidos",
          "Si pasa, el retador es el titular del mes siguiente: lo decide el grupo y el train.py se cambia fuera de clase, nunca durante una.", _c1, True),
    Regla("C2", "Corte (mes siguiente)", "", f"fijo; informa si otro valor de la grilla le ganó al vigente {U['c2']['ultimos']} meses seguidos y la suma supera {num(U['c2']['suma'] / M, 0)} M",
          "Sólo informa: el corte vigente no se mueve en el aula. Un mes no elige corte.", _c2, True),
    Regla("C3", "Semillas (mes siguiente)", "", f"lista del titular pasado el minuto {U['minuto'][0]}",
          "Sólo avisa: el mes siguiente va con las mismas semillas.", _c3),
)
B6 = Regla("B6", "Nada disparó", "", "—", "Titular con el corte vigente.", None)


def _fila(r, m):
    return dict(id=r.id, nombre=r.nombre, semaforo=r.semaforo, valor=m["valor"], umbral=r.umbral, estado=m["estado"], accion=r.accion + (f" {m['nota'][0].upper()}{m['nota'][1:]}." if m["nota"] and r.id != "C2" else ""),
                disparo=m["disparo"], usa_verdad=r.usa_verdad, efecto=m["efecto"])


# ---------------------------------------------------------------- semáforos, entrega y veredicto

def semaforos(filas):
    out = {}
    for s in ("datos", "modelo", "reloj"):
        p = max((r for r in filas if r["semaforo"] == s), key=lambda r: PESO[r["estado"]])
        out[s] = dict(estado=p["estado"], texto=p["valor"] if p["estado"] in (AMARILLO, ROJO) else "")
    return out


def elegir_entrega(c, med):
    """La primera regla B que dispara manda; de sus opciones va la primera disponible, si no el titular. Devuelve (id, entrega, motivo)."""
    for r in REGLAS:
        m = med[r.id]
        if r.id in B and m["disparo"]:
            for e in m["entrega"] or (TITULAR,):
                if e in c.disp:
                    return r.id, e, f"{r.id} {r.nombre}: {m['valor']}; se entrega {e}"
            quien = m["entrega"][0] if m["entrega"] else TITULAR
            return r.id, TITULAR, f"{r.id} {r.nombre}: {m['valor']}; pedía {quien}, todavía no está: va el titular"
    return "B6", TITULAR, "B6: nada disparó, titular con el corte vigente"


def veredicto(c, por, sem):
    """3.4: Seguir / Vigilar / Revisar la receta. `por` son las reglas por id, `sem` los semáforos."""
    m2, m1 = c.de(-2), c.de(-1)
    dos_rojos = sem["datos"]["estado"] == ROJO and bool(m1) and ((m1.get("semaforos") or {}).get("datos") or {}).get("estado") == ROJO
    cayo = bool(m2 and m2.get("real") and m2.get("estrategia") in (m2.get("esperado") or {})
                and m2["real"]["ganancia"] < m2["esperado"][m2["estrategia"]]["bajo"])
    if por["B5"]["estado"] == ROJO or (dos_rojos and cayo):
        return dict(estado=ROJO, nombre="Revisar la receta", texto="Disparó el freno del modelo (B5): recall bajo o titular por debajo del respaldo." if por["B5"]["estado"] == ROJO
                    else "Dos meses seguidos con datos en rojo y la ganancia medida cayó por debajo del rango esperado.")
    vigilar = [t for t, mal in (("datos en rojo", sem["datos"]["estado"] == ROJO), (f"recall entre {_u('recall')[1]} y {_u('recall')[0]} %", por["S3"]["estado"] == AMARILLO),
                                ("semillas con poco acuerdo", por["S2"]["estado"] in (AMARILLO, ROJO)), ("chico lejos del grande", por["S4"]["estado"] in (AMARILLO, ROJO))) if mal]
    if vigilar:
        return dict(estado=AMARILLO, nombre="Vigilar", texto=f"Para mirar: {', '.join(vigilar)}. No alcanza para tocar la receta.")
    nota = " Todavía no hay medición de m − 2." if por["B5"]["estado"] == GRIS else ""
    return dict(estado=VERDE, nombre="Seguir", texto="Recall al día, titular por encima del respaldo y datos sin rojo." + nota)


def evaluar(dec_mes, historia, config):
    c = Ctx(dec_mes, historia, config or {}, medido_previo())
    med = {r.id: r.medir(c) for r in REGLAS + SIGUIENTE}
    id_regla, entrega, motivo = elegir_entrega(c, med)
    filas = [_fila(r, med[r.id]) for r in REGLAS] + [dict(_fila(B6, res("—", VERDE, id_regla == "B6")))] + [_fila(r, med[r.id]) for r in SIGUIENTE]
    sem = semaforos([f for f in filas if f["semaforo"]])
    mano = dec_mes.get("cambio_a_mano")
    return dict(reglas=filas, semaforos=sem, veredicto=veredicto(c, {f["id"]: f for f in filas}, sem),
                entrega=mano["usar"] if mano else entrega, recomendada=entrega, a_mano=bool(mano),
                regla_que_decidio=f"a mano (la regla decía {id_regla})" if mano else id_regla,
                motivo=f"elegida a mano: {mano['motivo']} (la regla decía: {motivo})" if mano else motivo,
                siguiente=dict(semillas=U["c3"]["semillas"] if med["C3"]["disparo"] else None, retador_titular=med["C1"]["disparo"],
                               corte_que_ganaria=med["C2"]["nota"] if med["C2"]["disparo"] else None),
                efectos=dict(no_medible=no_medible(c, med)))


CAMPOS = ("reglas", "semaforos", "veredicto", "regla_que_decidio", "recomendada", "siguiente")   # lo que se guarda en decisiones[mes]
