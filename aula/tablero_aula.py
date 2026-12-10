"""Tablero del aula (CEF Bank) con los datos reales de `decisiones`. Un solo HTML sin internet (CSS, JS y logo embebidos, SVG propio), con el estado de la pestaña en la URL
(#negocio, #estrategia, #detalles). No lleva ids de clientes ni probabilidades: sólo agregados.

    from tablero_aula import generar
    generar(decisiones, "tablero_202006.html", modo="ensayo")        # decisiones: dict {mes: dec} o ruta a decisiones.json
    (desde la terminal: python aula/aula.py tablero --estado DIR)

Tres pestañas:
- 01 Negocio: envíos y costo del mes, las 5 variables que más pesan en el titular (dec["importancia"]), el último mes
  medido (dec[m − 2]["real"]) y la historia de ganancia y AUC.
- 02 Indicadores & Estrategias: E1 titular (modelo), E2 mediano (retador), E3 modelo grande (grande), E4 lista del mes
  anterior (respaldo); las reglas de aula/reglas.py con su estado (dec["reglas"], dec["veredicto"]); los tiempos
  (dec["tiempos"], dec["grande"]); la comparación medida (dec["medido"], dec["curvas"]) y el costo contra E1.
- 03 Detalles: la tabla mes a mes, el controlador (dec["alertas"], aula/controlador.py), las variables con alerta
  (dec["calidad_vars"]) y la ficha del modelo.
Lo que falta se muestra como "sin dato", "pendiente" o "tapado". Con modo="ensayo" (a ciegas) se tapa todo lo
medido de CIEGO_DESDE en adelante.
"""
import json
import math
from datetime import datetime
from pathlib import Path

GANANCIA, COSTO = 1_072_500, 27_500
CIEGO_DESDE = 202005   # en modo a ciegas la verdad de este mes (y la de los siguientes) no se muestra

from reglas import UMBRALES  # noqa: E402  (un solo diccionario de umbrales, con su porqué)
import reglas as R  # noqa: E402

# Lo que se escribe en m − 2 cuando llega m: en el mes m sólo se conoce lo medido hasta m − 2.
MEDIDO = ("real", "medido", "curvas", "pareado", "no_medible")
# Las cuatro estrategias del tablero y su nombre en decisiones[mes]["medido"].
CUATRO = (("E1", "modelo"), ("E2", "retador"), ("E3", "grande"), ("E4", "respaldo"))


def _limpio(o):
    if isinstance(o, dict):
        return {str(k): _limpio(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_limpio(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):   # escalares de numpy
        return _limpio(o.item())
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    return o


def enmascarar(dec, desde=CIEGO_DESDE):
    """Modo a ciegas: saca (no sólo oculta) todo lo medido de `desde` en adelante y lo derivado de eso."""
    sumar = lambda m, k: ((m // 100) * 12 + m % 100 - 1 + k) // 12 * 100 + ((m % 100 - 1 + k) % 12) + 1
    for m, d in dec.items():
        if int(m) >= desde:
            for campo in ("real", "medido", "curvas", "auc_baja1", "pareado"):
                d.pop(campo, None)
            d["tapado"] = True
        if sumar(int(m), -2) >= desde:   # lo que se estima o decide con la verdad de m - 2
            d["esperado"] = None
            verdad = {r.get("id") for r in d.get("reglas") or [] if r.get("usa_verdad")}
            if d.get("regla_que_decidio") in verdad:   # la que decidió miró lo medido: su nombre y su motivo lo dejan ver
                d["regla_que_decidio"] = "tapado"
                d["motivo"] = "Tapado en el ensayo: la regla que decidió depende de lo medido."
                d.pop("recomendada", None)
            if d.get("siguiente"):
                d["siguiente"] = {k: (None if k == "corte_que_ganaria" else v) for k, v in d["siguiente"].items()}
            for r in d.get("reglas") or []:
                if r.get("usa_verdad"):
                    r.update(valor="tapado en el ensayo", estado="gris", disparo=False)
            if d.get("semaforos") and d["semaforos"].get("modelo"):
                d["semaforos"]["modelo"] = dict(estado="gris", texto="tapado en el ensayo")
            d["veredicto"] = dict(estado="gris", nombre="Tapado", texto="Depende de lo medido, que en el ensayo está tapado.")
    return dec


def _sumar(m, k):
    return ((m // 100) * 12 + m % 100 - 1 + k) // 12 * 100 + ((m % 100 - 1 + k) % 12) + 1


def reglas_al_dia(dec):
    """C1 y C2 de cada mes, recalculadas con lo que se sabía en ese mes (lo medido hasta m − 2): así los meses viejos
    muestran lo medido con el mismo texto que los nuevos. Si un mes no se puede recalcular, queda lo guardado."""
    siguiente = {r.id: r for r in R.SIGUIENTE if r.id in ("C1", "C2")}
    previa = R.medido_previo()
    for m, d in dec.items():
        filas = [r for r in d.get("reglas") or [] if r.get("id") in siguiente]
        if not filas or "mes" not in d:
            continue
        tope = _sumar(int(m), -2)
        hist = {k: v if int(k) <= tope else {c: x for c, x in v.items() if c not in MEDIDO}
                for k, v in dec.items() if int(k) <= int(m)}
        try:   # es sólo el texto del tablero: un mes raro no tiene que dejar al tablero sin generar
            nuevas = {i: siguiente[i].medir(R.Ctx(d, hist, {}, previa)) for i in siguiente}
        except Exception:
            continue
        for r in filas:   # la fila entera, con el texto de hoy: lo guardado en un mes viejo puede tener otra redacción
            r.update(R._fila(siguiente[r["id"]], nuevas[r["id"]]))
    return dec


def quien_gano(dec, previa):
    """En cada mes, la ganancia al corte de las cuatro estrategias en los meses ya medidos (hasta m − 2), incluidos los
    previos al estado (reglas.medido_previo)."""
    medidos = []
    for m, d in sorted({**previa, **dec}.items(), key=lambda kv: int(kv[0])):
        med = d.get("medido") or {}
        g = {e: (med.get(clave) or {}).get("lista") for e, clave in CUATRO}
        if any(v is not None for v in g.values()):
            medidos.append(dict(mes=int(m), entregada=d.get("estrategia"), **g))
    for m, d in dec.items():
        d["quien_gano"] = [f for f in medidos if f["mes"] <= _sumar(int(m), -2)]
    return dec


def generar(decisiones, destino, modo=None):
    """Escribe el tablero en `destino` y devuelve la ruta."""
    if isinstance(decisiones, (str, Path)):
        decisiones = json.loads(Path(decisiones).read_text(encoding="utf-8"))
    dec = json.loads(json.dumps(_limpio({str(m): d for m, d in decisiones.items()})))
    dec = dict(sorted(dec.items(), key=lambda kv: int(kv[0])))
    ultimo = list(dec)[-1]
    modo = modo or dec[ultimo].get("modo") or "simulacion"
    dec = reglas_al_dia(dec)
    if modo == "ensayo":
        dec = enmascarar(dec)
    dec = quien_gano(dec, R.medido_previo())   # después de tapar: en modo a ciegas no muestra lo medido tapado
    # aula.py escribe tablero.html y lo copia a tablero_<mes>.html: el archivo que se entrega lleva el nombre del mes
    archivo = f"tablero_{ultimo}.html" if Path(destino).name == "tablero.html" else Path(destino).name
    datos = dict(decisiones=dec, ultimo=ultimo, modo=modo, umbrales=UMBRALES, ganancia=GANANCIA, costo=COSTO,
                 ciego_desde=CIEGO_DESDE, generado=datetime.now().strftime("%Y-%m-%d %H:%M"), archivo=archivo)
    js = json.dumps(_limpio(datos), ensure_ascii=False).replace("</", "<\\/")
    html = HTML.replace("__CSS__", CSS).replace("__LOGO__", LOGO).replace("__JS__", JS).replace("__DATOS__", js)
    Path(destino).write_text(html, encoding="utf-8")
    return Path(destino)


LOGO = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 150 40" height="32" role="img" aria-label="CEF Bank"><g fill="currentColor">
<path d="M20 3 L37 11 H3 Z"/><rect x="3" y="13" width="34" height="2.5" rx="1"/><rect x="6" y="18" width="4" height="13" rx="1"/>
<rect x="14" y="18" width="4" height="13" rx="1"/><rect x="22" y="18" width="4" height="13" rx="1"/><rect x="30" y="18" width="4" height="13" rx="1"/>
<rect x="2" y="33" width="36" height="3" rx="1"/><text x="48" y="27" font-family="Helvetica Neue, Arial, sans-serif" font-size="19" letter-spacing=".5"><tspan font-weight="700">CEF</tspan> Bank</text></g></svg>"""

CSS = r"""
:root{--bg:#fff;--card:#fff;--ink:#0a0a0a;--ink2:#555;--ink3:#999;--line:#0a0a0a22;--grid:#eee;
--c1:#0a0a0a;--c2:#5c5c5c;--c3:#8f8f8f;--c4:#b5b5b5;--mk:#e0262f;--ok:#1a8a3a;--warn:#c77700;--crit:#e0262f}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 "Helvetica Neue",Arial,sans-serif}
.wrap{max-width:1240px;margin:0 auto;padding:28px 32px 80px}
.top{display:grid;grid-template-columns:repeat(12,1fr);gap:20px;align-items:end;border-bottom:3px solid var(--ink);padding-bottom:14px}
.logo{grid-column:1/-1;display:flex;color:var(--ink)}.logo svg{display:block}
.ensayo{grid-column:1/-1;font-size:11px;letter-spacing:.14em;text-transform:uppercase;font-weight:700;color:var(--mk)}
h1{grid-column:span 8;font-size:46px;font-weight:700;letter-spacing:-.03em;margin:0;line-height:.95}h1 span{color:var(--mk)}
.mes{grid-column:10/span 3;justify-self:end;text-align:right}.mes small{display:block;font-size:10px;letter-spacing:.14em;text-transform:uppercase;font-weight:700;color:var(--ink2)}
select{font:700 20px inherit;border:0;background:transparent;color:var(--ink);padding:0;text-align:right}
.kpis{display:grid;grid-template-columns:repeat(12,1fr);gap:20px;padding:20px 0;border-bottom:1px solid var(--ink)}
.kpis>div{grid-column:span 4}.kpis .l{font-size:10px;letter-spacing:.14em;text-transform:uppercase;font-weight:700}
.kpis .v{font-size:48px;font-weight:700;letter-spacing:-.04em;line-height:1;margin:8px 0 6px;font-variant-numeric:tabular-nums}.kpis .d{font-size:12px;color:var(--ink2)}
nav{display:flex;gap:34px;padding:16px 0;border-bottom:1px solid var(--ink)}
nav button{background:none;border:0;padding:0;font:700 15px inherit;color:var(--ink3);cursor:pointer;letter-spacing:-.01em}
nav button b{font-size:11px;margin-right:6px}nav button.on{color:var(--ink)}nav button.on b{color:var(--mk)}
.row{display:grid;grid-template-columns:repeat(12,1fr);gap:20px 28px;padding:26px 0;border-bottom:1px solid var(--line)}
.lab{grid-column:span 3}.lab h2{font-size:20px;font-weight:700;letter-spacing:-.02em;margin:0 0 6px}.lab p{font-size:12.5px;color:var(--ink2);margin:0 0 6px;line-height:1.45}
.lab .num{font-size:11px;font-weight:700;color:var(--mk);letter-spacing:.1em}
.body{grid-column:4/span 9}.body2{grid-column:4/span 9;display:grid;grid-template-columns:1fr 1fr;gap:28px}
h3{font-size:10px;letter-spacing:.14em;text-transform:uppercase;font-weight:700;margin:0 0 4px}.sub{font-size:12px;color:var(--ink2);margin:0 0 10px}
#neg-medido{display:grid;grid-template-columns:repeat(2,1fr);gap:22px 28px}
.met{border-top:1px solid var(--ink);padding-top:8px}.met-l{font-size:10px;letter-spacing:.14em;text-transform:uppercase;font-weight:700}
.met-v{font-size:30px;font-weight:700;letter-spacing:-.03em;margin:4px 0 2px}.met[data-tip]{cursor:help}.met[data-tip]:hover .met-v,.met[data-tip]:focus .met-v{color:var(--mk)}
.info{display:inline-grid;place-items:center;width:13px;height:13px;margin-left:6px;border:1px solid var(--ink3);border-radius:99px;font:700 9px/1 Georgia,serif;letter-spacing:0;text-transform:none;color:var(--ink3);vertical-align:1px}
.big{font-size:64px;font-weight:700;letter-spacing:-.04em;line-height:1}
.mini{display:grid;gap:8px;margin-top:16px}.mini div{border-top:1px solid var(--line);padding-top:6px;display:flex;justify-content:space-between;gap:10px}
.mini b{order:2}.mini span{font-size:12px;color:var(--ink2)}
.est-cards{display:grid;grid-template-columns:repeat(4,1fr);gap:22px}
.est-card{border-top:3px solid var(--ink);padding-top:10px}.est-card .id{display:flex;align-items:center;gap:6px;font-size:12px;font-weight:700}
.est-card h4{font-size:20px;letter-spacing:-.02em;margin:6px 0 0;line-height:1.1}.est-card .mod{font-size:11px;color:var(--ink3);margin:2px 0 8px}
.est-card p{font-size:12.5px;color:var(--ink2);margin:0 0 10px;line-height:1.45}.est-card .dato{font-size:12px;color:var(--ink2);border-top:1px solid var(--line);padding-top:6px}
.est-card .dato b{color:var(--ink);font-size:15px}.badge{margin-left:auto;font-size:9px;letter-spacing:.12em;text-transform:uppercase;background:var(--mk);color:#fff;padding:2px 6px}
.aviso{margin:12px 0 0;font-size:12.5px;border-left:3px solid var(--warn);padding:4px 10px}
.big-n{font-size:40px;font-weight:700;letter-spacing:-.03em;color:var(--ink);margin:4px 0}
.tbl{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:13px}
.tbl th,.tbl td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
.tbl th{text-transform:uppercase;font-size:10px;letter-spacing:.1em;color:var(--ink);font-weight:700}
.tbl .izq{text-align:left}.tbl .ancho{white-space:normal}
.tbl td.pend{color:var(--ink3);font-style:italic}
.tbl tr.sel td{background:color-mix(in srgb,var(--mk) 6%,transparent)}
#det-tabla .tbl th,#det-tabla .tbl td{padding:8px 10px}
.st{display:inline-flex;align-items:center;gap:6px;font-size:12px;font-weight:600;white-space:nowrap}
.st::before{content:"";width:8px;height:8px;border-radius:99px;background:currentColor}
.st-ok{color:var(--ok)}.st-w{color:var(--warn)}.st-x{color:var(--crit)}.st-g{color:var(--ink3)}
.tip{position:fixed;pointer-events:none;background:var(--card);color:var(--ink);border:1px solid var(--ink);
 padding:7px 10px;font-size:12px;box-shadow:0 6px 18px rgba(0,0,0,.14);display:none;z-index:50;font-variant-numeric:tabular-nums;max-width:300px}
.tip b{display:block;margin-bottom:1px}
.lg{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:12px;color:var(--ink2);margin:0 0 6px}
.lg span{display:inline-flex;align-items:center;gap:6px}
.vacio{color:var(--ink3);font-size:13px;padding:24px 0;text-align:center}
.chart svg{display:block;width:100%;height:auto;overflow:visible}
.chart .lg svg,.est-card svg,.tbl svg{display:inline;width:26px;height:10px}
.chart svg text{fill:var(--ink2);font-size:11px;font-variant-numeric:tabular-nums}
.selcmp{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin:0 0 12px;font-size:12px;color:var(--ink2)}
.selcmp button{border:1px solid var(--ink);background:none;color:var(--ink);font:600 12px inherit;padding:5px 10px;cursor:pointer}
.selcmp button.on{background:var(--ink);color:var(--bg)}
.ficha{display:grid;grid-template-columns:110px 1fr;gap:6px 14px;margin:0;font-size:13px}.ficha dt{font-weight:700}.ficha dd{margin:0}
.pie{margin-top:22px;font-size:11px;color:var(--ink3)}
@media(max-width:900px){.wrap{padding:20px 16px 60px}.top>*,.kpis>div,.lab,.body,.body2{grid-column:1/-1!important}.body2,#neg-medido,.est-cards{grid-template-columns:1fr}h1{font-size:34px}
 .tbl{display:block;overflow-x:auto}}
"""

HTML = r"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dashboard Modelos · CEF Bank</title>
<style>__CSS__</style></head><body><div class="wrap">
<div class="top"><div class="logo">__LOGO__</div><div class="ensayo" id="ensayo" hidden></div><h1>Churn<br>mes a mes<span>.</span></h1><label class="mes"><small>Mes</small><select id="mes" aria-label="Mes"></select></label></div>
<div class="kpis">
 <div><div class="l">Envíos</div><div class="v" id="kpi-envios"></div><div class="d" id="kpi-envios-sub"></div></div>
 <div><div class="l">Ganancia</div><div class="v" id="kpi-gan"></div><div class="d" id="kpi-gan-sub"></div></div>
 <div><div class="l">Mes medido</div><div class="v" id="kpi-medido"></div><div class="d" id="kpi-medido-sub"></div></div>
</div>
<nav role="tablist"><button data-tab="negocio" role="tab"><b>01</b>Negocio</button><button data-tab="estrategia" role="tab"><b>02</b>Indicadores &amp; Estrategias</button><button data-tab="detalles" role="tab"><b>03</b>Detalles</button></nav>

<section data-panel="negocio">
 <div class="row"><div class="lab"><div class="num">01.1</div><h2>Mes actual</h2><p data-m="sel"></p></div>
  <div class="body" style="display:grid;grid-template-columns:4fr 5fr;gap:28px"><div id="neg-estimulados"></div><div><h3>Las 5 variables que más pesan</h3><p class="sub">Parte de la ganancia de los árboles del titular</p><div class="chart" id="neg-top5"></div></div></div></div>
 <div class="row"><div class="lab"><div class="num">01.2</div><h2>Último mes medido</h2><p data-m="med"></p><p>Los resultados de un mes se conocen dos meses después.</p></div><div class="body" id="neg-medido"></div></div>
 <div class="row"><div class="lab"><div class="num">01.3</div><h2>Histórico</h2><p>Lo que ya tiene resultado</p></div>
  <div class="body2"><div><h3>Ganancia · millones</h3><p class="sub">De la lista entregada</p><div class="chart" id="hist-gan"></div></div><div><h3>AUC</h3><p class="sub">Qué tan bien ordena a los que se van (1 = perfecto)</p><div class="chart" id="hist-auc"></div></div></div></div>
</section>

<section data-panel="estrategia" hidden>
 <div class="row"><div class="lab"><div class="num">02.1</div><h2>Estrategias</h2><p>Cuatro formas de armar la lista. Se entrega la marcada; las otras corren al lado para comparar o para salir de respaldo.</p></div>
  <div class="body"><div class="est-cards" id="est-cards"></div><h3 style="margin-top:22px">Cuándo se entrega cada una</h3><div id="est-reglas"></div></div></div>
 <div class="row"><div class="lab"><div class="num">02.2</div><h2>Indicadores</h2><p id="ind-resumen"></p></div><div class="body" id="ind-alertas"></div></div>
 <div class="row"><div class="lab"><div class="num">02.3</div><h2>Tiempo de ejecución</h2><p>Minutos desde que se libera el archivo. Al minuto 13, si no hay lista, sale sola la de E4.</p></div>
  <div class="body2"><div class="chart" id="ind-tiempos"></div><div id="ind-tiempos-det"></div></div></div>
 <div class="row"><div class="lab"><div class="num">02.4</div><h2>Comparación</h2><p id="est-cmp-txt"></p></div>
  <div class="body2"><div><h3>Ganancia por mes · millones</h3><div class="chart" id="est-evol"></div></div><div><h3>AUC por mes</h3><div class="chart" id="est-auc"></div></div>
   <div style="grid-column:1/-1"><h3>Curva de ganancia · <span data-m="med"></span></h3><p class="sub">Ganancia en millones según a cuántos clientes se estimula</p><div class="chart" id="est-curva"></div></div></div></div>
 <div class="row"><div class="lab"><div class="num">02.5</div><h2 id="est-costo-titulo">Costo de no reentrenar</h2><p id="est-costo-txt"></p><div class="big-n" id="est-costo-num"></div></div>
  <div class="body chart" id="est-costo"></div></div>
</section>

<section data-panel="detalles" hidden>
 <div class="row"><div class="lab" style="grid-column:1/-1"><div class="num">03.1</div><h2>Mes a mes</h2><p>Toda la historia</p></div><div id="det-tabla" style="grid-column:1/-1"></div></div>
 <div class="row"><div class="lab"><div class="num">03.2</div><h2>Controlador</h2><p data-m="sel"></p><p>Los chequeos del archivo que llegó, antes de las variables (alertas/alertas_&lt;mes&gt;.json). Sólo avisan.</p></div><div class="body" id="det-control"></div></div>
 <div class="row"><div class="lab"><div class="num">03.3</div><h2>Datos y modelo</h2><p data-m="sel"></p></div>
  <div class="body2"><div><h3>Variables con alerta</h3><div id="det-calidad"></div></div><div><h3>Ficha del modelo</h3><div id="det-ficha"></div></div></div></div>
</section>
<p class="pie" id="pie"></p>
</div><script>const DATOS = __DATOS__;</script><script>__JS__</script></body></html>"""

JS = r"""(function () {
'use strict';
// ---------- adaptador: todo sale de DATOS.decisiones (un mes por clave AAAAMM, como lo deja aula.py)
const D = DATOS.decisiones, MES = Object.keys(D).sort(), CLAVE = ['modelo', 'retador', 'grande', 'respaldo'];
const GA = DATOS.ganancia / 1e6, CO = DATOS.costo / 1e6;
const NOMBRES = ['enero','febrero','marzo','abril','mayo','junio','julio','agosto','septiembre','octubre','noviembre','diciembre'];
const DESC = {   // las variables en castellano de negocio (las demás van con su nombre)
  ctrx_quarter: 'Transacciones del trimestre', mpayroll: 'Sueldo acreditado', cpayroll_trx: 'Acreditaciones de sueldo',
  cliente_antiguedad: 'Antigüedad del cliente', cliente_edad: 'Edad del cliente', mcaja_ahorro: 'Saldo en caja de ahorro',
  mcuentas_saldo: 'Saldo total de las cuentas', mcuenta_corriente: 'Saldo en cuenta corriente', mpasivos_margen: 'Margen de los pasivos',
  mactivos_margen: 'Margen de los activos', mrentabilidad: 'Rentabilidad del cliente', mrentabilidad_annual: 'Rentabilidad anual',
  mcomisiones: 'Comisiones cobradas', mcomisiones_mantenimiento: 'Comisiones de mantenimiento', mcomisiones_otras: 'Otras comisiones',
  Visa_status: 'Estado de la tarjeta Visa', Master_status: 'Estado de la tarjeta Master', Visa_Finiciomora: 'Inicio de mora de la Visa',
  Visa_msaldototal: 'Saldo total de la Visa', Visa_msaldopesos: 'Saldo en pesos de la Visa', Visa_mpagospesos: 'Pagos en pesos de la Visa',
  Visa_mpagado: 'Pagado de la Visa', Visa_mpagominimo: 'Pago mínimo de la Visa', Visa_mlimitecompra: 'Límite de compra de la Visa',
  Visa_fechaalta: 'Antigüedad de la Visa', Visa_delinquency: 'Mora de la Visa', Master_delinquency: 'Mora de la Master',
  mtarjeta_visa_consumo: 'Consumo con la Visa', ctarjeta_visa_transacciones: 'Compras con la Visa', ctarjeta_visa: 'Tiene Visa',
  ctarjeta_debito_transacciones: 'Compras con débito', cdescubierto_preacordado: 'Tiene descubierto acordado',
  mprestamos_personales: 'Préstamos personales', cprestamos_personales: 'Cantidad de préstamos personales', cproductos: 'Cantidad de productos',
  chomebanking_transacciones: 'Operaciones en homebanking', cmobile_app_trx: 'Operaciones en la app', tmobile_app: 'Usa la app',
  mtransferencias_recibidas: 'Transferencias recibidas', mtransferencias_emitidas: 'Transferencias emitidas', mautoservicio: 'Uso de cajeros',
  catm_trx: 'Extracciones en cajeros', ccallcenter_transacciones: 'Llamadas al call center', internet: 'Usa homebanking', active_quarter: 'Activo en el trimestre',
  ccaja_seguridad: 'Caja de seguridad', mplazo_fijo_pesos: 'Plazo fijo en pesos', minversion1_pesos: 'Inversiones en pesos', cseguro_vida: 'Seguro de vida',
  parte_digital: 'Parte digital de las operaciones', tc_consumo: 'Consumo con tarjetas', tc_saldo: 'Saldo de tarjetas', tc_limite: 'Límite de tarjetas',
  tc_transacciones: 'Compras con tarjetas', tc_uso_limite: 'Uso del límite de tarjetas', tc_pagado: 'Pagado de tarjetas', tc_minimo: 'Pago mínimo de tarjetas',
  tc_pago_sobre_saldo: 'Pago sobre saldo de tarjetas', transacciones_total: 'Transacciones totales', prestamos_total: 'Préstamos totales',
  inversiones_total: 'Inversiones totales', saldo_por_producto: 'Saldo por producto', rentabilidad_por_producto: 'Rentabilidad por producto',
  antiguedad_sobre_edad: 'Antigüedad sobre edad', n_faltantes: 'Datos faltantes del cliente', n_apagadas1: 'Productos que se apagaron',
  n_apagadas2: 'Productos apagados en 2 meses', n_en_cero: 'Productos en cero', frac_bajaron1: 'Parte de lo que bajó en el mes', frac_bajaron2: 'Parte de lo que bajó en 2 meses'};
const EST = [
  {id: 'E1', nombre: 'Titular', col: '--c1', dash: '', mk: '--mk',
   desc: 'El modelo chico se vuelve a entrenar cada mes con los datos más nuevos.',
   regla: 'Se entrega siempre, salvo que una de las reglas diga otra cosa (B6: titular por defecto).'},
  {id: 'E2', nombre: 'Mediano', col: '--c2', dash: '6 4', mk: '--c2',
   desc: 'Reordena la lista del titular con la opinión del modelo grande. Corre en paralelo.',
   regla: 'Sólo a mano: si en 6 meses medidos o más le gana al titular en 3 de cada 4 (C1), el tablero avisa y se decide cambiar.'},
  {id: 'E3', nombre: 'Modelo grande', col: '--c3', dash: '12 4', mk: '--c3',
   desc: 'El modelo grande arma la lista por su cuenta, sin el chico. Corre en paralelo.',
   regla: 'Sólo a mano, como E2 (entregar --usar grande).'},
  {id: 'E4', nombre: 'Lista del mes anterior', col: '--c4', dash: '2 3', mk: '--c4',
   desc: 'Repite el orden que armó el modelo el mes pasado sobre los clientes que siguen. Sale en segundos.',
   regla: 'Sale sola si el archivo llega con clientes de menos (B2) o si al minuto 13 todavía no hay lista (B3). No sirve si cambiaron los números de cliente.'},
];
const dec = i => D[MES[i]];
const real = i => i != null && i >= 0 && i < MES.length && dec(i).real ? dec(i).real : null;
const medido = (k, i) => (dec(i).medido || {})[CLAVE[k]] || null;
const N = i => (dec(i).corte || {}).n || dec(i).clientes;
const ENV = i => dec(i).envios || (dec(i).corte || {}).k;
const S = {sel: Math.max(0, MES.indexOf(DATOS.ultimo)), cmp: 3};
const med = () => { for (let i = S.sel - 2; i >= 0; i--) if (real(i)) return i; return null; };   // el último mes con resultado (en el ensayo, el último sin tapar)
const GAN = i => real(i) ? real(i).ganancia / 1e6 : null;
const ACI = i => real(i) ? real(i).aciertos : null, POS = i => real(i) ? real(i).positivos : null;
const techo = i => real(i) && real(i).techo ? real(i).techo / 1e6 : null, recall = i => real(i) ? real(i).recall : null;
const AUC = i => { const m = (dec(i).medido || {})[dec(i).estrategia === 'alternativa' ? 'modelo' : dec(i).estrategia] || medido(0, i); return m ? m.auc : null; };
const gan = (k, i) => { const m = medido(k, i); return m && m.lista != null ? m.lista / 1e6 : null; };
const auc = (k, i) => { const m = medido(k, i); return m && m.auc != null ? m.auc : null; };
const hay = k => MES.some((m, i) => gan(k, i) != null);
const GRANDE_EXP = MES.map(m => ((D[m].entrenamiento || {}).grande || {}).experimento).filter(Boolean).pop() || null;
const entregada = i => Math.max(0, CLAVE.indexOf(dec(i).estrategia === 'alternativa' ? 'modelo' : dec(i).estrategia));
const experimento = (e, i) => ((dec(i).entrenamiento || {})[e] || {}).experimento;
const corto_exp = s => s ? String(s).split('/').pop() : null;
function curva(i, k) {   // la curva medida de m − 2: ganancia acumulada (M) según cuántos se estimulan, interpolada
  const c = (dec(i).curvas || {})[CLAVE[k]]; if (!c || !c.x || !c.x.length) return null;
  return x => { const X = c.x, G = c.g; if (x <= X[0]) return G[0] / 1e6; let j = 1; while (j < X.length && X[j] < x) j++;
    if (j >= X.length) return G[G.length - 1] / 1e6; const t = (x - X[j - 1]) / (X[j] - X[j - 1]); return (G[j - 1] + t * (G[j] - G[j - 1])) / 1e6; };
}

const $ = id => document.getElementById(id);
const nf = (v, d = 1) => v == null || isNaN(v) ? '—' : v.toLocaleString('es-AR', {minimumFractionDigits: d, maximumFractionDigits: d});
const ent = v => v == null ? '—' : Math.round(v).toLocaleString('es-AR');
const pc = (v, d = 0) => v == null ? '—' : nf(100 * v, d) + ' %';
const sg = (v, d = 1) => v == null ? '—' : (v > 0 ? '+' : '') + nf(v, d);
const esc = s => String(s == null ? '' : s).replace(/&/g,'&amp;').replace(/"/g,'&quot;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
const nombre = m => NOMBRES[+String(m).slice(4) - 1] + ' ' + String(m).slice(0, 4);
const corto = m => NOMBRES[+String(m).slice(4) - 1].slice(0, 3) + ' ' + String(m).slice(0, 4);
const cap = s => s[0].toUpperCase() + s.slice(1);
function sumar(m, k) { let a = +String(m).slice(0, 4), mm = +String(m).slice(4) + k; while (mm > 12) { mm -= 12; a++; } while (mm < 1) { mm += 12; a--; } return a + String(mm).padStart(2, '0'); }
const tapado = i => i >= 0 && i < MES.length && dec(i).tapado;

// ---------- tooltip
const tip = document.createElement('div'); tip.className = 'tip'; document.body.appendChild(tip);
function hook(r) {
  r.querySelectorAll('[data-tip]').forEach(e => {
    e.onpointermove = ev => { tip.innerHTML = e.dataset.tip; tip.style.display = 'block';
      const w = tip.offsetWidth; tip.style.left = (ev.clientX + 14 + w > innerWidth ? ev.clientX - w - 14 : ev.clientX + 14) + 'px';
      tip.style.top = (ev.clientY + 14) + 'px'; };
    e.onpointerleave = () => tip.style.display = 'none';
  });
}

// ---------- piezas
function lienzo(id, h) { const el = $(id); if (!el) return null; const W = el.clientWidth; return W ? {el, W, H: h} : null; }
function ejeY(W, H, m, lo, hi, paso, fmt) {
  const y = v => m.t + (H - m.t - m.b) * (1 - (v - lo) / (hi - lo)); let s = '';
  for (let t = lo; t <= hi + 1e-9; t += paso)
    s += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(t)}" y2="${y(t)}" stroke="var(--grid)"/><text x="${m.l - 8}" y="${y(t) + 4}" text-anchor="end">${fmt(t)}</text>`;
  return {y, s};
}
function rango(vals, paso, cero) {   // de dónde a dónde va el eje, en múltiplos de paso
  const v = vals.filter(x => x != null && isFinite(x)); if (!v.length) return [0, paso];
  let lo = Math.floor(Math.min(...v) / paso) * paso, hi = Math.ceil(Math.max(...v) / paso) * paso;
  if (cero) lo = Math.min(0, lo); if (hi <= lo) hi = lo + paso; return [lo, hi];
}
const pasoEt = n => n <= 6 ? 1 : n <= 10 ? 2 : 3;
const mlab = (j, n) => (n - 1 - j) % pasoEt(n) === 0;
const trazo = k => `stroke="var(${EST[k].col})" stroke-width="${k ? 2 : 2.4}"${EST[k].dash ? ` stroke-dasharray="${EST[k].dash}"` : ''}`;
const punto = (x, y, k, r = 3.6) => `<circle cx="${x}" cy="${y}" r="${r}" fill="var(${EST[k].mk})" stroke="var(--card)" stroke-width="1.6"/>`;
const muestra = k => `<svg width="26" height="10" viewBox="0 0 26 10"><line x1="0" x2="26" y1="5" y2="5" ${trazo(k)}/>${k === 0 ? '<circle cx="13" cy="5" r="3.4" fill="var(--mk)"/>' : ''}</svg>`;
const leyenda = es => `<div class="lg">${es.map(k => `<span>${muestra(k)}${EST[k].id} · ${EST[k].nombre}</span>`).join('')}</div>`;
const poner = (c, html) => { c.el.innerHTML = html; hook(c.el); };
const svg = (c, s, aria) => `<svg viewBox="0 0 ${c.W} ${c.H}" role="img" aria-label="${esc(aria)}">${s}</svg>`;
const vacio = (c, t) => poner(c, `<div class="vacio">${t}</div>`);
const hit = (x, y, w, h, t) => `<rect x="${x}" y="${y}" width="${Math.max(w, 1)}" height="${h}" fill="transparent" data-tip="${esc(t)}"/>`;
const tipMes = i => `<b>${cap(nombre(MES[i]))}</b>Ganancia ${nf(GAN(i))} M · AUC ${nf(AUC(i), 3)}<br>${ent(ACI(i))} retenidos de ${ent(POS(i))} bajas`;
const sinMedir = () => tapado(S.sel - 2) ? `${cap(nombre(MES[S.sel - 2]))} está tapado en el ensayo` : 'Todavía no hay meses medidos';

// Línea negra con área gris y marcadores rojos sobre los meses medidos; etiqueta máximo, mínimo y último.
function areaLinea(id, valor, {paso, cero, fmt, fmtEt, aria}) {
  const c = lienzo(id, 240); if (!c) return; const md = med();
  if (md == null) return vacio(c, sinMedir());
  const idx = []; for (let i = 0; i <= md; i++) if (valor(i) != null) idx.push(i);
  if (!idx.length) return vacio(c, sinMedir());
  const [lo, hi] = rango(idx.map(valor), paso, cero), n = idx.length, m = {l: 44, r: 20, t: 20, b: 24};
  const dx = (c.W - m.l - m.r) / Math.max(n - 1, 1), X = j => m.l + j * dx, f = ejeY(c.W, c.H, m, lo, hi, paso, fmt);
  const pts = idx.map((i, j) => X(j) + ',' + f.y(valor(i))).join(' ');
  let s = f.s + `<polygon points="${X(0)},${f.y(lo)} ${pts} ${X(n - 1)},${f.y(lo)}" fill="var(--c1)" opacity=".07"/><polyline points="${pts}" fill="none" ${trazo(0)}/>`;
  const jmx = idx.reduce((a, i, j) => valor(i) > valor(idx[a]) ? j : a, 0), jmn = idx.reduce((a, i, j) => valor(i) < valor(idx[a]) ? j : a, 0);
  idx.forEach((i, j) => { s += punto(X(j), f.y(valor(i)), 0, j === n - 1 ? 5 : 3.6) + hit(X(j) - dx / 2, m.t, dx, c.H - m.t - m.b, tipMes(i));
    if (mlab(j, n)) s += `<text x="${X(j)}" y="${c.H - m.b + 15}" text-anchor="middle">${corto(MES[i])}</text>`;
    if ([jmx, jmn, n - 1].includes(j)) s += `<text x="${X(j)}" y="${f.y(valor(i)) + (j === jmn && j !== n - 1 ? 17 : -10)}" text-anchor="middle" style="fill:var(--ink);font-weight:700">${fmtEt(valor(i))}</text>`; });
  poner(c, svg(c, s, aria));
}

// Primer mes medido con todas las estrategias que existen en el estado (E2 y E3 nacen con el grande)
const presentes = () => [0, 1, 2, 3].filter(hay);
function desde() { const ks = presentes(), md = med(); if (md == null) return null;
  for (let i = 0; i <= md; i++) if (ks.every(k => gan(k, i) != null)) return i; return null; }

// Líneas por estrategia (desde que existen todas), con etiquetas al final que no se pisan.
function lineasEst(id, valor, {paso, cero, fmt, fmtEt, aria, h = 250}) {
  const c = lienzo(id, h); if (!c) return; const md = med(), d0 = desde();
  if (md == null || d0 == null) return vacio(c, md == null ? sinMedir() : 'Todavía no hay un mes medido con todas las estrategias');
  const ks = presentes(), idx = []; for (let i = d0; i <= md; i++) idx.push(i); const n = idx.length;
  const [lo, hi] = rango(idx.flatMap(i => ks.map(k => valor(k, i))), paso, cero);
  const m = {l: 44, r: 70, t: 10, b: 24}, dx = (c.W - m.l - m.r) / Math.max(n - 1, 1), X = j => m.l + j * dx, f = ejeY(c.W, c.H, m, lo, hi, paso, fmt); let s = f.s;
  ks.slice().reverse().forEach(k => { const p = idx.map((i, j) => valor(k, i) == null ? null : X(j) + ',' + f.y(valor(k, i))).filter(Boolean);
    s += `<polyline points="${p.join(' ')}" fill="none" ${trazo(k)}/>`;
    idx.forEach((i, j) => { if (valor(k, i) != null) s += punto(X(j), f.y(valor(k, i)), k, k ? 3 : 3.8); }); });
  const fin = ks.filter(k => valor(k, md) != null).map(k => [f.y(valor(k, md)), k]).sort((a, b) => a[0] - b[0]);
  for (let j = 1; j < fin.length; j++) if (fin[j][0] - fin[j - 1][0] < 13) fin[j][0] = fin[j - 1][0] + 13;
  fin.forEach(([y, k]) => s += `<text x="${X(n - 1) + 9}" y="${y + 4}" style="fill:var(--ink);font-weight:${k ? 500 : 700}">${EST[k].id} ${fmtEt(valor(k, md))}</text>`);
  idx.forEach((i, j) => { if (mlab(j, n)) s += `<text x="${X(j)}" y="${c.H - m.b + 15}" text-anchor="middle">${corto(MES[i])}</text>`;
    s += hit(X(j) - dx / 2, m.t, dx, c.H - m.t - m.b, `<b>${cap(nombre(MES[i]))}</b>` + ks.map(k => `${EST[k].id} ${EST[k].nombre}: ${fmtEt(valor(k, i))}`).join('<br>')); });
  poner(c, leyenda(ks) + svg(c, s, aria));
}

// ---------- Negocio
function gTop5() {
  const c = lienzo('neg-top5', 196); if (!c) return;
  const top = (dec(S.sel).importancia || []).slice(0, 5);
  if (!top.length) return vacio(c, 'Sin importancia guardada para este mes');
  const fila = (c.H - 8) / 5, max = Math.max(...top.map(x => x.pct)) * 1.1, m = {l: 4, r: 46}, X = v => (c.W - m.l - m.r) * v / max; let s = '';
  top.forEach(({variable: v, pct: g}, i) => { const y = 4 + i * fila, d = DESC[v] || v;
    s += `<text x="${m.l}" y="${y + 13}" style="fill:var(--ink);font-weight:600">${esc(d)}</text><line x1="${m.l}" x2="${m.l + X(g)}" y1="${y + 24}" y2="${y + 24}" stroke="var(--c1)" stroke-width="2"/>` +
      `<circle cx="${m.l + X(g)}" cy="${y + 24}" r="5" fill="var(--mk)"/><text x="${c.W - 4}" y="${y + 28}" text-anchor="end" style="fill:var(--ink)">${nf(g, 1)} %</text>` +
      hit(0, y, c.W, fila, `<b>${esc(d)}</b><code>${esc(v)}</code><br>${nf(g, 1)} % de la ganancia de los árboles (con su historia: lags, rangos, interanuales)`); });
  poner(c, svg(c, s, 'Las 5 variables más importantes del titular'));
}
function bNegocio() {
  const i = S.sel, md = med(), est = $('neg-estimulados');
  if (est) est.innerHTML = `<div class="met-v big">${ent(ENV(i))}</div><div class="met-l">clientes estimulados en ${nombre(MES[i])}</div>` +
    `<div class="mini"><div><b>${pc(ENV(i) / N(i), 1)}</b><span>de la cartera (${ent(N(i))} clientes)</span></div><div><b>${nf(ENV(i) * CO, 1)} M</b><span>costo de la campaña</span></div>` +
    `<div><b>${ent(Math.ceil(ENV(i) / (GA / CO)))}</b><span>retenidos para cubrir el costo</span></div></div>`;
  const el = $('neg-medido'); if (!el) return;
  if (md == null) { el.innerHTML = `<div class="vacio">${sinMedir()}</div>`; return; }
  const r = real(md), mets = [
    [nf(GAN(md), 1) + ' M', 'Ganancia', techo(md) ? `${pc(GAN(md) / techo(md))} de lo máximo posible: ${nf(techo(md), 0)} M, si se estimulaba sólo a los que se iban` : 'de la lista entregada'],
    [nf(r.envios * CO, 1) + ' M', 'Costo de la campaña', `${ent(r.envios)} estímulos de 27.500`],
    [ent(ACI(md)), 'Retenidos', `clientes que se iban y recibieron el estímulo: ${pc(recall(md))} de las bajas`],
    [ent(POS(md)), 'Bajas totales', `clientes de ${nombre(MES[md])} que se fueron dos meses después; ${ent(POS(md) - ACI(md))} sin recibir el estímulo`],
  ];
  el.innerHTML = mets.map(([v, l, d]) => `<div class="met" tabindex="0" data-tip="${esc(`<b>${l}</b>${cap(d)}`)}"><div class="met-l">${l}<span class="info" aria-hidden="true">i</span></div><div class="met-v">${v}</div></div>`).join('');
  hook(el);
}

// ---------- Estrategias
function bEstrategias() {
  const el = $('est-cards'), md = med(), i = S.sel, d0 = desde(), ent_ = entregada(i);
  const mods = [corto_exp(experimento('modelo', i)) ? `modelo chico ${corto_exp(experimento('modelo', i))}` : 'modelo chico',
    corto_exp(experimento('grande', i) || GRANDE_EXP) ? `${corto_exp(experimento('grande', i) || GRANDE_EXP)}, mezcla con el chico` : 'mezcla con el modelo grande',
    corto_exp(experimento('grande', i) || GRANDE_EXP) ? `${corto_exp(experimento('grande', i) || GRANDE_EXP)} solo, árboles grandes` : 'el modelo grande solo',
    'respaldo, sin entrenar'];
  const prom = k => { if (md == null || d0 == null) return null; const v = []; for (let j = d0; j <= md; j++) if (gan(k, j) != null) v.push(gan(k, j)); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
  if (el) el.innerHTML = EST.map((e, k) => `<div class="est-card"><div class="id">${muestra(k)} ${e.id}${k === ent_ ? '<span class="badge">se entrega</span>' : ''}</div><h4>${e.nombre}</h4><div class="mod">${esc(mods[k])}</div><p>${e.desc}</p>` +
    `<div class="dato">${prom(k) == null ? (hay(k) ? 'sin meses medidos' : 'todavía no corrió en este estado') : `<b>${nf(prom(k), 1)} M</b> por mes desde ${nombre(MES[d0])}`}</div></div>`).join('');
  const r = $('est-reglas'), av = dec(i).aviso_entrega;
  if (r) r.innerHTML = `<table class="tbl"><tr><th class="izq">Estrategia</th><th class="izq">Cuándo se entrega</th></tr>` +
    EST.map((e, k) => `<tr><td class="izq">${muestra(k)} <b>${e.id}</b> ${e.nombre}</td><td class="izq ancho">${esc(e.regla)}</td></tr>`).join('') + '</table>' +
    (av ? `<p class="aviso">${esc(av)}</p>` : '');
  const t = $('est-cmp-txt');
  if (t) t.textContent = d0 == null ? 'Todavía no hay un mes medido con todas las estrategias.' : `Desde ${nombre(MES[d0])}, el primer mes medido con todas las estrategias que corrieron en este estado.`;
}

function gCurva() {
  const c = lienzo('est-curva', 270); if (!c) return; const md = med();
  if (md == null) return vacio(c, sinMedir());
  const es = [0, 1, 2, 3].filter(k => curva(md, k)), gs = es.map(k => curva(md, k)), K0 = 1500, K1 = 8500, v = [];
  if (!es.length) return vacio(c, 'Sin curvas guardadas para este mes');
  for (let k = K0; k <= K1; k += 250) gs.forEach(g => v.push(g(k)));
  const [lo, hi0] = rango(v, 25, false), hi = hi0 + 25;
  const m = {l: 44, r: 10, t: 12, b: 30}, X = k => m.l + (c.W - m.l - m.r) * (k - K0) / (K1 - K0), f = ejeY(c.W, c.H, m, lo, hi, 25, x => nf(x, 0));
  const path = g => { const p = []; for (let k = K0; k <= K1; k += 50) p.push(X(k) + ',' + f.y(g(k))); return p.join(' '); };
  let s = f.s; es.slice().reverse().forEach((k, q) => s += `<polyline points="${path(gs[es.length - 1 - q])}" fill="none" ${trazo(k)}/>`);
  const r = real(md), k0 = r.envios, xc = X(Math.min(Math.max(k0, K0), K1)), g0 = gs[es.indexOf(entregada(md))] || gs[0];
  s += `<line x1="${xc}" x2="${xc}" y1="${m.t}" y2="${c.H - m.b}" stroke="var(--ink)" stroke-dasharray="3 3"/>` + punto(xc, f.y(g0(k0)), 0, 5) +
    `<text x="${xc + 6}" y="${m.t + 10}" style="fill:var(--ink)">entregado ${ent(k0)}</text>`;
  [2000, 4000, 6000, 8000].forEach(k => s += `<text x="${X(k)}" y="${c.H - m.b + 15}" text-anchor="middle">${k.toLocaleString('es-AR')}</text>`);
  s += `<text x="${(c.W + m.l) / 2}" y="${c.H - 1}" text-anchor="middle">clientes estimulados</text>`;
  for (let k = K0; k < K1; k += 100) s += hit(X(k), m.t, X(k + 100) - X(k), c.H - m.t - m.b, `<b>${(k + 100).toLocaleString('es-AR')} estimulados</b>` + es.map((e, q) => `${EST[e].id} ${EST[e].nombre}: ${nf(gs[q](k + 100))} M`).join('<br>'));
  poner(c, leyenda(es) + svg(c, s, `Curva de ganancia de ${nombre(MES[md])}`));
}

// Diferencia de E1 contra la estrategia elegida: lo que se pierde por mes si se entregaba la otra
function gCosto() {
  const c = lienzo('est-costo', 230), k = S.cmp, md = med(), e = EST[k];
  const tit = $('est-costo-titulo'), txt = $('est-costo-txt'), num = $('est-costo-num');
  if (tit) tit.textContent = k === 3 ? 'Costo de no reentrenar' : `Diferencia con ${e.id} · ${e.nombre}`;
  if (txt) txt.textContent = k === 3 ? 'Lo que se pierde si en lugar de reentrenar se manda la lista del mes anterior (E4). Mide cuánto vale correr el modelo en los 15 minutos.'
    : `Lo que se pierde por mes si se entregaba ${e.id} en lugar de E1. Si es negativo, ${e.id} habría ganado más.`;
  if (!c) return;
  const idx = []; if (md != null) for (let i = 0; i <= md; i++) if (gan(0, i) != null && gan(k, i) != null) idx.push(i);
  const sel = `<div class="selcmp" role="group" aria-label="Estrategia a comparar">Comparar E1 (titular) contra ${[1, 2, 3].map(q => `<button type="button" data-k="${q}" class="${q === k ? 'on' : ''}">${EST[q].id} · ${EST[q].nombre}</button>`).join('')}</div>`;
  const conectar = () => c.el.querySelectorAll('.selcmp button').forEach(b => b.onclick = () => { S.cmp = +b.dataset.k; gCosto(); });
  if (!idx.length) { c.el.innerHTML = sel + `<div class="vacio">${md == null ? sinMedir() : 'Todavía no hay meses medidos para comparar'}</div>`; conectar(); if (num) num.textContent = '—'; return; }
  const n = idx.length, d = i => gan(0, i) - gan(k, i), vs = idx.map(d), prom = vs.reduce((a, b) => a + b, 0) / n;
  if (num) num.textContent = nf(prom, 1) + ' M por mes';
  const [lo0, hi0] = rango(vs, 10, true), lo = lo0, hi = Math.max(10, hi0), st = (hi - lo) > 60 ? 25 : (hi - lo) > 20 ? 10 : 5;
  const m = {l: 44, r: 20, t: 18, b: 24}, dx = (c.W - m.l - m.r) / Math.max(n - 1, 1), X = j => m.l + j * dx, f = ejeY(c.W, c.H, m, lo, hi, st, v => nf(v, 0));
  let s = f.s + `<rect x="${m.l}" y="${f.y(Math.max(...vs))}" width="${c.W - m.l - m.r}" height="${Math.max(1, f.y(Math.min(...vs)) - f.y(Math.max(...vs)))}" fill="var(--c1)" opacity=".05"/>` +
    `<line x1="${m.l}" x2="${c.W - m.r}" y1="${f.y(0)}" y2="${f.y(0)}" stroke="var(--ink)"/>` +
    `<line x1="${m.l}" x2="${c.W - m.r}" y1="${f.y(prom)}" y2="${f.y(prom)}" stroke="var(--ink)" stroke-dasharray="4 3"/><text x="${c.W - m.r}" y="${f.y(prom) - 5}" text-anchor="end" style="fill:var(--ink)">promedio ${sg(prom, 1)} M</text>` +
    `<polyline points="${idx.map((i, j) => X(j) + ',' + f.y(d(i))).join(' ')}" fill="none" ${trazo(0)}/>`;
  idx.forEach((i, j) => { s += punto(X(j), f.y(d(i)), 0) + hit(X(j) - dx / 2, m.t, dx, c.H - m.t - m.b, `<b>${cap(nombre(MES[i]))}</b>E1 Titular ${nf(gan(0, i))} M<br>${e.id} ${e.nombre} ${nf(gan(k, i))} M<br>Diferencia ${sg(d(i))} M`);
    if (mlab(j, n)) s += `<text x="${X(j)}" y="${c.H - m.b + 15}" text-anchor="middle">${corto(MES[i])}</text>`; });
  c.el.innerHTML = sel + svg(c, s, 'Diferencia por mes'); hook(c.el); conectar();
}

// ---------- Indicadores
function etapas(t) {   // segundos de cada etapa de aula.py -> minutos, en orden; lo que falta hasta la lista es puntaje y lista
  if (!t || t.minuto_lista == null) return null;
  const s = (...ks) => ks.reduce((a, k) => a + (t[k] || 0), 0) / 60;
  const E = [['Lectura del archivo', s('lectura')], ['Chequeos de datos', s('guardas', 'parte', 'calidad', 'controlador', 'medicion')],
    ['Lista E4 (respaldo)', s('respaldo')], ['Entrenamiento E1', s('modelo')]];
  E.push(['Puntaje y lista E1', Math.max(0, t.minuto_lista - E.reduce((a, b) => a + b[1], 0))]);
  return E;
}
function gTiempos() {
  const c = lienzo('ind-tiempos', 0), d = $('ind-tiempos-det'), dd = dec(S.sel), et = etapas(dd.tiempos);
  if (!c) return;
  if (et == null) { vacio(c, 'Sin tiempos: este mes no corrió con reloj'); if (d) d.innerHTML = ''; return; }
  const tot = dd.tiempos.minuto_lista, g = dd.grande || {}, par = g.usado && g.minuto != null ? [[1, 'E2 · Mediano', g.minuto], [2, 'E3 · Modelo grande', g.minuto]] : [];
  let acc = 0;
  if (d) d.innerHTML = `<table class="tbl"><tr><th class="izq">Etapa</th><th>Minutos</th><th>Termina en</th></tr>` +
    et.map(([n, t]) => { acc += t; return `<tr><td class="izq">${n}</td><td>${nf(t, 1)}</td><td>${nf(acc, 1)}</td></tr>`; }).join('') +
    `<tr><td class="izq"><b>Lista de E1 terminada</b></td><td></td><td><b>${nf(tot, 1)}</b></td></tr>` +
    (par.length ? par.map(([k, n, t]) => `<tr><td class="izq">${n}, en paralelo</td><td></td><td>${nf(t, 1)}</td></tr>`).join('')
      : g.motivo ? `<tr><td class="izq ancho" colspan="3">Sin E2 ni E3: ${esc(g.motivo)}</td></tr>` : '') + '</table>';
  const fila = 20, filas = et.length + par.length, m = {l: 130, r: 8, t: 16, b: 24}; c.H = filas * fila + m.t + m.b;
  const X = t => m.l + (c.W - m.l - m.r) * Math.min(t, 15) / 15; let s = '';
  [0, 3, 6, 9, 12, 15].forEach(t => s += `<line x1="${X(t)}" x2="${X(t)}" y1="${m.t}" y2="${c.H - m.b}" stroke="var(--grid)"/><text x="${X(t)}" y="${c.H - m.b + 15}" text-anchor="middle">${t}</text>`);
  acc = 0; et.forEach(([n, t], i) => { const y = m.t + i * fila;
    s += `<text x="${m.l - 8}" y="${y + 14}" text-anchor="end">${n}</text><rect x="${X(acc)}" y="${y + 4}" width="${Math.max(2, X(acc + t) - X(acc))}" height="12" fill="var(--c1)" data-tip="${esc(`<b>${n}</b>${nf(acc, 1)} a ${nf(acc + t, 1)} min`)}"/>`; acc += t; });
  s += punto(X(tot), m.t + (et.length - 1) * fila + 10, 0, 4.5);
  par.forEach(([k, n, t], q) => { const y = m.t + (et.length + q) * fila;
    s += `<text x="${m.l - 8}" y="${y + 14}" text-anchor="end">${n}</text><rect x="${X(tot)}" y="${y + 4}" width="${Math.max(2, X(t) - X(tot))}" height="12" fill="var(${EST[k].col})" data-tip="${esc(`<b>${n}</b>arranca con la lista de E1 (${nf(tot, 1)} min) y termina al ${nf(t, 1)}`)}"/>`; });
  s += `<line x1="${X(13)}" x2="${X(13)}" y1="${m.t - 6}" y2="${c.H - m.b}" stroke="var(--warn)" stroke-dasharray="4 3"/><line x1="${X(15)}" x2="${X(15)}" y1="${m.t - 6}" y2="${c.H - m.b}" stroke="var(--crit)" stroke-width="1.5"/>` +
    `<text x="${X(13) - 4}" y="${m.t - 4}" text-anchor="end" style="fill:var(--warn)">13 · sale E4</text><text x="${X(15) - 4}" y="${m.t - 4}" text-anchor="end" style="fill:var(--crit)">15</text>`;
  poner(c, svg(c, s, 'Tiempo de cada etapa'));
}

const ST = {verde: ['ok', 'st-ok'], amarillo: ['aviso', 'st-w'], rojo: ['rojo', 'st-x'], gris: ['sin decidir', 'st-g']};
const estado = e => { const [t, c] = ST[e] || ST.gris; return `<span class="st ${c}">${t}</span>`; };
// el primer renglón del valor es la lectura; los siguientes, el detalle
const valorHtml = v => String(v == null ? '' : v).split('\n').map((l, i) => i ? `<div style="color:var(--ink2);margin-top:4px">${esc(l)}</div>` : `<b>${esc(l)}</b>`).join('');
const CUATRO = [['E1', 'E1 chico', 'modelo'], ['E2', 'E2 mediano', 'retador'], ['E3', 'E3 grande', 'grande'], ['E4', 'E4 mes anterior', 'respaldo']];
function tQuienGano(dd) {
  const fs = dd.quien_gano || [], tit = '<h3 style="margin-top:28px">Quién ganó cada mes</h3>';
  if (!fs.length) return tit + '<div class="vacio">Todavía no hay meses medidos: la clase de un mes se conoce dos meses después.</div>';
  const gano = CUATRO.map(() => 0);
  const filas = fs.map(f => {
    const v = CUATRO.map(q => f[q[0]]), mx = Math.max(...v.filter(x => x != null));
    const top = CUATRO.map((q, i) => i).filter(i => v[i] === mx), resto = v.filter(x => x != null && x !== mx);
    top.forEach(i => { gano[i] += 1; });
    const celdas = CUATRO.map((q, i) => `<td>${v[i] == null ? '—' : top.includes(i) ? `<b>${nf(v[i] / 1e6)}</b>` : nf(v[i] / 1e6)}${f.entregada === q[2] ? ' ●' : ''}</td>`).join('');
    const quien = top.length > 1 ? 'Empate: ' + top.map(i => CUATRO[i][1]).join(' y ') : CUATRO[top[0]][1];
    const por = top.length === 1 && resto.length ? ` <span style="color:var(--ink2)">por ${nf((mx - Math.max(...resto)) / 1e6)} M</span>` : '';
    return `<tr><td class="izq">${f.mes}</td>${celdas}<td class="izq"><b>${quien}</b>${por}</td></tr>`;
  }).join('');
  return tit + '<p style="color:var(--ink2);margin:4px 0 10px">Ganancia al corte de cada estrategia, en millones, medida dos meses después. En negrita, la que ganó; ● la que se entregó.</p>' +
    `<table class="tbl"><tr><th class="izq">Mes</th>${CUATRO.map(q => `<th>${q[1]}</th>`).join('')}<th class="izq">Ganó</th></tr>${filas}` +
    `<tr><td class="izq"><b>Meses ganados</b></td>${gano.map(n => `<td><b>${n}</b></td>`).join('')}<td></td></tr></table>`;
}
const alertas = i => (dec(i).reglas || []).filter(r => r.estado && r.estado !== 'verde' && r.estado !== 'gris').length;
function tAlertas() {
  const el = $('ind-alertas'), dd = dec(S.sel), rs = dd.reglas || []; if (!el) return;
  el.innerHTML = rs.length ? `<table class="tbl"><tr><th class="izq">Estado</th><th class="izq">Indicador</th><th>Valor</th><th>Referencia</th><th class="izq">Acción</th></tr>` +
    rs.map(r => `<tr><td class="izq">${estado(r.estado)}</td><td class="izq"><b>${esc(r.id)}</b> ${esc(r.nombre)}</td><td class="izq ancho">${valorHtml(r.valor)}</td>` +
      `<td class="ancho" style="color:var(--ink2)">${esc(r.umbral)}</td><td class="izq ancho">${r.disparo || (r.estado !== 'verde' && r.estado !== 'gris') ? esc(r.accion) : '—'}</td></tr>`).join('') + '</table>'
    : '<div class="vacio">Este mes no tiene reglas evaluadas</div>';
  el.innerHTML += tQuienGano(dd);
  const res = $('ind-resumen'), v = dd.veredicto || {}, n = alertas(S.sel);
  if (res) res.innerHTML = `${estado(v.estado)} <b>${esc(v.nombre || '')}</b> <span style="color:var(--ink2)">· ${n} aviso${n === 1 ? '' : 's'} de ${rs.length} indicadores</span>` +
    (v.texto ? `<br><span style="color:var(--ink2)">${esc(v.texto)}</span>` : '');
}

// ---------- Detalles
function tDetalle() {
  const el = $('det-tabla'); if (!el) return; const ks = [1, 2, 3];
  let h = `<tr><th class="izq">Mes</th><th>Clientes</th><th>Estimulados</th><th>Retenidos</th><th>Bajas totales</th><th>Ganancia E1</th><th>E2</th><th>E3</th><th>E4</th><th>AUC</th><th>Alertas</th></tr>`;
  for (let i = S.sel; i >= 0; i--) {
    const ok = real(i) != null, P = `<td class="pend">${tapado(i) ? 'tapado' : 'pendiente'}</td>`, na = alertas(i);
    h += `<tr class="${i === S.sel ? 'sel' : ''}"><td class="izq">${cap(nombre(MES[i]))}</td><td>${ent(N(i))}</td><td>${ent(ENV(i))}</td>` +
      (ok ? `<td>${ent(ACI(i))}</td><td>${ent(POS(i))}</td><td><b>${nf(gan(0, i))}</b></td>` + ks.map(k => `<td>${nf(gan(k, i))}</td>`).join('') + `<td>${nf(auc(0, i), 3)}</td>` : P.repeat(3) + '<td></td>'.repeat(3) + P) +
      `<td><span class="st ${na ? 'st-w' : 'st-ok'}">${na ? na : 'ok'}</span></td></tr>`;
  }
  el.innerHTML = `<table class="tbl">${h}</table><p style="font-size:12px;color:var(--ink3);margin:8px 0 0">Ganancias en millones, de cada lista con el corte del mes. "—": esa estrategia no corrió ese mes. Alertas: indicadores en aviso o rojo.</p>`;
}
function tControl() {
  const el = $('det-control'), a = dec(S.sel).alertas; if (!el) return;
  if (!a) { el.innerHTML = '<div class="vacio">Este mes no tiene controlador</div>'; return; }
  const F = [['Tipos de datos', a.tipos], ['Columnas (cantidad y nombres)', a.columnas], ['Filas', a.filas], ['Cambios en vacíos y ceros', a.vacios_ceros], ['Drift (PSI, primero las variables importantes)', a.drift]].filter(f => f[1]);
  const imp = ((a.drift || {}).importantes || []).slice().sort((p, q) => q.psi - p.psi).slice(0, 6);
  el.innerHTML = `<table class="tbl"><tr><th class="izq">Estado</th><th class="izq">Chequeo</th><th class="izq">Detalle</th></tr>` +
    F.map(([t, x]) => `<tr><td class="izq">${estado(x.estado)}</td><td class="izq">${esc(t)}</td><td class="izq ancho">${esc(x.texto || '')}</td></tr>`).join('') + '</table>' +
    (imp.length ? `<p class="sub" style="margin-top:10px">Importantes con más PSI: ${imp.map(x => `<code>${esc(x.variable)}</code> ${nf(x.psi, 3)}`).join(' · ')}</p>` : '');
}
function tCalidad() {
  const el = $('det-calidad'), vs = dec(S.sel).calidad_vars || []; if (!el) return;
  const senal = r => r.rota ? `rota: ${r.nulos >= .99 ? pc(r.nulos) + ' vacía' : pc(r.ceros) + ' en cero'}` : r.salto_nulos ? `vacíos ${pc(r.nulos_ref)} → ${pc(r.nulos)}`
    : r.salto_ceros ? `ceros ${pc(r.ceros_ref)} → ${pc(r.ceros)}` : r.psi_alto ? `PSI ${nf(r.psi, 2)}` : r.salto_escala ? `escala ×${nf(r.salto_escala, 2)}`
    : r.cambio_mediana != null ? `mediana ×${nf(r.cambio_mediana, 2)}` : 'aviso';
  const accion = r => r.rota ? 'se rellena con el mes anterior' : r.salto_escala ? 'ESCALA la corrige si salta' : 'sólo aviso';
  el.innerHTML = vs.length ? `<table class="tbl"><tr><th class="izq">Variable</th><th class="izq">Señal</th><th class="izq">Acción</th></tr>` +
    vs.slice(0, 8).map(r => `<tr><td class="izq"><code>${esc(r.variable)}</code></td><td class="izq">${esc(senal(r))}</td><td class="izq">${accion(r)}</td></tr>`).join('') +
    (vs.length > 8 ? `<tr><td colspan="3" class="izq" style="color:var(--ink3)">y ${vs.length - 8} variables más</td></tr>` : '') + '</table>'
    : '<div class="vacio">Ninguna variable con alerta este mes</div>';
}
function bFicha() {
  const el = $('det-ficha'), dd = dec(S.sel); if (!el) return; const tr = dd.entrenamiento || {}, t1 = tr.modelo || {}, en = t1.entrena || [];
  const m = MES[S.sel], g = tr.grande || {}, r = tr.retador || {};
  el.innerHTML = `<dl class="ficha"><dt>E1 titular</dt><dd>${esc(corto_exp(t1.experimento) || '—')}, reentrenado cada mes</dd>` +
    `<dt>Entrena con</dt><dd>${en.length ? `bajas completas de ${nombre(en[0])} a ${nombre(en[en.length - 1])}, y las del mes siguiente de ${nombre(sumar(m, -1))}` : '—'}</dd>` +
    `<dt>Semillas</dt><dd>${t1.semillas ? t1.semillas + ', promediadas' : '—'}</dd>` +
    `<dt>Corte</dt><dd>${dd.corte && dd.corte.fraccion ? pc(dd.corte.fraccion, 1) + ' de los clientes del mes' : '—'}${dd.envios_a_mano ? ` (a mano: ${ent(dd.envios_a_mano)})` : ''}</dd>` +
    `<dt>E2</dt><dd>${r.experimento ? 'mediano: ' + esc(corto_exp(g.experimento) || '') + ' mezclado con el chico' : 'no corrió este mes'}</dd>` +
    `<dt>E3</dt><dd>${g.experimento ? esc(corto_exp(g.experimento)) + ' solo, ' + (g.semillas || 1) + ' semilla' + ((g.semillas || 1) > 1 ? 's' : '') : 'no corrió este mes'}</dd>` +
    `<dt>E4</dt><dd>el orden de ${nombre(sumar(m, -1))} sobre los clientes que siguen</dd>` +
    `<dt>Se entrega</dt><dd>${EST[entregada(S.sel)].id} · ${EST[entregada(S.sel)].nombre}${dd.regla === 'a_mano' || dd.cambio_a_mano ? ' (cambio a mano)' : ''}</dd>` +
    `<dt>Archivo</dt><dd><code>lista/lista_${m}.csv</code></dd></dl>`;
}

function franja() {
  const i = S.sel, md = med(), set = (id, v) => { const e = $(id); if (e) e.innerHTML = v; };
  set('kpi-envios', ent(ENV(i))); set('kpi-envios-sub', `estimulados en ${nombre(MES[i])} · ${pc(ENV(i) / N(i), 1)} de la cartera`);
  set('kpi-gan', md == null ? '—' : nf(GAN(md), 1) + ' M');
  set('kpi-gan-sub', md == null ? (tapado(i - 2) ? 'tapado en el ensayo' : 'todavía no hay resultado') : `${ent(ACI(md))} retenidos` + (techo(md) ? ` · ${pc(GAN(md) / techo(md))} de lo máximo posible` : ''));
  set('kpi-medido', md == null ? '—' : cap(nombre(MES[md])));
  set('kpi-medido-sub', md == null ? 'se mide dos meses después' : `último mes con resultado · ${nombre(MES[i])} se mide en ${nombre(sumar(MES[i], 2))}`);
  document.querySelectorAll('[data-m]').forEach(e => { e.textContent = e.dataset.m === 'sel' ? nombre(MES[i]) : md == null ? '—' : nombre(MES[md]); });
}

function dibujar() {
  franja(); bNegocio(); gTop5();
  areaLinea('hist-gan', GAN, {paso: 100, cero: true, fmt: v => nf(v, 0), fmtEt: v => nf(v, 0), aria: 'Ganancia por mes'});
  areaLinea('hist-auc', AUC, {paso: .02, cero: false, fmt: v => nf(v, 2), fmtEt: v => nf(v, 3), aria: 'AUC por mes'});
  tAlertas(); gTiempos(); bEstrategias();
  lineasEst('est-evol', gan, {paso: 100, cero: true, fmt: v => nf(v, 0), fmtEt: v => nf(v, 0), aria: 'Ganancia por mes de cada estrategia'});
  lineasEst('est-auc', auc, {paso: .02, cero: false, fmt: v => nf(v, 2), fmtEt: v => nf(v, 3), aria: 'AUC por mes de cada estrategia'});
  gCurva(); gCosto(); tDetalle(); tControl(); tCalidad(); bFicha();
}

// ---------- selector de mes y pestañas
function iniciar() {
  if (DATOS.modo === 'ensayo') { const e = $('ensayo'); e.hidden = false; e.textContent = `Ensayo a ciegas · lo medido desde ${nombre(String(DATOS.ciego_desde))} está tapado`; }
  const pie = $('pie'); if (pie) pie.textContent = `Generado ${DATOS.generado} · modo ${DATOS.modo} · ${DATOS.archivo}. Sólo agregados: sin números de cliente.`;
  const sel = $('mes');
  if (sel) { sel.innerHTML = MES.map((m, i) => `<option value="${i}" ${i === S.sel ? 'selected' : ''}>${cap(nombre(m))}</option>`).reverse().join('');
    sel.onchange = () => { S.sel = +sel.value; dibujar(); }; }
  const tabs = [...document.querySelectorAll('[data-tab]')], pan = [...document.querySelectorAll('[data-panel]')];
  const ir = t => { tabs.forEach(b => { const on = b.dataset.tab === t; b.classList.toggle('on', on); b.setAttribute('aria-selected', on); });
    pan.forEach(p => p.hidden = p.dataset.panel !== t); history.replaceState(null, '', '#' + t); dibujar(); };
  tabs.forEach(b => b.onclick = () => ir(b.dataset.tab));
  const h = location.hash.slice(1).split('/')[0];
  ir(tabs.some(b => b.dataset.tab === h) ? h : tabs[0].dataset.tab);
  let t; addEventListener('resize', () => { clearTimeout(t); t = setTimeout(dibujar, 120); });
}
document.readyState === 'loading' ? document.addEventListener('DOMContentLoaded', iniciar) : iniciar();
})();
"""
