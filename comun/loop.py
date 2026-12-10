"""El loop de un modelo: recorre tu cola (<carpeta>/cola.tsv, por orden), mide cada idea contra el vigente de la carpeta
y aplica la regla (README.md, "La regla"). Lo que pasa el screening se confirma con 10 semillas nuevas; si se confirma,
la idea pasa a ser el vigente: su train.py reemplaza a <carpeta>/train.py y se commitea.

    python comun/loop.py modelo_grande              # sigue tu cola desde donde quedó (las filas sin estado)
    python comun/loop.py modelo_grande --solo <id>  # un paso

Cada fila de la cola trae el cambio de una de dos formas:
  - cambio = "clave=valor; clave=valor": se prenden esas perillas de CAMBIOS sobre el train.py vigente;
  - cambio = "archivo": la idea ya está escrita a mano en <carpeta>/experimentos/<id>/train.py (partiendo del vigente).

201910 no se mira en ningún paso. Cada paso deja <carpeta>/experimentos/<id>/ (train.py y resultado.json, que van al
repo) y una fila en tu registro local (cache/<carpeta>/loop.tsv). El commit es local: el push lo hacés vos (README.md).
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import arnes  # noqa: E402

UMBRAL = 1_000_000  # meseta: + 1 M por mes en promedio de los tres meses
COLUMNAS_COLA = ["id", "orden", "titulo", "cambio", "tipo", "pred_meseta", "porque", "estado", "actualizado"]
COLUMNAS = ["id", "cambio", "tipo", "pred_meseta", "etapa", "d_meseta", "pareado_meseta", "se_meseta", "ganadas",
            "meses_ganados", "d_lista", "d_auc", "decision", "vigente", "segundos", "fecha"]


def leer_tsv(ruta: Path) -> list[dict]:
    if not ruta.exists():
        return []
    with open(ruta, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def escribir_tsv(ruta: Path, filas: list[dict], columnas: list[str]) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columnas, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)


def prender(texto: str, cambio: str) -> str:
    """Aplica 'clave=valor; clave=valor' (valores literales de Python) sobre el diccionario CAMBIOS de train.py."""
    for parte in filter(None, (p.strip() for p in cambio.split(";"))):
        clave, valor = (x.strip() for x in parte.split("=", 1))
        nuevo = repr(ast.literal_eval(valor))
        patron = re.compile(rf'^(    "{re.escape(clave)}":\s*)(.*?)(,\s*(#.*)?)$', re.M)
        texto, n = patron.subn(lambda m: m.group(1) + nuevo + m.group(3), texto, count=1)
        if n != 1:
            raise ValueError(f"no encontré '{clave}' en CAMBIOS")
    return texto


def regla(tipo: str, c: dict, etapa: str) -> bool:
    d, p = c["delta"], c["pareado"]
    if tipo == "simplifica":
        return d > -UMBRAL and p["media"] > -2 * p["se"]
    if etapa == "screening":
        return d > UMBRAL and p["media"] > 2 * p["se"] and c["meses_ganados"] >= 2
    return d > 0 and p["media"] > 2 * p["se"]


def git(*args, check=True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(arnes.RAIZ), *args], capture_output=True, text=True, check=check)


def vigente_remoto(carp: str) -> str | None:
    """El vigente de la carpeta en origin/main, para no pisar a alguien que promovió otra idea mientras corría la tuya.
    None si no se pudo consultar (sin red)."""
    if git("fetch", "-q", "origin", check=False).returncode:
        return None
    r = git("show", f"origin/main:{carp}/vigente.json", check=False)
    return json.loads(r.stdout).get("id") if r.returncode == 0 else None


def commit(rutas: list[Path], mensaje: str) -> str:
    git("add", "--", *map(str, rutas))
    git("commit", "-q", "-m", mensaje, "--", *map(str, rutas))
    return git("rev-parse", "--short", "HEAD").stdout.strip()


def paso(carp: str, fila: dict, vig: str, log) -> dict:
    idea, tipo = fila["id"], fila["tipo"] or "agrega"
    primera = tipo if tipo in arnes.EXTRA else "screening"
    dest = arnes.experimento(carp, idea)
    dest.mkdir(parents=True, exist_ok=True)
    cambio = (fila["cambio"] or "").strip()
    if cambio in ("", "archivo"):
        if not (dest / "train.py").exists():
            raise FileNotFoundError(f"{dest / 'train.py'} no existe (cambio = archivo)")
    else:
        texto = (arnes.carpeta(carp) / "train.py").read_text(encoding="utf-8")
        (dest / "train.py").write_text(prender(texto, cambio), encoding="utf-8")
    t0 = time.time()
    a = arnes.evaluar(carp, vig, primera, log=log)
    b = arnes.evaluar(carp, idea, primera, log=log)
    comp = {primera: arnes.todas(a, b)}
    etapa, ok = primera, regla(tipo, comp[primera]["meseta"], "screening")
    if ok:
        log(f"{idea} pasa el {primera}: confirmación con {arnes.N_CONFIRMACION} semillas nuevas")
        a = arnes.evaluar(carp, vig, "confirmacion", log=log)
        b = arnes.evaluar(carp, idea, "confirmacion", log=log)
        comp["confirmacion"] = arnes.todas(a, b)
        etapa, ok = "confirmacion", regla(tipo, comp["confirmacion"]["meseta"], "confirmacion")
    decision = "queda" if ok else "se descarta"
    if ok:
        remoto = vigente_remoto(carp)
        if remoto is not None and remoto != vig:
            decision = f"pasa, pero el vigente cambió a {remoto}: volver a medir sobre {remoto}"
            ok = False
    return {"id": idea, "titulo": fila["titulo"], "cambio": cambio, "tipo": tipo, "carpeta": carp, "vigente": vig,
            "pred_meseta": fila["pred_meseta"], "porque": fila.get("porque", ""), "decision": decision, "etapa": etapa,
            "segundos": round(time.time() - t0), "fecha": f"{datetime.now():%Y-%m-%d %H:%M}", "modo": arnes.MODO,
            "seleccion": {"vigente": {k: arnes.media(a, k) for k in arnes.METRICAS},
                          "cambio": {k: arnes.media(b, k) for k in arnes.METRICAS}},
            "vs_vigente": comp, "_queda": ok}


def promover(carp: str, r: dict) -> str:
    """La idea pasa a ser el vigente de la carpeta (commit local)."""
    c = arnes.carpeta(carp)
    shutil.copy(arnes.experimento(carp, r["id"]) / "train.py", c / "train.py")
    v = json.loads((c / "vigente.json").read_text(encoding="utf-8"))
    cadena = v.get("cadena", []) + [r["id"]]
    quien = git("config", "user.name", check=False).stdout.strip()
    (c / "vigente.json").write_text(json.dumps({**v, "id": r["id"], "cadena": cadena, "desde": r["fecha"], "quien": quien},
                                               indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    m = r["vs_vigente"][r["etapa"]]["meseta"]
    return commit([c / "train.py", c / "vigente.json", arnes.experimento(carp, r["id"])],
                  f"{carp}: {r['id']} queda ({r['titulo']})\n\nMeseta {m['delta'] / 1e6:+.1f} M por mes en 201907-201909 "
                  f"contra {r['vigente']} ({r['etapa']}; por semilla {m['pareado']['media'] / 1e6:+.1f} ± "
                  f"{m['pareado']['se'] / 1e6:.1f}).")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("carpeta", choices=arnes.CARPETAS)
    ap.add_argument("--solo")
    a = ap.parse_args()
    carp = a.carpeta
    cola_ruta = arnes.carpeta(carp) / "cola.tsv"
    local = arnes.cache(carp)
    local.mkdir(parents=True, exist_ok=True)
    log_f = open(local / "loop.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        linea = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(linea, flush=True)
        log_f.write(linea + "\n")
        log_f.flush()

    vig = arnes.vigente(carp)
    if not vig:
        raise SystemExit(f"{carp} todavía no tiene vigente (vigente.json): ver {carp}/README.md")
    if not cola_ruta.exists():
        raise SystemExit(f"no hay cola: copiá {carp}/cola.ejemplo.tsv a {cola_ruta} y agregá tus ideas")
    cola = sorted(leer_tsv(cola_ruta), key=lambda f: float(f["orden"] or 0))
    for fila in cola:
        if (a.solo and fila["id"] != a.solo) or (not a.solo and fila["estado"]):
            continue
        log(f"===== {carp}: {fila['id']} ({fila['titulo']}) | {fila['cambio']} | vigente {vig}")
        try:
            r = paso(carp, fila, vig, log)
        except Exception:
            log(traceback.format_exc())
            r = {"decision": "error", "etapa": "", "vs_vigente": {}, "segundos": 0, "_queda": False,
                 "fecha": f"{datetime.now():%Y-%m-%d %H:%M}"}
        c = r["vs_vigente"].get(r["etapa"], {})
        m = c.get("meseta", {})
        fila_reg = {"id": fila["id"], "cambio": fila["cambio"], "tipo": fila["tipo"], "pred_meseta": fila["pred_meseta"],
                    "etapa": r["etapa"], "decision": r["decision"], "vigente": vig, "segundos": r["segundos"],
                    "fecha": r["fecha"]}
        if m:
            fila_reg.update(d_meseta=round(m["delta"]), pareado_meseta=round(m["pareado"]["media"]),
                            se_meseta=round(m["pareado"]["se"]), ganadas=f"{m['pareado']['ganadas']}/{m['pareado']['n']}",
                            meses_ganados=m["meses_ganados"], d_lista=round(c["ganancia"]["delta"]),
                            d_auc=round(c["auc"]["delta"], 5))
            log(f"{fila['id']}: {r['decision']} ({r['etapa']}) | meseta {m['delta'] / 1e6:+.1f} M por mes "
                f"(por semilla {m['pareado']['media'] / 1e6:+.1f} ± {m['pareado']['se'] / 1e6:.1f}, meses "
                f"{m['meses_ganados']}/3) | lista {c['ganancia']['delta'] / 1e6:+.1f} M | AUC {c['auc']['delta']:+.4f}")
        escribir_tsv(local / "loop.tsv", leer_tsv(local / "loop.tsv") + [fila_reg], COLUMNAS)
        dest = arnes.experimento(carp, fila["id"])
        if r["decision"] != "error":
            queda = r.pop("_queda")
            (dest / "resultado.json").write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            if queda:
                h = promover(carp, r)
                log(f"{fila['id']} es el nuevo vigente de {carp} (commit {h}): hacé pull --rebase y push")
                vig = fila["id"]
            else:
                commit([dest], f"{carp}: {fila['id']} {r['decision']} ({fila['titulo']})")
        filas = leer_tsv(cola_ruta)
        for f in filas:
            if f["id"] == fila["id"]:
                f.update(estado=r["decision"], actualizado=f"{datetime.now():%Y-%m-%d %H:%M}")
        escribir_tsv(cola_ruta, filas, list(filas[0].keys()) if filas else COLUMNAS_COLA)
    log(f"cola terminada; vigente de {carp}: {vig}")
    log_f.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
