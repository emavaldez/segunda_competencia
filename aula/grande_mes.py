"""El camino del grande en el aula (estrategia 2, "medio"): con el mes ya agregado al estado por `aula.py llega`, entrena
el grande congelado en el estado (codigo/grande.py) con la misma ventana que el chico, puntúa ese mes y escribe sus puntajes.
Corre como PROCESO APARTE (aula.lanzar_grande lo larga con Popen cuando sale la lista del chico y mira el JSON).

    python aula/grande_mes.py --estado DIR --congelar [modelo_grande | modelo_grande/GE53]   # una vez, antes de la clase
    python aula/grande_mes.py --estado DIR --mes M [--semillas 1] [--nice 10]                 # entrena con M, puntúa M

Salida, en DIR/predicciones/: grande_<M>.parquet con una columna "grande" por cliente, y grande_<M>.json con el estado
(corriendo / listo / fallo), cuándo empezó y terminó, semillas y segundos. El parquet se escribe antes que el JSON "listo":
quien espera sólo tiene que mirar el JSON. No usa nada posterior al mes que se puntúa: es `aula.puntuar` con el grande.
"""
import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aula as A  # noqa: E402  (deja comun/ en el path)
import util as C  # noqa: E402
import prepare as H  # noqa: E402

NOMBRE = "grande"   # codigo/grande.py: el train.py congelado


def congelar_grande(est, cual="modelo_grande"):
    """Copia al estado el train.py del grande (CARPETA o CARPETA/ID, p. ej. modelo_grande/GE53) como codigo/grande.py y lo
    anota en config.json."""
    nombre = A.congelar(est, NOMBRE, cual)
    ruta = est.r / "config.json"
    cfg = C.leer_json(ruta) if ruta.exists() else {}
    C.guardar_json(dict(cfg, grande=nombre), ruta)
    return nombre


def ahora():
    return dt.datetime.now().isoformat(timespec="seconds")


def escribir_json(ruta, info):
    tmp = ruta.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(ruta)


def guardar_puntajes(ruta, p):
    tmp = ruta.with_suffix(".tmp")
    p.rename("grande").to_frame().to_parquet(tmp)
    tmp.replace(ruta)


def correr(est, mes, n_semillas):
    """El grande de `mes` con los meses de presencia falsa que veía el chico (aula.rupturas con la estructura del mes)."""
    mod = A.modulo(est, NOMBRE)
    semillas = H.semillas("final", n_semillas)
    rotas = A.rupturas(est, mes, (est.decisiones.get(str(mes)) or {}).get("estructura"))
    p, envios, entrenar = A.puntuar(est, mod, mes, semillas, {}, A.PARALELO, rotas, NOMBRE)[:3]
    return p, envios, semillas, entrenar


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estado", default=str(C.RAIZ / "aula_estado"))
    ap.add_argument("--mes", type=int)
    ap.add_argument("--semillas", type=int, default=1)
    ap.add_argument("--nice", type=int, default=10, help="prioridad más baja que la del chico (0 = igual)")
    ap.add_argument("--congelar", nargs="?", const="modelo_grande", help="copiar el train.py del grande al estado y salir")
    ap.add_argument("--sin-escala", action="store_true", help="como `llega --sin-escala`: sin corregir saltos de escala")
    a = ap.parse_args()
    est = A.Estado(a.estado)
    est.sin_escala = a.sin_escala
    if a.congelar:
        print(f"grande congelado en {A.script(est, NOMBRE)}: {congelar_grande(est, a.congelar)}")
        return
    if not a.mes:
        ap.error("falta --mes")
    if a.mes not in est.meses():
        raise SystemExit(f"{a.mes} no está en el estado (primero `aula.py llega`)")
    os.nice(a.nice)
    sal = est.predicciones
    marca = f"grande_{a.mes}"
    info = dict(mes=a.mes, estado="corriendo", empezo=ahora(), pid=os.getpid(), nice=a.nice, semillas=a.semillas)
    escribir_json(sal / f"{marca}.json", info)
    t = time.time()
    try:
        p, envios, semillas, entrenar = correr(est, a.mes, a.semillas)
    except BaseException as e:
        escribir_json(sal / f"{marca}.json", dict(info, estado="fallo", termino=ahora(), segundos=round(time.time() - t, 1),
                                                  error=f"{type(e).__name__}: {e}"))
        raise
    guardar_puntajes(sal / f"{marca}.parquet", p)
    escribir_json(sal / f"{marca}.json", dict(
        info, estado="listo", termino=ahora(), segundos=round(time.time() - t, 1), semillas_usadas=semillas, entrena=entrenar,
        clientes=len(p), envios_propios=int(envios)))
    A.paso(f"grande {a.mes}: {len(p):,} clientes en {time.time() - t:.0f} s -> {sal / (marca + '.parquet')}")


if __name__ == "__main__":
    main()
