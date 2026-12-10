"""fe_historico/: las variables ya calculadas de cada mes, para no volver a calcularlas (aula.puntuar y aula.precalcular).

Las variables de las filas del mes t dependen sólo de los crudos de los meses desde..t (desde: el primer mes de la
ventana): lags, rangos e interanuales miran filas anteriores del mismo cliente, el percentil y la moda son dentro del
mes, la detección de rotas y ESCALA comparan cada mes con los anteriores. Así que se guardan con una clave que junta
el código del modelo (estrategias/<carpeta>/train.py), comun/escala.py, la ventana (desde), si ESCALA corre ese mes, las versiones
de pandas y numpy, el tipo de cada columna en la ventana (lo decide el concat de todos sus meses: un monto que llega
entero en un csv la pasa a float64) y el código de aula.py que la arma, y la huella de cada crudo de desde..t. Si algo
de eso cambia (otro código, un mes reenviado, otra
ventana por presencia falsa), la clave es otra y se calcula de nuevo: lo guardado nunca puede dar algo distinto de lo
que se calcularía.

El primer mes de la ventana se corre un mes en cada turno, así que lo de un turno no sirve para el siguiente: lo que
ahorra tiempo en clase es `aula.py precalcular`, que deja calculados en la preparación los meses de entrenamiento de las
ventanas de los próximos meses (202002-202006 para 202007-202009). Lo que se calcula en clase (el mes que llega) también
queda guardado: es el histórico de variables del pipeline. Feather con lz4: ~0,6 GB por mes, ~1 s para escribirlo y
0,2 s para leerlo, contra ~2 s de calcularlo.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.feather as feather

ESCALA_PY = Path(__file__).resolve().parent.parent / "comun" / "escala.py"


def huella(ruta: Path) -> str:
    h = hashlib.sha1()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 24), b""):
            h.update(bloque)
    return h.hexdigest()


class Guardadas:
    """leer(t) / guardar(t, X) para make_features(df, salida, guardadas) de una ventana del estado."""

    def __init__(self, est, nombre: str, codigo: Path, desde: int, escala: bool, pegamento: str = ""):
        """`pegamento`: lo que arma la ventana antes de make_features y también decide las variables (los tipos de cada
        columna del concat de toda la ventana y el código de aula.py que la prepara; lo arma aula.variables)."""
        self.dir = est.fe_historico
        self.nombre, self.desde = nombre, desde
        self.leidos, self.calculados = 0, 0
        base = hashlib.sha1()
        for parte in (codigo.read_bytes(), ESCALA_PY.read_bytes(), pegamento.encode(),
                      f"{desde}|{escala}|{pd.__version__}|{np.__version__}".encode()):
            base.update(parte)
        self.base = base.hexdigest()
        self.crudos = {m: est.r / "crudo" / f"{m}.parquet" for m in est.meses() if m >= desde}
        self._huellas = {}

    def _ruta(self, t: int) -> Path:
        h = hashlib.sha1(self.base.encode())
        for m in sorted(m for m in self.crudos if m <= t):
            if m not in self._huellas:
                self._huellas[m] = huella(self.crudos[m])
            h.update(self._huellas[m].encode())
        return self.dir / f"{self.nombre}_{t}_{self.desde}_{h.hexdigest()[:16]}.feather"

    def leer(self, t: int):
        """Lo guardado de t, o None (no está o no se puede leer: se calcula de nuevo; un caché no puede cortar el mes)."""
        ruta = self._ruta(t)
        if not ruta.exists():
            return None
        try:
            x = feather.read_feather(ruta)
            self.leidos += 1
            return x
        except Exception as e:
            print(f"*** fe_historico: no se pudo leer {ruta.name} ({type(e).__name__}): se calcula de nuevo", flush=True)
            return None

    def guardar(self, t: int, X: pd.DataFrame) -> None:
        self.calculados += 1
        ruta = self._ruta(t)
        tmp = ruta.with_suffix(".tmp")
        feather.write_feather(X.reset_index(drop=True), tmp, compression="lz4")
        tmp.replace(ruta)
