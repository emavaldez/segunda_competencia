"""Configuración fija del problema: datos, meses, ganancia, ventana y semillas. Es la misma para los tres modelos.

No se edita para iterar un modelo: si cambia, cambian los números de todos y las comparaciones dejan de valer. Un cambio
acá se acuerda en el grupo.

Escenario (Segunda Competencia, DMEyF 2026): el modelo se DEFINE sólo con datos de 2019. El presente es 201912: se ven
los datos hasta 201912 y la clase como se sabía entonces (completa hasta 201910, 201911 sólo BAJA+1, 201912 nada).
Para puntuar el mes m se entrena con la ventana de 6 meses: clase completa de m - 5 a m - 2 y sólo las BAJA+1 de m - 1.
Nada de 2020 entra en ninguna decisión.
"""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- datos
# Dataset de la Segunda Competencia (201901 a 202108), una fila por cliente y mes: parquet, csv o csv.gz. Por defecto,
# en datos/ del repo (comun/preparar_datos.py lo pasa a parquet, que lee más rápido y es lo que usa el aula).
# SC_DATOS lo busca en otro lado.
_DATOS = [RAIZ / "datos" / f"competencia_02_crudo{s}" for s in (".parquet", ".csv.gz", ".csv")]
DATOS = Path(os.environ.get("SC_DATOS") or next((p for p in _DATOS if p.exists()), _DATOS[0])).expanduser()
# Caché local (dataset con la clase, evaluaciones, probabilidades con ids de clientes). Nunca va al repositorio.
CACHE = Path(os.environ.get("SC_CACHE", RAIZ / "cache")).expanduser()

# ---------------------------------------------------------------- problema
GAN_ACIERTO = 1_072_500      # por cada BAJA+2 estimulado
COSTO_ESTIMULO = 27_500      # por cada estímulo
VENTANA_SUAVIZADO = 401      # envíos: la meseta de la curva, para leer la calidad del orden sin depender del corte
GAP = 2                      # para puntuar m se conoce la clase completa hasta m - GAP
VENTANA = 6                  # regla del escenario: se entrena con los meses m - 5 a m - 1 (m - 1 sólo con sus BAJA+1)

# ---------------------------------------------------------------- meses (todo dentro de 2019)
PRESENTE = 201912                       # último mes que se ve al definir el modelo
SELECCION = [201907, 201908, 201909]    # deciden los experimentos (la regla del loop)
TEST = [201910]                         # sólo se mira al final, para informar: nunca para elegir
MESES_TEST = [201908, 201909, 201910]   # los que se alteran en 2019 "modificado" (como el aula)
ULTIMO_MES_PRODUCCION = 202011          # cargar(produccion=True), sólo para las pruebas del aula

# ---------------------------------------------------------------- semillas
# Las mismas para todos, así las comparaciones son pareadas y los números de dos personas se pueden poner al lado.
# Las semillas son los primos desde la primigenia, cortados en bloques que no se mezclan: las de screening "ven" muchas
# decisiones; las de confirmación, pocas; las del final, ninguna.
SEMILLA_PRIMIGENIA = 800011
BLOQUES = {
    "screening": (0, 5),       # cada paso del loop
    "confirmacion": (5, 25),   # lo que pasa el screening (las 10 primeras; de la 15 a la 24 son "reprueba")
    "busqueda": (25, 45),      # búsquedas de hiperparámetros
    "final": (45, 145),        # el test final y el aula (5 del aula: las primeras; "nuevas": de la 80 a la 89)
}
