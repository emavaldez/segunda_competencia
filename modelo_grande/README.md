# modelo_grande · E3 (GE53)

El modelo grande. Corre en un proceso aparte, y E2 lo usa para reordenar a E1. Todo está en [`train.py`](train.py):
variables, entrenamiento y predicción.

- **Modelo:** LightGBM multiclase con las mismas cinco clases que el chico.
- **Parámetros:** 254 hojas, 222 árboles, learning rate 0,047, mínimo 72 casos por hoja y 52 % de las columnas por árbol.
- **Entrenamiento:** se reentrena cada mes con la misma ventana que el chico (clase completa de m−5 a m−2 y las BAJA+1
  de m−1). En el pipeline promedia 5 semillas.
- **Puntaje:** P(BAJA+2) + P(BAJA+1).
- **Variables:** las del mes, más:
  - lags y deltas de 1 y 2 meses;
  - el rango de cada magnitud en 3, 6, 9 y 12 meses, y la posición del valor de hoy en su rango de 6 y 12.

  Igual que en el chico, las columnas rotas se completan con el mes anterior del cliente y la escala se corrige.
- `vigente.json` dice qué id tiene el modelo.
