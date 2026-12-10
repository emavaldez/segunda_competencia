# modelo_chico · E1 (CE143)

La estrategia recomendada del pipeline. Todo está en [`train.py`](train.py): variables, entrenamiento y predicción.

- **Modelo:** LightGBM multiclase con cinco clases: CONTINUA, BAJA+1, BAJA+2, BAJA+3 y BAJA+4. BAJA+3 y BAJA+4 son
  los clientes que se van más tarde.
- **Parámetros:** 31 hojas, 500 árboles, learning rate 0,027, mínimo 200 casos por hoja y 35 % de las columnas por árbol.
- **Entrenamiento:** se reentrena cada mes con la clase completa de m−5 a m−2 y las BAJA+1 de m−1. En el pipeline
  promedia 10 semillas.
- **Puntaje:** P(BAJA+2) + P(BAJA+1).
- **Variables:** las del mes, más:
  - lags y deltas de 1 y 2 meses;
  - el rango de cada magnitud en 3, 6, 9 y 12 meses, y la posición del valor de hoy en su rango de 6 y 12;
  - la comparación con el mismo mes del año anterior.

  Las columnas que llegan rotas se completan con el mes anterior del cliente, y los saltos de escala de un mes contra el
  anterior se corrigen (`comun/escala.py`).
- `vigente.json` dice qué id tiene el modelo.
