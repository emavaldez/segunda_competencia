# Pipeline de churn · Segunda Competencia DMEyF

Cada mes, el pipeline toma el archivo de clientes del mes y hace cuatro cosas: lo controla, arma las variables, corre
cuatro estrategias, y deja la lista de clientes a estimular más un reporte de seguimiento. Se lanza con un comando por mes.

## Cómo se corre

Requisitos:
- Python 3.14 con los paquetes de [`aula/vm/requisitos.txt`](aula/vm/requisitos.txt): numpy, pandas, pyarrow,
  lightgbm, scipy, scikit-learn y optuna.
- El dataset de la cátedra en `datos/competencia_02_crudo.parquet` (no va a git). El pipeline lee de ahí la lista de
  columnas esperadas.
- Una Mac de 18 núcleos y 128 GB. La alternativa en Google Cloud está en [`aula/vm/README.md`](aula/vm/README.md).

1. **El estado.** `aula_estado_202006` tiene los datos hasta 202006 y los meses 201912-202006 ya procesados (se arma
   con `simular`, ver [Código](#código)). Antes de empezar se hace una copia de trabajo:

```bash
rm -rf aula_estado && cp -cR aula_estado_202006 aula_estado
```

2. **Cada mes:** se copia el archivo en `aula_estado/entrada/` y se lanza:

```bash
python aula/aula.py llega aula_estado/entrada/202007.csv
```

3. **Las salidas** quedan en `aula_estado/` (ver [Salidas](#salidas-dentro-de-aula_estado)).

El paso a paso de la clase está en [`aula/HOJA_DE_CLASE.md`](aula/HOJA_DE_CLASE.md).

## Qué hace con cada mes

1. **Lee el archivo.** Acepta CSV separado por coma, punto y coma, tab o barra, con decimal de punto o de coma, en
   UTF-8, UTF-16 o latin-1. También lee `.gz`, `.zip`, parquet y feather.
2. **Lo controla** contra la historia y contra el mes anterior:
   - tipos y columnas;
   - cantidad de filas;
   - vacíos y ceros;
   - drift (PSI);
   - cliente por cliente: quiénes siguen, entran o salen.

   Cada control da verde, amarillo o rojo.
3. **Agrega el mes a la historia**, en `crudo/`.
4. **Arma la clase.** No viene en el archivo, así que sale de la presencia: un cliente del mes m que no está en m+1 es
   BAJA+1, y uno que está en m+1 pero no en m+2 es BAJA+2. La clase de un mes se conoce dos meses después.
5. **Calcula las variables** de cada cliente con su historia. Antes, si una variable llega rota (toda en cero o vacía),
   la completa con el valor del mes anterior del cliente; si un monto cambia de escala, lo corrige. Las variables son:
   - lags de 1 y 2 meses;
   - rango de cada variable en 3, 6, 9 y 12 meses, y dónde cae el valor de hoy dentro de ese rango;
   - comparación con el mismo mes del año anterior.

   Quedan guardadas en `fe_historico/` para no recalcularlas.
6. **Corre las cuatro estrategias.** E1 y E3 se reentrenan cada mes con la clase completa de m−5 a m−2 y las BAJA+1
   de m−1; son LightGBM multiclase y ordenan por P(BAJA+2) + P(BAJA+1).

| Estrategia | Qué es | Sale |
|---|---|---|
| E4 · mes anterior | el puntaje del mes anterior, aplicado a los clientes que siguen | al minuto 0-1 (respaldo) |
| E1 · chico | LightGBM de 31 hojas y 500 árboles; promedia 10 semillas | al ~8-9 min; **es la recomendada** |
| E3 · grande | LightGBM de 254 hojas y 222 árboles; 5 semillas, en un proceso aparte | al ~13-14 min |
| E2 · mediano | el orden de E1, con los puestos 1.500 a 10.000 reordenados según el promedio de los puestos de E1 y E3 | junto con E3 |

7. **Corta:** se estimula al 2,8 % de los clientes del mes. Si la cantidad de clientes cambia más de 10 % contra el mes
   anterior, se estimula a 4.346.
8. **Recomienda una lista:** la de E1. Si al minuto 13 E1 todavía no salió, recomienda E4. Las otras quedan como
   alternativas.
9. **Mide y actualiza el reporte.** Cuando se conoce la clase de un mes (dos meses después), mide la ganancia de lo
   entregado y de cada estrategia. Cada BAJA+2 estimulado suma 1.072.500 y cada otro estimulado resta 27.500. El
   reporte es acumulativo y muestra, mes a mes:
   - los controles;
   - ganancia, AUC, KS y lift de cada estrategia;
   - las curvas de ganancia;
   - los tiempos.

## Salidas (dentro de `aula_estado/`)

| Archivo | Qué tiene |
|---|---|
| `lista/lista_<mes>.csv` | la lista recomendada del mes (un id por línea) |
| `lista/prediccion_<mes>.csv` | la recomendada para todos los clientes: `numero_de_cliente`, `Predicted` (1 = estimular) |
| `lista/<mes>/E1_chico.csv`, `E2_mediano.csv`, `E3_grande.csv`, `E4_mes_anterior.csv` | la lista de cada estrategia, cada una apenas sale, con su `_prediccion.csv` |
| `lista/scores_<mes>.csv` | la probabilidad de cada cliente en cada estrategia |
| `alertas/alertas_<mes>.json` | los controles del archivo y su color |
| `alertas/parte_<mes>.csv` | el control cliente por cliente contra el mes anterior |
| `dashboard/tablero.html` | **el reporte de seguimiento**, siempre al día. Se guarda una copia por mes en `tablero_<mes>.html` |
| `seguimiento.csv` | las métricas de cada mes y estrategia, acumuladas |
| `decisiones.json` | qué se hizo cada mes y cuánto tardó |

## Operación

- **Un mes por vez:** si otro `llega` sigue corriendo, el nuevo no arranca.
- **Ctrl-C:** corta el mes y lo deshace. E4 ya quedó guardada.
- **Otra lista:** `python aula/aula.py entregar --usar retador|grande|respaldo` cambia la recomendada.
- **Volver atrás:** `python aula/aula.py rehacer --mes <mes>` deshace un mes.
- **Sin cortes por reloj:** nada se corta ni se achica solo. El reloj sólo avisa (minuto 11) y, en el minuto 13, cambia
  la recomendada a E4 si E1 no salió. Con `--t0 HH:MM`, el reloj cuenta desde la hora en que se liberó el archivo.

## Código

| Archivo | Qué hace |
|---|---|
| `aula/aula.py` | orquesta: `llega` (un mes), `entregar`, `rehacer`, `tablero`, `simular` (arma el estado) |
| `aula/util.py`, `aula/mes.py` | lectura, clase por presencia, medición, estado |
| `aula/controlador.py`, `aula/parte.py` | los controles del archivo |
| `comun/escala.py` | la corrección de escala |
| `aula/guardadas.py` | las variables guardadas (`fe_historico/`) |
| `modelo_chico/`, `modelo_grande/` | los `train.py` de E1 (CE143) y E3 (GE53): variables, entrenamiento y predicción. El estado guarda una copia congelada en `estrategias/` |
| `aula/grande_mes.py` | E3 en su proceso aparte |
| `aula/medio.py` | E2 |
| `aula/medidas.py` | el corte |
| `aula/reglas.py` | qué lista se recomienda y los semáforos |
| `aula/medido_previo.json` | lo medido de 201906 a 201911 (simulado igual que la clase, ganancias por estrategia): con eso las reglas C1 y C2 deciden desde el primer mes |
| `aula/tablero_aula.py` | el reporte |

Para armar el estado desde cero (reentrena mes a mes de 201912 a 202006):

```bash
python aula/aula.py simular --modelo modelo_chico --grande modelo_grande --grande-semillas 5 --desde 201912 --hasta 202006 --estado aula_estado_sim
mv aula_estado_sim aula_estado_202006
```

Los datos, el estado y las listas tienen ids de clientes: no van a git.

## El reporte de la clase

[`clase/tablero_202009.html`](clase/tablero_202009.html) es el reporte como quedó al cerrar la clase, con 202007,
202008 y 202009 procesados. Se abre en el navegador. Tiene sólo resultados por mes y por estrategia, sin ids de
clientes.
