# Hoja de clase

El instructivo para operar el pipeline en clase, mes por mes.

**Versión de una página, con los comandos de emergencia:** [`GUIA_RAPIDA.md`](GUIA_RAPIDA.md).

- **Las cuatro listas salen todos los meses**, cada una en `aula_estado/lista/<mes>/`: E1 chico, E2 mediano, E3 grande y
  E4 mes anterior. Se elige cuál se sube.
- **Nada se corta ni se achica solo por el reloj.** Si un mes se pasa de tiempo, se corta a mano con Ctrl-C.
- **Un `llega` por vez.** Si el mes anterior sigue corriendo (el grande), el `llega` nuevo no arranca y avisa.

## 1. Antes de empezar

1. **La Mac sola.**
   - Enchufada y sin dormir: `caffeinate -dis &` en una terminal.
   - Cerrar el navegador, Docker y todo lo que use CPU (atrasan la lista).
   - Que no quede ninguna corrida de la noche anterior. Estos dos comandos tienen que salir vacíos, o sin nada arriba de ~20 % de CPU:

```bash
pgrep -fl "aula.py|grande_mes"
```

```bash
ps aux -r | head -5
```

2. **El código y el estado**, en las dos terminales, desde la carpeta del repo:

```bash
git checkout main && git pull && source ~/.venvs/dmeyf/bin/activate
```

   Y en una sola de las dos:

```bash
rm -rf aula_estado && cp -cR aula_estado_202006 aula_estado && ls aula_estado/crudo | tail -1
```

   - El `ls` tiene que mostrar `202006.parquet`.
   - `aula_estado_202006` es la copia de sólo lectura: no se usa directo ni se toca.
   - La `-c` clona: es instantáneo y no duplica los 11 GB.

3. **La configuración:** `cat aula_estado/config.json` tiene que decir `"grande": "modelo_grande/GE53"` y
   `"grande_semillas": 5`. Si además dice `"grande_limite_min"`, se ignora: no se usa.

4. **Dos terminales** en la carpeta del repo:
   - la **A** para `llega`;
   - la **B** para mirar, copiar listas y, si hace falta, `entregar`.

## 2. Por cada mes (202007, 202008, 202009)

1. **Anotar la hora en que liberan el archivo (HH:MM).** El límite de subida es esa hora más 15 minutos.
2. **Bajar el archivo** a `aula_estado/entrada/`.
3. **Lanzar en la terminal A**, con la hora anotada (el reloj cuenta desde la liberación):

```bash
python aula/aula.py llega aula_estado/entrada/ARCHIVO --t0 HH:MM
```

4. **Ir viendo las listas a medida que salen**, en `aula_estado/lista/<mes>/`:

| Minuto (aprox.) | Lo que imprime | Archivo |
|---|---|---|
| 0-1 | `LISTA E4_mes_anterior de <mes>` | `E4_mes_anterior.csv`: el puntaje del mes anterior aplicado a los clientes que siguen. Es la de emergencia: siempre está. |
| ~8-9 | `LISTA E1_chico de <mes>` | `E1_chico.csv`: el chico (CE143), 10 semillas. Es el titular. |
| ~13-14 (puede pasar del 15) | `LISTA E3_grande de <mes>` y `LISTA E2_mediano de <mes>` | `E3_grande.csv`: el grande (GE53) solo, 5 semillas. `E2_mediano.csv`: el chico con los puestos 1.500-10.000 reordenados con el grande. |
| al final | `grande y retador de <mes>: el grande listo al minuto ...` y después `listo` | el mes terminó; ya se puede lanzar el siguiente |

   - Cada lista trae dos archivos:
     - **`<estrategia>.csv`**: los ids a contactar, uno por renglón, sin encabezado;
     - **`<estrategia>_prediccion.csv`**: `numero_de_cliente,Predicted` con 0/1 para cada cliente del mes.

     Se sube el que pida la plataforma.
   - Las cuatro usan el mismo corte, `round(0,028 · clientes)`, salvo E4, que deja afuera a los clientes nuevos. Si los
     clientes del mes se mueven más de 10 % contra el mes anterior, el corte pasa a 4.346.
   - `aula_estado/lista/lista_<mes>.csv` sigue siendo lo que recomiendan las reglas: normalmente E1; E4 si B2 o el reloj del
     minuto 13 lo pidieron.

5. **Elegir y subir.** Copiar la lista elegida a la carpeta de entregas y subirla, por ejemplo:

```bash
cp aula_estado/lista/202007/E1_chico.csv ~/entregas/
```

   Cambiar el nombre de la carpeta por el que se vaya a usar.

6. **Mirar el tablero:** `aula_estado/dashboard/tablero_<mes>.html`. Se regenera cuando llegan E2 y E3.

7. **Antes del mes siguiente**, la terminal A tiene que haber dicho `listo`.
   - Si el grande sigue corriendo cuando liberan el archivo nuevo, se decide ahí:
     - **esperar**: E2 y E3 de ese mes salen igual;
     - **cortarlo con Ctrl-C** en la terminal A: el mes queda con E1 y E4, sin E2 ni E3.
   - Si se lanza el mes nuevo antes, el `llega` nuevo no arranca y dice `hay otro llega corriendo`. Se lo vuelve a lanzar
     cuando el otro terminó o se cortó.
   - Mientras el grande corre, la Mac está ocupada: el chico del mes siguiente tardaría más si corrieran juntos.

### Qué mirar en el primer minuto

- **La lectura:** formato, columnas que faltan o sobran, `foto_mes`.
- **La estructura (B2):** filas y bajas aparentes contra el mes anterior.
  - Con **rojo por filas de menos**, la recomendación es E4 (`ENTREGA <mes>: el respaldo, ya`). Si después aparece
    `D1: la lista del titular salió al minuto ...`, la recomendación vuelve a E1.
  - Con **ids reasignados**, E4 no sirve (los ids no coinciden): va E1, entrenado sin los meses rotos.
- **El controlador:** `controlador <mes>: <color> · tipos · columnas · filas · vacios_ceros · drift`. Sólo avisa. El
  detalle está en `aula_estado/alertas/alertas_<mes>.json` y en la pestaña Detalles del tablero.
- **El parte de datos:** cuántas rojas. Ya se sabe que vienen:
  - las 32 de 202006;
  - las cajas "otras";
  - los cheques;
  - `ctrx_quarter` en baja.
- **ESCALA:** `ESCALA <mes>: ... se corrige`. El titular ya lo corrige; no hay que hacer nada.
  - Si corrigió algo que no debía, se relanza con `--sin-escala` (ver la sección 4).
- **Vacíos o ceros parciales en una variable importante (P-parcial).** Se relanza con `--anular var` (ver la sección 4)
  si se cumplen las dos cosas:
  - el parte dice `parcial a cero`, `parcial a vacío` o `barajada` en una de las 20 variables de más ganancia (pestaña
    Detalles, o `drift.importantes` en el JSON de alertas);
  - sube 10 puntos o más sobre su banda.

  En otra variable no se hace nada. En 202004 limpio aparecen 17 parciales naturales (cajas, cajeros), ninguno de las 20.

## 3. El reloj

| Minuto desde la liberación | Qué pasa |
|---|---|
| 0-1 | E4 lista |
| hasta 11 | normal (verde); E1 sale al ~8-9 |
| 11 a 13 | E1 tarde (amarillo). Sólo avisa: el mes siguiente va igual con 10 semillas |
| **13 sin E1** | `lista_<mes>.csv` pasa a ser E4 y lo avisa en grande. E1 sigue y, cuando sale, queda en `lista/<mes>/E1_chico.csv` |
| ~13-14 | E2 y E3. Con un mes pesado pueden pasar del 15: nada los corta |
| 15 | límite de subida. Si algo sigue corriendo, se decide: esperar o Ctrl-C |

## 4. Si hay que relanzar un mes

Por ejemplo: un reenvío, un archivo mal, `--anular` o `--sin-escala`.

1. Ctrl-C en la terminal A, si `llega` sigue corriendo.
2. `python aula/aula.py rehacer --mes <mes>`. Si el Ctrl-C ya lo deshizo, dice `nada que deshacer`.
3. `python aula/aula.py llega ARCHIVO --t0 HH:MM [--semillas N] [--anular var] [--sin-escala]`, **con la hora del primer
   archivo**.

Las semillas según cuándo se relanza:

| Relanzado antes del minuto | Con | Tarda |
|---|---|---|
| 4,4 | 10 semillas (sin `--semillas`) | 8,1 min con la lectura |
| 8,6 | `--semillas 5` | 3,9 min |
| 9,5 | `--semillas 3` | 3,0 min |
| 10,8 | `--semillas 1` | 1,7 min |
| después | E4 ya está en `lista/<mes>/` | — |

`--semillas` sólo vale para ese mes: el siguiente vuelve a 10.

- **Ctrl-C antes de que salga E1** deshace el mes. E4 queda.
- **Ctrl-C después de E1** (mientras corre el grande) deja el mes hecho, con E1 y E4.
- **Si la terminal se colgó y hubo que cerrarla:** `rehacer --mes <mes>`, o el próximo `llega`, limpia el mes a medias.

## 5. Comandos de emergencia (terminal B)

| Para | Comando |
|---|---|
| Ver qué listas hay del mes | `ls aula_estado/lista/<mes>/` |
| Que `lista_<mes>.csv` sea otra | `python aula/aula.py entregar --usar modelo\|retador\|grande\|respaldo --motivo "..."` (no hace falta si se sube directo desde `lista/<mes>/`) |
| Archivo con el mes mal puesto | `python aula/aula.py llega ARCHIVO --mes 202008 --t0 HH:MM` |
| Pasar variables a NA | `python aula/aula.py llega ARCHIVO --anular var1,var2 --t0 HH:MM` (después de `rehacer`) |
| ESCALA corrigió algo que no debía | `python aula/aula.py llega ARCHIVO --sin-escala --t0 HH:MM` (después de `rehacer`) |
| `llega` se cayó con un error | E4 está en `lista/<mes>/` (y en `lista_<mes>_respaldo.csv`); después se mira el error con calma |
| Falla la Mac | Plan B en la VM de Google (apagada, lista y probada): `zsh aula/vm/clase.sh ARCHIVO HH:MM` hace el mes entero y baja las listas a `~/listas_vm/<mes>/`. Ver `aula/vm/README.md` |

## Qué no se hace en clase

- No se cambia de modelo ni de corte.
- No se toca `aula_estado_202006`.
- No se lanzan dos `llega` a la vez sobre el mismo estado; el segundo igual no arranca.
