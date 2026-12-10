# Guía rápida de clase

Todo se corre desde la carpeta del repo, con el entorno activado. La hoja completa está en
[`HOJA_DE_CLASE.md`](HOJA_DE_CLASE.md).

## Antes de empezar

```bash
source ~/.venvs/dmeyf/bin/activate
pgrep -fl "aula.py|grande_mes"     # tiene que salir vacío
ls aula_estado/crudo | tail -1     # 202006.parquet, o el último mes ya procesado
caffeinate -dis &
```

## Cada mes

```bash
cp ~/Downloads/202007.csv aula_estado/entrada/
python aula/aula.py llega aula_estado/entrada/202007.csv --t0 HH:MM
ls aula_estado/lista/202007/       # E4 al minuto 0-1, E1 al ~8-9, E3 y E2 al ~13-14
open aula_estado/dashboard/tablero.html
```

- **Qué se sube:** `lista/<mes>/E1_chico.csv` (los ids) o `E1_chico_prediccion.csv` (0/1 por cliente), según lo que
  pida la plataforma.
- **El mes siguiente** se lanza cuando la terminal dijo `listo`.

## Alertas: qué se corrige solo

| Alerta | Qué hace el pipeline | Qué hacés vos |
|---|---|---|
| Variable rota entera (toda en cero o vacía) | la completa con el último mes sano del cliente | nada |
| Salto de escala o de unidad en montos (`ESCALA ... se corrige`) | divide por el factor | nada. Si corrigió algo que no debía, relanzar con `--sin-escala` |
| Filas de menos o bajas falsas (B2 en rojo) | recomienda E4 al minuto 0, y vuelve a E1 si E1 sale antes del minuto 13 | nada |
| Ids reasignados | E1 entrena sin los meses rotos | nada; no subir E4 |
| Columnas que faltan o sobran | las que faltan quedan vacías; las que sobran se descartan | nada |
| Controlador (tipos, filas, vacíos, drift) | sólo avisa | mirar |
| Parciales a cero o vacío, barajada, constante, signo, valores raros | sólo avisa e imprime el comando sugerido | relanzar con `--anular var` **sólo si** la variable está entre las 20 de más ganancia (pestaña Detalles del tablero, o `drift.importantes` en `alertas/alertas_<mes>.json`). En los parciales, además, tiene que subir 10 puntos o más sobre su banda |

## Cómo hacer un cambio: relanzar un mes

1. Si `llega` sigue corriendo: Ctrl-C en su terminal.
2. Deshacer el mes:

```bash
python aula/aula.py rehacer --mes 202007
```

3. Relanzar con el cambio y **con la hora del primer archivo**:

```bash
python aula/aula.py llega aula_estado/entrada/202007.csv --t0 HH:MM --anular var1,var2
```

En lugar de `--anular` puede ir `--sin-escala`.

**Semillas según el minuto en que se relanza:**

| Hasta el minuto | Opción |
|---|---|
| 4,4 | sin `--semillas` (10) |
| 8,6 | `--semillas 5` |
| 9,5 | `--semillas 3` |
| 10,8 | `--semillas 1` |
| después | subir E4 |

`rehacer` sólo deshace el último mes. Para rehacer uno anterior, primero hay que deshacer los que vinieron después.

## Si algo se cae

| Pasa | Qué hacer |
|---|---|
| `llega` se cortó con un error | subir `aula_estado/lista/<mes>/E4_mes_anterior.csv`. El error se mira después |
| Dice `hay otro llega corriendo` | esperar el `listo`, o Ctrl-C en la otra terminal |
| La terminal se colgó o se cerró | `python aula/aula.py rehacer --mes <mes>` y relanzar |
| El archivo trae el mes mal puesto | `python aula/aula.py llega ARCHIVO --mes 202008 --t0 HH:MM` |
| Llega de nuevo un mes ya procesado (reenvío) | `llega` no lo reprocesa: lo compara y lo anota. Para usarlo: `rehacer --mes <mes>` y `llega` con el archivo nuevo |
| Cambiar la lista recomendada | `python aula/aula.py entregar --usar retador\|grande\|respaldo\|modelo --motivo "..."` |
| Un formato que no lee (`.bz2`, `.xz`, `.tar.gz`, `.xlsx`) | convertirlo y lanzar lo que sale (ver abajo) |
| Falla la Mac | plan B en la VM: `zsh aula/vm/clase.sh ARCHIVO HH:MM`. Las listas bajan a `~/listas_vm/<mes>/` |
| Se cortó la conexión con la VM | `zsh aula/vm/nube.sh seguir` |
| Terminó la clase y se usó la VM | `zsh aula/vm/nube.sh apagar`, y después `zsh aula/vm/nube.sh borrar` |

**Convertir un formato que no lee:**

```bash
bunzip2 -k ARCHIVO.csv.bz2
```

```bash
xz -dk ARCHIVO.csv.xz
```

```bash
tar -xzf ARCHIVO.tar.gz -C aula_estado/entrada/
```

```bash
python -c "import pandas as pd; pd.read_excel('ARCHIVO.xlsx').to_csv('aula_estado/entrada/202007.csv', index=False)"
```

## Qué no se hace

- Cambiar de modelo o de corte.
- Tocar `aula_estado_202006`.
- Lanzar dos `llega` a la vez.
