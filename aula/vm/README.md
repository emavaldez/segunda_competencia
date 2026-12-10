# Plan B: el aula en una VM de Google

Sirve si en clase falla la Mac o su entorno. La VM corre lo mismo que la Mac: el mismo código, el mismo estado
preparado (`aula_estado_202006`) y las mismas versiones de pandas, numpy y LightGBM. Saca las mismas cuatro listas por
mes.

La VM ya está creada, preparada, probada y **apagada**. Apagada sólo cobra el disco. El proyecto es
`project-58a1b26e-66a5-4ef4-8cd`, la zona `southamerica-east1-b` (São Paulo) y la VM se llama `aula-planb`.

## En clase: un comando por mes

Desde la Mac, en la carpeta del repo:

```bash
zsh aula/vm/clase.sh ARCHIVO HH:MM
```

`HH:MM` es la hora en que se publicó el archivo, igual que el `--t0` de la hoja de clase. El comando hace todo esto:

1. Si la VM está apagada, la prende (~1 min).
2. Le manda el archivo.
3. Corre el mes y muestra la salida en vivo, la misma que en la Mac. Ctrl-C lo corta igual que en la Mac.
4. Va bajando las listas a `~/listas_vm/<mes>/` a medida que salen y avisa con `bajada a ~/listas_vm/: <mes>/E1_chico.csv`.
5. Deja la VM prendida para el mes siguiente.

Las opciones de `llega` se agregan al final, por ejemplo `zsh aula/vm/clase.sh ARCHIVO HH:MM --semillas 5`. Sin
opciones va igual que la Mac: 10 semillas en el chico y 5 en el grande. Además, `--grande N` cambia las semillas del
grande. A diferencia de `--semillas`, ese cambio queda para los meses siguientes. Los tiempos están en "Semillas en la VM".

**Si se corta la conexión** (el wifi), el mes sigue corriendo en la VM y el comando avisa. Para volver a verlo y seguir
bajando las listas:

```bash
zsh aula/vm/nube.sh seguir
```

**Para ganar el minuto de arranque**, se puede prender la VM al empezar la clase:

```bash
zsh aula/vm/nube.sh prender
```

**Al terminar la clase**, apagarla. Si nadie la apaga, se apaga sola 6 horas después del último mes.

```bash
zsh aula/vm/nube.sh apagar
```

### Si la Mac ya había procesado algún mes

La VM no lo tiene: su `aula_estado` llega hasta 202006. Hay dos caminos.

- Si la Mac todavía responde, desde la Mac (sube ~600 MB o más, según la conexión):

```bash
zsh aula/vm/nube.sh subir_estado
```

- Si no responde, hay que pasarle esos meses en orden con `clase.sh`, sin hora y con `--semillas 1` para que vaya
  rápido. Esos meses sólo hacen falta para que el estado quede al día, porque sus listas ya se entregaron desde la Mac.

### Sin la Mac

Se usa la consola de Google desde cualquier navegador: Compute Engine → VM `aula-planb` → Iniciar (si está apagada) → SSH.

1. Con el engranaje → "Subir archivo", se sube el archivo del mes. Queda en el home de la VM.
2. En la terminal del navegador (acepta las mismas opciones, por ejemplo `--semillas 5 --grande 3`):

```bash
bash ~/segundacompetencia/aula/vm/mes.sh ARCHIVO HH:MM
```

3. Con el engranaje → "Descargar archivo", se baja la lista con la ruta entera, por ejemplo
   `segundacompetencia/aula_estado/lista/202007/E1_chico.csv`.

### Lo demás

Para todo lo demás, una terminal en la VM:

```bash
zsh aula/vm/nube.sh entrar
```

Una vez adentro:

```bash
cd ~/segundacompetencia && source ~/.venvs/dmeyf/bin/activate
```

Después, los comandos de la hoja de clase (`rehacer`, `entregar`...), igual que en la Mac.

Las listas de la VM pueden diferir en unos pocos clientes de las que habría sacado la Mac, porque LightGBM corre en otro
procesador. Si el código del aula cambia, se manda a la VM:

```bash
zsh aula/vm/nube.sh actualizar
```

## Semillas en la VM

La VM es más lenta que la Mac: tarda ~1,7 veces más. Medido con 202004, en minutos desde que arranca `llega`:

| Semillas (chico / grande) | Opciones | E4 | E1 | E3 y E2 | Memoria |
|---|---|---|---|---|---|
| 10 / 5, como la Mac | ninguna | 0 | 14,1 | 23,4 | 57 GB de 188 |
| 5 / 3 | `--semillas 5 --grande 3` | 0 | 7,5 | 13,4 | |
| 1 / 1 | `--semillas 1 --grande 1` | 0 | 2,3 | 5,5-6,1 | |

Hay que sumar ~0,5 min para mandar el archivo, y ~0,5 min más si la VM estaba apagada. Con 5/3, la VM anda como la Mac
con 10/5 (E1 ~8 min, E3 ~13-14).

## Qué se probó en la VM

- **Arranque:** el comando de la clase prendió la VM apagada (~30 s) y le mandó el archivo.
- **Un mes completo:** corrió con la salida en vivo y bajó cada lista a la Mac ~10 s después de salir.
- **Corte de conexión:** con el SSH cortado a la mitad, el mes siguió en la VM, el comando avisó, y `seguir` lo volvió a
  mostrar y bajó las listas que faltaban.
- **Ctrl-C:** a mitad del entrenamiento, deshizo el mes como en la Mac. Quedó E4 y ningún proceso colgado.
- **Sin cambios en la clase:** después de las pruebas, `aula_estado` sigue en 202006, sin meses agregados.

## Después de la clase

Borrar la VM con su disco (y el bucket, si se creó). Apagada igual cobra el disco.

```bash
zsh aula/vm/nube.sh borrar
```

## Memoria

Medido en la Mac con 202004: el chico con 10 semillas llega a 48 GB y el grande con 5 a 52 GB. El grande corre mientras
el proceso del chico sigue vivo. Linux no comprime la memoria como la Mac: cuando no le alcanza, mata el proceso. En un
Linux de 30 GB el grande murió aun con una semilla. Por eso la VM tiene 192 GB. No achicarla.

## Costos (aproximados, precios de lista de São Paulo)

| Qué | Cuánto |
|---|---|
| VM prendida (N2 a medida, 24 CPUs, 192 GB) | ~USD 2,5 por hora |
| Disco SSD de 100 GB (prendida o apagada) | ~USD 0,9 por día |

## Cómo se armó (para rehacerla de cero)

```bash
zsh aula/vm/empaquetar.sh
```

```bash
zsh aula/vm/nube.sh crear
```

```bash
zsh aula/vm/nube.sh probar 10 5
```

```bash
zsh aula/vm/nube.sh apagar
```

- `empaquetar.sh` arma `~/aula_vm/aula_vm.tar`: el código, el dataset hasta 202006, el estado sin `fe_historico/` y un
  estado de prueba. Tiene datos de clientes: no va a git.
- `crear` crea la VM, le manda el paquete por `scp` y corre `preparar_vm.sh`, que hace todo esto (~10 min):
  - instala libgomp1, uv, Python 3.14 y los paquetes de `requisitos.txt`;
  - desempaqueta el paquete;
  - precalcula `fe_historico/`;
  - deja la copia de trabajo `aula_estado`;
  - pone la hora de Argentina.
- `probar` mide un mes (202004 sobre una copia del estado de prueba) y la memoria que usa.
