#!/bin/bash
# En la VM, después de preparar_vm.sh: mide cuánto tarda esta máquina con un mes de verdad (202004 sobre una copia del
# estado de prueba), con las semillas de la clase (10 el chico, 5 el grande). No toca aula_estado ni aula_estado_202006.
# Los segundos de cada renglón cuentan desde que arrancó `llega` (en clase se suma ~1 min de bajar y lanzar el archivo).
#   bash aula/vm/probar_vm.sh [SEMILLAS_CHICO] [SEMILLAS_GRANDE]
set -euo pipefail
cd ~/segundacompetencia
source ~/.venvs/dmeyf/bin/activate
S=${1:-10}
SG=${2:-5}
echo "== precalcular el estado de prueba (la primera vez ~2-3 min; después queda hecho y no cuenta en el mes)"
python aula/aula.py precalcular --estado aula_seco > /tmp/probar_pre.log 2>&1 \
  || { tail -20 /tmp/probar_pre.log; echo "*** precalcular falló"; exit 1; }
rm -rf aula_seco_prueba && cp -a aula_seco aula_seco_prueba
SG=$SG python - <<'PY'
import json
f = "aula_seco_prueba/config.json"; c = json.load(open(f)); import os; c["grande_semillas"] = int(os.environ["SG"]); json.dump(c, open(f, "w"), indent=1)
PY
echo "== llega 202004 con $S semillas en el chico y $SG en el grande"
echo 0 > /tmp/probar_pico
( p=0; while sleep 2; do u=$(free -m | awk '/Mem/ {print $3}'); [ "$u" -gt "$p" ] && p=$u && echo $p > /tmp/probar_pico; done ) &
MUESTRA=$!
trap 'kill $MUESTRA 2>/dev/null' EXIT
python aula/aula.py llega prueba/mes_202004.parquet --estado aula_seco_prueba --semillas $S > /tmp/probar_llega.log 2>&1 \
  || { tail -20 /tmp/probar_llega.log; echo "*** llega falló"; exit 1; }
grep -E "LISTA|variables de|entrenamiento|grande y retador|\] listo" /tmp/probar_llega.log || true
cp aula_seco_prueba/predicciones/grande_202004.log /tmp/probar_grande.log 2>/dev/null || true
grep -q "LISTA E3" /tmp/probar_llega.log || { echo "*** el grande no llegó; su log:"; tail -15 /tmp/probar_grande.log; }
echo "memoria máxima usada en la máquina: $(( $(cat /tmp/probar_pico) / 1024 )) GB de $(free -g | awk '/Mem/ {print $2}'); log entero en /tmp/probar_llega.log"
rm -rf aula_seco_prueba
