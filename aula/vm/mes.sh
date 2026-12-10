#!/bin/bash
# En la VM: un mes de la clase. Mueve el archivo a aula_estado/entrada/ (si no está ahí) y lanza `llega` aparte de la
# conexión: si se corta el ssh (el wifi del aula), el mes sigue. Muestra la salida en vivo; Ctrl-C corta el mes como en
# la Mac (le manda Ctrl-C a llega y al grande, y llega deshace el mes).
#   bash ~/segundacompetencia/aula/vm/mes.sh ARCHIVO [HH:MM] [--grande N] [opciones de llega: --semillas N, --anular a,b...]
#   bash ~/segundacompetencia/aula/vm/mes.sh --seguir      vuelve a mostrar el mes que está corriendo
# --grande N cambia las semillas del grande en aula_estado/config.json: vale para este mes y los siguientes.
# Sin --semillas usa ~/semillas_vm si existe (si no, las de siempre: 10). Lo llama clase.sh desde la Mac; también sirve a
# mano desde la consola SSH del navegador si la Mac no está.
set -euo pipefail
export TZ=America/Argentina/Buenos_Aires
cd ~/segundacompetencia
source ~/.venvs/dmeyf/bin/activate
E=${ESTADO:-aula_estado}
L=~/vm_logs
mkdir -p $L

mirar() {   # muestra el log hasta que termina llega; Ctrl-C corta el mes
  local pid=$1 log=$2
  trap 'echo; echo "== Ctrl-C: corto el mes (llega lo deshace; esperá a que termine)"; kill -INT -- -'"$pid"' 2>/dev/null || true' INT
  tail -n +1 -f --pid="$pid" "$log" || true
  while kill -0 "$pid" 2>/dev/null; do tail -n 0 -f --pid="$pid" "$log" || true; done
  trap - INT
}

if [ "${1:-}" = "--seguir" ]; then
  pid=$(cat $L/actual.pid 2>/dev/null || true)
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then mirar "$pid" "$(readlink -f $L/actual.log)"
  else echo "== no hay ningún mes corriendo. El final del último:"; tail -n 5 $L/actual.log 2>/dev/null || true; fi
  exit 0
fi

A=${1:?"falta el archivo del mes"}; shift
T0=(); RESTO=(); SEM=(--semillas "$(cat ~/semillas_vm 2>/dev/null || echo 10)")
if [ $# -gt 0 ] && [[ $1 =~ ^[0-9]{1,2}:[0-9]{2}(:[0-9]{2})?$ ]]; then T0=(--t0 "$1"); shift; fi
while [ $# -gt 0 ]; do
  case $1 in
    --grande) python -c "import json, sys; f = sys.argv[1]; c = json.load(open(f)); c['grande_semillas'] = int(sys.argv[2]); json.dump(c, open(f, 'w'), indent=1)" "$E/config.json" "$2"
              echo "== el grande va con $2 semillas desde este mes ($E/config.json)"; shift 2 ;;
    --semillas) SEM=(--semillas "$2"); shift 2 ;;
    *) RESTO+=("$1"); shift ;;
  esac
done
[ -f "$A" ] || [ ! -f "$E/entrada/$(basename "$A")" ] || A="$E/entrada/$(basename "$A")"
[ -f "$A" ] || [ ! -f ~/"$(basename "$A")" ] || A=~/"$(basename "$A")"
[ -f "$A" ] || { echo "*** no encuentro $A (ni en $E/entrada/ ni en el home)"; exit 1; }
mkdir -p "$E/entrada"
if [ "$(cd "$(dirname "$A")" && pwd)" != "$(cd "$E/entrada" && pwd)" ]; then mv "$A" "$E/entrada/"; A="$E/entrada/$(basename "$A")"; fi
log=$L/llega_$(date +%m%d_%H%M%S).log
echo "== $(hostname), $(date +%H:%M:%S): llega $A ${T0[*]} ${SEM[*]} ${RESTO[*]}   (log: $log)"
# un proceso en segundo plano de bash arranca con Ctrl-C ignorado: env lo devuelve, para que Ctrl-C le llegue a llega
setsid nohup env --default-signal=INT python aula/aula.py llega "$A" --estado "$E" "${T0[@]}" "${SEM[@]}" "${RESTO[@]}" > "$log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > $L/actual.pid
ln -sf "$log" $L/actual.log
mirar "$pid" "$log"
