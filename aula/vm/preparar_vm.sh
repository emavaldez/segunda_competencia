#!/bin/bash
# En la VM (Debian 12, la imagen de Google por defecto): deja el aula lista en ~/segundacompetencia, como en la Mac.
#   bash preparar_vm.sh ~/aula_vm.tar      (nube.sh crear lo manda desde la Mac; también acepta gs://BUCKET/aula_vm.tar)
# Instala uv y Python 3.14 en el usuario (sin tocar el Python del sistema), el entorno ~/.venvs/dmeyf con
# aula/vm/requisitos.txt, baja y abre el paquete, vuelve a calcular fe_historico (precalcular) y deja la copia de trabajo
# aula_estado. Se puede correr dos veces: rehace lo que falte.
set -euo pipefail
ORIGEN=${1:?"falta el paquete: gs://BUCKET/aula_vm.tar o una ruta local"}
R=~/segundacompetencia
t0=$(date +%s)
paso() { echo "[$(( $(date +%s) - t0 ))s] $*"; }

SUDO=$([ "$(id -u)" = 0 ] || echo sudo)
if ! dpkg -s libgomp1 >/dev/null 2>&1; then
  paso "instalo libgomp1 (OpenMP: lo necesita LightGBM en Linux)"
  $SUDO apt-get update -qq && $SUDO apt-get install -y -qq libgomp1 >/dev/null
fi
# el reloj de la clase (--t0 HH:MM) es la hora de Argentina; la VM viene en UTC
grep -q "TZ=America/Argentina/Buenos_Aires" ~/.bashrc 2>/dev/null || echo 'export TZ=America/Argentina/Buenos_Aires' >> ~/.bashrc
export TZ=America/Argentina/Buenos_Aires

if ! command -v uv >/dev/null && [ ! -x ~/.local/bin/uv ]; then
  paso "instalo uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
fi
export PATH="$HOME/.local/bin:$PATH"

mkdir -p $R
if [ ! -f $R/COMMIT ]; then
  paso "bajo y abro el paquete"
  case "$ORIGEN" in
    gs://*) gcloud storage cp "$ORIGEN" /tmp/aula_vm.tar || exit 1; tar -xf /tmp/aula_vm.tar -C $R || exit 1; rm /tmp/aula_vm.tar ;;
    *) tar -xf "$ORIGEN" -C $R || exit 1 ;;
  esac
  # el código va en la raíz del repo, como en la Mac
  cp -a $R/codigo/. $R/ || exit 1
  rm -rf $R/codigo
fi
paso "código del commit $(cat $R/COMMIT)"

if [ ! -x ~/.venvs/dmeyf/bin/python ]; then
  paso "Python 3.14 y el entorno"
  uv python install 3.14 >/dev/null
  uv venv --python 3.14 ~/.venvs/dmeyf >/dev/null
fi
uv pip install --python ~/.venvs/dmeyf/bin/python -q -r $R/aula/vm/requisitos.txt
paso "entorno listo: $(~/.venvs/dmeyf/bin/python --version)"

cd $R
paso "precalcular las variables de las ventanas de 202007-09 (fe_historico)"
~/.venvs/dmeyf/bin/python aula/aula.py precalcular --estado aula_estado_202006 > /tmp/precalcular.log 2>&1 \
  || { tail -20 /tmp/precalcular.log; echo "*** precalcular falló (log entero en /tmp/precalcular.log)"; exit 1; }
grep -E "precalcular" /tmp/precalcular.log || true

paso "copia de trabajo aula_estado"
rm -rf aula_estado && cp -a aula_estado_202006 aula_estado
ls aula_estado/crudo | tail -1
paso "listo: cd ~/segundacompetencia && source ~/.venvs/dmeyf/bin/activate"
