#!/bin/zsh
# Plan B en Google Cloud, desde la Mac (o cualquier compu con gcloud). Todo lo que cobra pasa por acá.
#   zsh aula/vm/clase.sh ARCHIVO HH:MM [opciones de llega]   EL COMANDO DE LA CLASE: prende la VM si hace falta, le manda
#       el archivo, corre el mes (se ve en vivo; Ctrl-C lo corta como en la Mac) y va bajando las listas a ~/listas_vm/<mes>/
#       a medida que salen. La VM queda prendida para el mes siguiente y se apaga sola a las 6 h del último mes.
#   zsh aula/vm/nube.sh seguir     si se cortó la conexión en medio de un mes: lo vuelve a mostrar y sigue bajando listas
#   zsh aula/vm/nube.sh crear      crea la VM, le manda ~/aula_vm/aula_vm.tar y la prepara (preparar_vm.sh): ~15 min
#   zsh aula/vm/nube.sh probar     mide cuánto tarda la VM con un mes (probar_vm.sh)
#   zsh aula/vm/nube.sh apagar     la apaga: queda lista y sólo cobra el disco
#   zsh aula/vm/nube.sh prender    la prende (~1 min) para usarla en clase
#   zsh aula/vm/nube.sh entrar     abre una terminal en la VM
#   zsh aula/vm/nube.sh actualizar  manda a la VM el código del commit actual (si cambió después de empaquetar)
#   zsh aula/vm/nube.sh subir_estado  reemplaza el aula_estado de la VM por el de la Mac (sin fe_historico/: queda el de
#                                     la VM): para seguir en la VM los meses que ya hizo la Mac (~600 MB o más)
#   zsh aula/vm/nube.sh subir_archivo ARCHIVO     manda el archivo del mes a aula_estado/entrada/ de la VM
#   zsh aula/vm/nube.sh bajar_listas MES          trae aula_estado/lista/MES/ a ~/listas_vm/MES/
#   zsh aula/vm/nube.sh borrar     borra la VM con su disco (después de la clase) y el bucket de datos, si sigue
set -euo pipefail
PROYECTO=${PROYECTO:-project-58a1b26e-66a5-4ef4-8cd}
ZONA=${ZONA:-southamerica-east1-b}
NOMBRE=${NOMBRE:-aula-planb}
# 24 CPUs es el tope de la cuenta (CPUS_ALL_REGIONS); C3 tiene 18, así que va N2 a medida: 24 CPUs y 192 GB. Medido en
# la Mac (202004): el chico con 10 semillas llega a 48 GB y el grande con 5 a 52 GB, y el grande corre mientras
# el proceso del chico sigue vivo. Linux no comprime memoria como la Mac: sin margen, mata el proceso.
TIPO=${TIPO:-n2-custom-24-196608}
BUCKET=${BUCKET:-gs://${PROYECTO}-aula-planb}
G=(--project $PROYECTO --zone $ZONA)
VM_DIR=${0:A:h}            # aula/vm (dentro de una función, $0 es el nombre de la función)
REPO=${VM_DIR:h:h}

# el paquete va directo de la Mac a la VM (~2 min): bajarlo de un bucket necesitaría darle permisos a la VM
preparar() {
  gcloud compute scp $G $VM_DIR/preparar_vm.sh ~/aula_vm/aula_vm.tar ${NOMBRE}:
  gcloud compute ssh $G $NOMBRE --command "bash ~/preparar_vm.sh ~/aula_vm.tar && rm ~/aula_vm.tar"
}

case ${1:-} in
  crear)
    gcloud compute instances create $NOMBRE $G --machine-type $TIPO --image-family debian-12 \
      --image-project debian-cloud --boot-disk-size 100GB --boot-disk-type pd-ssd --scopes storage-ro
    echo "esperando que arranque ssh..."; sleep 30
    until gcloud compute ssh $G $NOMBRE --command true; do sleep 10; done
    preparar ;;
  preparar) preparar ;;
  probar)
    gcloud compute ssh $G $NOMBRE --command "bash ~/segundacompetencia/aula/vm/probar_vm.sh ${2:-10} ${3:-5}" ;;
  clase|seguir)
    if [ $1 = clase ]; then
      A=${2:?"falta el archivo del mes"}; shift 2
      [ -f "$A" ] || { echo "*** no existe $A"; exit 1; }
    fi
    E=${ESTADO:-aula_estado}
    if [ "$(gcloud compute instances describe $NOMBRE $G --format='value(status)')" != RUNNING ]; then
      echo "== prendo la VM"; gcloud compute instances start $NOMBRE $G --quiet
    fi
    until gcloud compute ssh $G $NOMBRE --command true < /dev/null 2>/dev/null; do sleep 5; done
    # red de seguridad: si nadie la apaga, se apaga sola 6 h después del último mes (apagada = sólo cobra el disco)
    gcloud compute ssh $G $NOMBRE --command "sudo shutdown --no-wall -h +360 2>/dev/null; rm -f /tmp/bajar_marca" < /dev/null 2>/dev/null || true
    if [ -n "${A:-}" ]; then
      echo "== mando $A"
      gcloud compute scp $G "$A" ${NOMBRE}:segundacompetencia/$E/entrada/
    fi
    mkdir -p ~/listas_vm
    bajar() {   # nunca falla: con set -e, un "no hay nada nuevo" mataría la vuelta de bajadas
      { gcloud compute ssh $G $NOMBRE --command "cd ~/segundacompetencia/$E/lista 2>/dev/null || exit 0
        m=\$(ls -td 2?????/ 2>/dev/null | head -1); [ -n \"\$m\" ] || exit 0
        touch /tmp/bajar_nueva
        if [ -e /tmp/bajar_marca ]; then f=\$(find \$m -type f -newer /tmp/bajar_marca); else f=\$(find \$m -type f); fi
        mv /tmp/bajar_nueva /tmp/bajar_marca
        [ -z \"\$f\" ] || tar -cf - \$f" < /dev/null 2>/dev/null | tar -xvf - -C ~/listas_vm 2>&1 | grep "^x .*/E[0-9]_[a-z_]*\.csv$" | grep -v _prediccion | sed "s|^x |        bajada a ~/listas_vm/: |"; } || true
    }
    ( sleep 20; while true; do bajar; sleep 20; done ) &
    BAJADOR=$!
    trap 'kill $BAJADOR 2>/dev/null' EXIT
    if [ -n "${A:-}" ]; then
      gcloud compute ssh $G $NOMBRE --ssh-flag=-t --command "ESTADO=$E bash ~/segundacompetencia/aula/vm/mes.sh $E/entrada/${(q)${A:t}} ${(j: :)${(q)@}}" || true
    else
      gcloud compute ssh $G $NOMBRE --ssh-flag=-t --command "ESTADO=$E bash ~/segundacompetencia/aula/vm/mes.sh --seguir" || true
    fi
    kill $BAJADOR 2>/dev/null || true; sleep 1; bajar
    if gcloud compute ssh $G $NOMBRE --command 'kill -0 $(cat ~/vm_logs/actual.pid) 2>/dev/null' < /dev/null 2>/dev/null; then
      echo "*** se cortó la conexión, pero el mes sigue corriendo en la VM. Para volver a verlo y seguir bajando las listas:"
      echo "    zsh aula/vm/nube.sh seguir"
    else
      echo "== listas en ~/listas_vm/ ($(ls -t ~/listas_vm | head -1) es el último mes). La VM sigue prendida para el mes siguiente;"
      echo "   al final de la clase: zsh aula/vm/nube.sh apagar  (si no, se apaga sola a las 6 h)"
    fi ;;
  apagar)   gcloud compute instances stop $NOMBRE $G ;;
  prender)  gcloud compute instances start $NOMBRE $G ;;
  entrar)   gcloud compute ssh $G $NOMBRE ;;
  actualizar)
    git -C $REPO archive HEAD | gcloud compute ssh $G $NOMBRE \
      --command "tar -x -C ~/segundacompetencia && echo código al día: $(git -C $REPO rev-parse --short HEAD)" ;;
  subir_estado)
    COPYFILE_DISABLE=1 tar --no-mac-metadata --no-xattrs --exclude fe_historico --exclude llega.pid \
      -cf - -C ~/segundacompetencia aula_estado | gcloud compute ssh $G $NOMBRE --command "set -e; cd ~/segundacompetencia
      rm -rf nuevo && mkdir nuevo && tar -x -C nuevo
      mv aula_estado/fe_historico nuevo/aula_estado/ && rm -rf aula_estado && mv nuevo/aula_estado aula_estado && rmdir nuevo
      echo el estado de la VM llega hasta \$(ls aula_estado/crudo | tail -1)" ;;
  subir_archivo)
    gcloud compute scp $G "${2:?falta el archivo}" ${NOMBRE}:segundacompetencia/aula_estado/entrada/ ;;
  bajar_listas)
    mkdir -p ~/listas_vm
    gcloud compute scp $G --recurse ${NOMBRE}:segundacompetencia/aula_estado/lista/${2:?falta el mes} ~/listas_vm/ ;;
  borrar)
    gcloud compute instances delete $NOMBRE $G --quiet
    gcloud storage rm --recursive $BUCKET 2>/dev/null || true ;;
  *) sed -n 2,18p $0; exit 1 ;;
esac
