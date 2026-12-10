#!/bin/zsh
# En la Mac, antes de la clase: arma ~/aula_vm/aula_vm.tar con lo que la VM necesita y que no está en git:
#   codigo/                  el repo en el commit actual (git archive)
#   datos/                   el dataset hasta 202006 (lo único que el aula lee de él es el esquema)
#   aula_estado_202006/      el estado preparado, sin fe_historico/ (la VM lo vuelve a calcular con `precalcular`)
#   aula_seco/               el estado de prueba (hasta 202003), sin fe_historico/, para medir tiempos
#   prueba/mes_202004.parquet  el mes con que se mide la VM
# Tiene ids de clientes: no va a git. Uso: zsh aula/vm/empaquetar.sh
set -euo pipefail
R=~/segundacompetencia
D=~/aula_vm
rm -rf $D/arbol && mkdir -p $D/arbol/{codigo,datos,prueba}
cd $R
git archive HEAD | tar -x -C $D/arbol/codigo
rsync -a --exclude fe_historico aula_estado_202006/ $D/arbol/aula_estado_202006/
rsync -a --exclude fe_historico aula_seco/ $D/arbol/aula_seco/
mkdir -p $D/arbol/aula_estado_202006/fe_historico $D/arbol/aula_seco/fe_historico
~/.venvs/dmeyf/bin/python - <<PY
import pyarrow.parquet as pq, pyarrow.dataset as ds
d = ds.dataset("$R/datos/competencia_02_crudo.parquet")
t = d.to_table(filter=ds.field("foto_mes") <= 202006)
pq.write_table(t, "$D/arbol/datos/competencia_02_crudo.parquet", compression="zstd")
m = d.to_table(filter=ds.field("foto_mes") == 202004)
m = m.drop([c for c in m.column_names if c.startswith("clase")])
pq.write_table(m, "$D/arbol/prueba/mes_202004.parquet", compression="zstd")
print(f"dataset hasta 202006: {t.num_rows:,} filas; prueba 202004: {m.num_rows:,}")
PY
git rev-parse --short HEAD > $D/arbol/COMMIT
# sin la metadata de macOS: si no, Linux ve un ._<archivo> por cada archivo (el parte se cae con ._201906.parquet)
COPYFILE_DISABLE=1 tar --no-mac-metadata --no-xattrs -cf $D/aula_vm.tar -C $D/arbol .
python3 -c "import tarfile, sys; n = sum('/._' in m.name for m in tarfile.open('$D/aula_vm.tar')); sys.exit(f'{n} archivos ._ en el paquete') if n else None"
rm -rf $D/arbol
ls -lh $D/aula_vm.tar
