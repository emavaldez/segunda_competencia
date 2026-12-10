#!/bin/zsh
# El comando de la clase en la VM de Google: zsh aula/vm/clase.sh ARCHIVO HH:MM [opciones de llega]. Ver nube.sh y README.md.
exec zsh ${0:A:h}/nube.sh clase "$@"
