#!/bin/bash
# Песочница для живых прогонов обвязок (Linux, WSL): команда видит только папку прогона и программы стенда.
#
#   sandbox.sh <папка прогона> <папка программ> <команда...>
#
# Внутри: папка прогона — /mnt/run (запись), программы — /mnt/tools (только чтение), текущая папка — /mnt/run/work.
# Закрыто: диски Windows (/mnt/c и другие), домашняя папка, /tmp хозяина, взаимодействие WSL с Windows,
# чужие процессы (своё пространство PID: сигнал наружу послать нельзя). Сеть общая: нужен счётчик на 127.0.0.1.
# Права администратора не нужны: используются пространства имён пользователя.
set -e
RUN=$(readlink -f "$1"); TOOLS=$(readlink -f "$2"); shift 2
[ -d "$RUN/work" ] || { echo "нет папки $RUN/work" >&2; exit 2; }
exec unshare --user --map-root-user --mount --pid --fork --mount-proc --kill-child /bin/bash -c '
set -e
RUN="$1"; TOOLS="$2"; shift 2
mount -t tmpfs -o size=16m,mode=755 tmpfs /mnt
mkdir -p /mnt/run /mnt/tools
mount --bind "$RUN" /mnt/run
mount --bind "$TOOLS" /mnt/tools
mount -o remount,bind,ro /mnt/tools
mount -t tmpfs -o size=8m,mode=755 tmpfs /home
mount -t tmpfs -o size=2g,mode=1777 tmpfs /tmp
mount -t tmpfs -o size=64m,mode=1777 tmpfs /var/tmp
mount -t tmpfs -o size=8m,mode=755 tmpfs /run
mkdir -p /mnt/run/home
cd /mnt/run/work
exec env -i PATH=/mnt/tools/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    HOME=/mnt/run/home USER=bench LOGNAME=bench SHELL=/bin/bash LANG=C.UTF-8 LC_ALL=C.UTF-8 TERM=dumb TMPDIR=/tmp \
    "$@"
' sandbox "$RUN" "$TOOLS" "$@"
