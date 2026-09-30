#!/usr/bin/env bash
# ============================================================================
# e2k_isa_detect.sh — под какую ISA Эльбруса собирать (-march=elbrus-vN)
# ============================================================================
# Используют:
#   * scripts/build-elbrus.sh — через `source`: detect_e2k_march,
#     e2k_detect_explain, e2k_cc_is_e2k;
#   * cmake/toolchains/e2k-elbrus.cmake — запуском
#     `CC=<компилятор> bash e2k_isa_detect.sh --march [--no-host]`.
# Самопроверка на подставных строках: scripts/test_e2k_isa_detect.sh
# (CTest e2k_isa_detect_selftest).
#
# Цель: бинарник обязан исполняться на машине сборки — на E2S (Эльбрус-4С,
# ISA v3) прежний дефолт -march=elbrus-v4 давал «cannot execute binary file»
# уже на gtest discovery, — и при этом не терять ISA хоста (на 8C2 v4 вместо
# v5 выключал qpmaddubsh: TP-4 qwen3-4b 11.4 → 5.0 tok/s).
#
# Источники:
#   1. Компилятор: макрос __iset__ из `cc -dM -E -` — ISA, под которую LCC
#      генерирует код по умолчанию (у нативного LCC — ISA его системы);
#      запасной — `cc --version`: «lcc:1.26.25:…:e2k-v3-linux» (ISA) или
#      «lcc:1.29.16:…:e2k-8c2-linux» (модель). Имя компилятора роли не играет:
#      на E2S LCC стоит как gcc/g++-9, отдельного lcc нет.
#   2. Процессор хоста: «model name» из /proc/cpuinfo, иначе «Model name» /
#      «Имя модели» из lscpu — имена ядра Linux (E2S, E8C, E8C2, E16C …)
#      или названия («Эльбрус-8СВ»).
# Известны оба — берётся меньшая ISA (исполнимость на хосте важнее);
# известен один — он; ни одного — пусто: -march не передаём, действует
# умолчание компилятора (нативный компилятор генерирует исполнимый здесь код).
#
# ISA по моделям (МЦСТ): v2 — Эльбрус-2С+ (ядро Linux: ES2);
# v3 — Эльбрус-4С (E2S); v4 — 8С (E8C), 1С+ (E1C+); v5 — 8СВ (E8C2);
# v6 — 16С (E16C), 12С (E12C), 2С3 (E2C3). Неизвестная модель — не выводим.
#
# Все функции возвращают 0 и при неудаче печатают пусто: build-elbrus.sh
# работает под `set -euo pipefail`, неизвестная модель или сломанный
# компилятор не должны обрывать сборку. Конвейеров с ранним выходом читателя
# (head, grep -q, sed q) нет: под pipefail SIGPIPE писателя = сбой.
# ============================================================================

# ISA по имени модели: печатает N или ничего. Сравнение по ЦЕЛОМУ имени после
# нормализации (верхний регистр, кириллица → латиница, без «Эльбрус-»/
# «Elbrus-», без ведущей E перед цифрой): E2C3 (v6) не путается с E2C,
# E8C2 (v5) — с E8C.
e2k_iset_from_model() {
    local m
    m="$(printf '%s' "${1:-}" \
        | sed -e 's/Эльбрус-//g; s/ЭЛЬБРУС-//g; s/эльбрус-//g; s/Эльбрус //g' \
              -e 's/С/C/g; s/с/C/g; s/В/B/g; s/в/B/g; s/М/M/g; s/м/M/g' \
        | tr 'a-z' 'A-Z' | tr -d ' \t\r')" || m=""
    m="${m#ELBRUS-}"
    case "$m" in E[0-9]*) m="${m#E}" ;; esac
    case "$m" in
        ES2|2C+|2CM)    echo 2 ;;
        2S|4C)          echo 3 ;;
        8C|1C+|1CP)     echo 4 ;;
        8C2|8CB|8SV)    echo 5 ;;
        16C|12C|2C3)    echo 6 ;;
    esac
    return 0
}

# __iset__ из вывода `cc -dM -E -` (stdin): печатает N или ничего.
e2k_iset_from_cc_macros() {
    sed -n 's/^#define[[:space:]][[:space:]]*__iset__[[:space:]][[:space:]]*\([0-9][0-9]*\).*$/\1/p' \
        | sed -n '1p'
    return 0
}

# ISA из строки `cc --version` ($1): «…e2k-vN-…» или «…e2k-<модель>-…».
e2k_iset_from_cc_version() {
    local t="${1:-}" rest
    case "$t" in
        *e2k-v[0-9]*)
            rest="${t##*e2k-v}"; rest="${rest%%[!0-9]*}"
            if [ -n "$rest" ]; then echo "$rest"; fi ;;
        *e2k-*)
            rest="${t##*e2k-}"; e2k_iset_from_model "${rest%%-*}" ;;
    esac
    return 0
}

# «model name» из /proc/cpuinfo (stdin).
e2k_model_from_cpuinfo() {
    awk -F: '/^model name[ \t]*:/ && !done { v = $2; sub(/^[ \t]+/, "", v); sub(/[ \t\r]+$/, "", v); print v; done = 1 }'
    return 0
}

# «Model name» / «Имя модели» из вывода lscpu (stdin).
e2k_model_from_lscpu() {
    awk -F: '/^(Model name|Имя модели)[ \t]*:/ && !done { v = $2; sub(/^[ \t]+/, "", v); sub(/[ \t\r]+$/, "", v); print v; done = 1 }'
    return 0
}

# --- чтение источников (самопроверка подменяет эти функции или задаёт
#     PT_E2K_TEST_HOST_MODEL — модель процессора «хоста» вместо настоящей) ---
_e2k_read_cc_macros() {
    local out
    out="$("$1" -dM -E - </dev/null 2>/dev/null)" || out=""
    if [ -z "$out" ]; then out="$("$1" -dM -E -x c /dev/null </dev/null 2>/dev/null)" || out=""; fi
    printf '%s\n' "$out"
    return 0
}
_e2k_read_cc_version() {
    "$1" --version </dev/null 2>/dev/null || true
}
_e2k_read_cpuinfo() {
    if [ -n "${PT_E2K_TEST_HOST_MODEL+x}" ]; then
        printf 'model name\t: %s\n' "$PT_E2K_TEST_HOST_MODEL"
    else
        cat /proc/cpuinfo 2>/dev/null || true
    fi
}
_e2k_read_lscpu() {
    if [ -n "${PT_E2K_TEST_HOST_MODEL+x}" ]; then return 0; fi
    LC_ALL=C lscpu 2>/dev/null || true
}

# ISA компилятора $1: печатает N или ничего.
e2k_cc_iset() {
    local cc="${1:-}" iset="" out=""
    if [ -z "$cc" ]; then return 0; fi
    iset="$(_e2k_read_cc_macros "$cc" | e2k_iset_from_cc_macros)" || iset=""
    if [ -z "$iset" ]; then
        out="$(_e2k_read_cc_version "$cc" | sed -n '/e2k-/p' | sed -n '1p')" || out=""
        iset="$(e2k_iset_from_cc_version "$out")" || iset=""
    fi
    if [ -n "$iset" ]; then echo "$iset"; fi
    return 0
}

# Модель процессора этой машины (или пусто).
e2k_host_model() {
    local model=""
    model="$(_e2k_read_cpuinfo | e2k_model_from_cpuinfo)" || model=""
    if [ -z "$model" ]; then model="$(_e2k_read_lscpu | e2k_model_from_lscpu)" || model=""; fi
    if [ -n "$model" ]; then echo "$model"; fi
    return 0
}

# ISA для сборки на этой машине: печатает N или ничего.
#   $1 — компилятор C (по умолчанию $CC); $2 — 0: без учёта процессора хоста
#   (кросс-сборка: хост не целевая машина).
e2k_detect_iset() {
    local cc="${1:-${CC:-}}" use_host="${2:-1}" cc_iset="" host_iset=""
    cc_iset="$(e2k_cc_iset "$cc")" || cc_iset=""
    if [ "$use_host" != 0 ]; then
        host_iset="$(e2k_iset_from_model "$(e2k_host_model)")" || host_iset=""
    fi
    if [ -n "$cc_iset" ] && [ -n "$host_iset" ]; then
        if [ "$host_iset" -lt "$cc_iset" ]; then echo "$host_iset"; else echo "$cc_iset"; fi
    elif [ -n "$cc_iset" ]; then
        echo "$cc_iset"
    elif [ -n "$host_iset" ]; then
        echo "$host_iset"
    fi
    return 0
}

# Откуда взялась ISA — одной строкой для печати в build-elbrus.sh.
e2k_detect_explain() {
    local cc="${1:-${CC:-}}" use_host="${2:-1}" cc_iset model host_iset
    cc_iset="$(e2k_cc_iset "$cc")" || cc_iset=""
    printf 'компилятор %s: %s' "${cc:-<нет>}" "${cc_iset:+ISA v$cc_iset}"
    if [ -z "$cc_iset" ]; then printf 'ISA не сообщает'; fi
    if [ "$use_host" != 0 ]; then
        model="$(e2k_host_model)" || model=""
        host_iset="$(e2k_iset_from_model "$model")" || host_iset=""
        printf '; процессор: %s' "${model:-<модель не прочитана>}"
        if [ -n "$host_iset" ]; then printf ' → v%s' "$host_iset"; else printf ' (ISA по модели не известна)'; fi
    fi
    printf '\n'
    return 0
}

# -march для build-elbrus.sh: PT_E2K_MARCH (если задан) или elbrus-v<ISA>;
# пусто — -march не передавать.
detect_e2k_march() {
    local iset
    if [ -n "${PT_E2K_MARCH:-}" ]; then echo "$PT_E2K_MARCH"; return 0; fi
    iset="$(e2k_detect_iset "${1:-${CC:-}}")" || iset=""
    if [ -n "$iset" ]; then echo "elbrus-v$iset"; fi
    return 0
}

# Компилятор $1 — компилятор Эльбруса (LCC: определяет __e2k__)?
e2k_cc_is_e2k() {
    local out
    out="$(_e2k_read_cc_macros "$1")" || out=""
    case "$out" in *"__e2k__"*) return 0 ;; esac
    return 1
}

# --- запуск как команды (toolchain-файл) ---
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    set -u
    _mode=""; _use_host=1
    for _a in "$@"; do
        case "$_a" in
            --march)   _mode=march ;;
            --iset)    _mode=iset ;;
            --explain) _mode=explain ;;
            --no-host) _use_host=0 ;;
            *) echo "usage: CC=<компилятор> $0 --march|--iset|--explain [--no-host]" >&2; exit 2 ;;
        esac
    done
    case "$_mode" in
        march)   _i="$(e2k_detect_iset "${CC:-}" "$_use_host")"; if [ -n "$_i" ]; then echo "elbrus-v$_i"; fi ;;
        iset)    e2k_detect_iset "${CC:-}" "$_use_host" ;;
        explain) e2k_detect_explain "${CC:-}" "$_use_host" ;;
        *) echo "usage: CC=<компилятор> $0 --march|--iset|--explain [--no-host]" >&2; exit 2 ;;
    esac
    exit 0
fi
