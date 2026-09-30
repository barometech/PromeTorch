#!/usr/bin/env bash
# ============================================================================
# test_e2k_isa_detect.sh — самопроверка scripts/e2k_isa_detect.sh без Эльбруса
# ============================================================================
# Выбор -march для Эльбруса на подставных строках `cc -dM -E`, `lcc --version`,
# /proc/cpuinfo и lscpu. CTest: e2k_isa_detect_selftest. Код выхода 0 — все
# проверки прошли.
# Идёт под `set -euo pipefail`, как build-elbrus.sh: неизвестная модель или
# неработающий компилятор не должны обрывать сборочный скрипт.
#
# Регрессия @1fe1c4a: на E2S (Эльбрус-4С, ISA v3; LCC 1.26.25 стоит как
# gcc/g++-9, lcc нет) detect_e2k_march давал elbrus-v4 — ветка lcc пропущена,
# «E2S» в таблице моделей нет, дефолт v4 → «cannot execute binary file».
# ============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=e2k_isa_detect.sh
. "$HERE/e2k_isa_detect.sh"

pass=0; fail=0
check() {  # check <что> <ожидание> <факт>
    if [ "$2" = "$3" ]; then
        pass=$((pass + 1)); echo "ok   $1 -> '$3'"
    else
        fail=$((fail + 1)); echo "FAIL $1: получили '$3', ждали '$2'"
    fi
}

# --- 1. ISA по модели процессора ---------------------------------------------
check "модель E2S (Эльбрус-4С, имя ядра Linux)" 3 "$(e2k_iset_from_model E2S)"
check "модель e2s (нижний регистр)"             3 "$(e2k_iset_from_model e2s)"
check "модель Эльбрус-4С"                       3 "$(e2k_iset_from_model 'Эльбрус-4С')"
check "модель E8C"                              4 "$(e2k_iset_from_model E8C)"
check "модель E1C+"                             4 "$(e2k_iset_from_model 'E1C+')"
check "модель E8C2"                             5 "$(e2k_iset_from_model E8C2)"
check "модель Эльбрус-8СВ"                      5 "$(e2k_iset_from_model 'Эльбрус-8СВ')"
check "модель E16C"                             6 "$(e2k_iset_from_model E16C)"
check "модель E12C"                             6 "$(e2k_iset_from_model E12C)"
check "модель E2C3 (не путать с E2C)"           6 "$(e2k_iset_from_model E2C3)"
check "модель Elbrus-2C3"                       6 "$(e2k_iset_from_model Elbrus-2C3)"
check "модель ES2 (Эльбрус-2С+)"                2 "$(e2k_iset_from_model ES2)"
check "модель x86 — не выводим"                 "" "$(e2k_iset_from_model 'Intel(R) Core(TM) i7-8700 CPU @ 3.20GHz')"
check "модель пустая"                           "" "$(e2k_iset_from_model '')"

# --- 2. ISA по строке версии компилятора -------------------------------------
check "lcc 1.26.25 (E2S, как gcc-9)"   3 "$(e2k_iset_from_cc_version 'lcc:1.26.25:Dec-25-2021:e2k-v3-linux')"
check "lcc 1.29.15 e2k-v4"             4 "$(e2k_iset_from_cc_version 'lcc:1.29.15:Oct--5-2025:e2k-v4-linux')"
check "lcc 1.29.16 e2k-8c2 (модель)"   5 "$(e2k_iset_from_cc_version 'lcc:1.29.16:Jan-22-2026:e2k-8c2-linux')"
check "lcc 1.29.16 e2k-16c (модель)"   6 "$(e2k_iset_from_cc_version 'lcc:1.29.16:Jan-22-2026:e2k-16c-linux')"
check "x86 gcc — не выводим"           "" "$(e2k_iset_from_cc_version 'gcc (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0')"

# --- 3. __iset__ из `cc -dM -E` и модели из cpuinfo/lscpu --------------------
check "__iset__ 3 из -dM"      3 "$(printf '#define __e2k__ 1\n#define __iset__ 3\n#define __LCC__ 126\n' | e2k_iset_from_cc_macros)"
check "x86 -dM без __iset__"   "" "$(printf '#define __x86_64__ 1\n#define __GNUC__ 13\n' | e2k_iset_from_cc_macros)"
check "cpuinfo E2S"            E2S  "$(printf 'processor\t: 0\nvendor_id\t: Elbrus-MCST\ncpu family\t: 3\nmodel name\t: E2S\n' | e2k_model_from_cpuinfo)"
check "lscpu (en) E16C"        E16C "$(printf 'Architecture:  e2k\nModel name:    E16C\n' | e2k_model_from_lscpu)"
check "lscpu (ru) E8C2"        E8C2 "$(printf 'Архитектура:   e2k\nИмя модели:    E8C2\n' | e2k_model_from_lscpu)"

# --- 4. Полный выбор -march с подменой источников ----------------------------
FAKE_MACROS=""; FAKE_VERSION=""; FAKE_MODEL=""
_e2k_read_cc_macros()  { printf '%s\n' "$FAKE_MACROS"; }
_e2k_read_cc_version() { printf '%s\n' "$FAKE_VERSION"; }
_e2k_read_cpuinfo()    { if [ -n "$FAKE_MODEL" ]; then printf 'model name\t: %s\n' "$FAKE_MODEL"; fi; }
_e2k_read_lscpu()      { :; }
march() {  # march <macros> <version> <model> [<use_host>] — печатает detect_e2k_march
    FAKE_MACROS="$1"; FAKE_VERSION="$2"; FAKE_MODEL="$3"
    if [ "${4:-1}" = 0 ]; then
        local i; i="$(e2k_detect_iset cc 0)"; if [ -n "$i" ]; then echo "elbrus-v$i"; fi
    else
        (unset PT_E2K_MARCH; detect_e2k_march cc)
    fi
}
M3=$'#define __e2k__ 1\n#define __iset__ 3'
M4=$'#define __e2k__ 1\n#define __iset__ 4'
M5=$'#define __e2k__ 1\n#define __iset__ 5'
M6=$'#define __e2k__ 1\n#define __iset__ 6'
V3='lcc:1.26.25:Dec-25-2021:e2k-v3-linux'
check "E2S: gcc=LCC 1.26 (__iset__ 3), cpuinfo E2S"            elbrus-v3 "$(march "$M3" "$V3" E2S)"
check "E2S: -dM ничего, версия e2k-v3, cpuinfo E2S"            elbrus-v3 "$(march "" "$V3" E2S)"
check "E2S: компилятор молчит, только модель E2S"              elbrus-v3 "$(march "" "" E2S)"
check "8C2: lcc 1.29.16 e2k-8c2 (формат модели), cpuinfo E8C2" elbrus-v5 "$(march "" 'lcc:1.29.16:Jan-22-2026:e2k-8c2-linux' E8C2)"
check "E16C: __iset__ 6, cpuinfo E16C"                         elbrus-v6 "$(march "$M6" "" E16C)"
check "E8C: __iset__ 4, cpuinfo E8C"                           elbrus-v4 "$(march "$M4" "" E8C)"
check "компилятор v4 на E2S (v3) → по хосту v3"                elbrus-v3 "$(march "$M4" "" E2S)"
check "компилятор v5, модель не распознана → v5"               elbrus-v5 "$(march "$M5" "" 'E32C?')"
check "ничего не известно → без -march (было elbrus-v4)"       ""        "$(march "" "" "")"
check "кросс (--no-host): хост E2S не ограничивает v6"         elbrus-v6 "$(march "$M6" "" E2S 0)"
check "явный PT_E2K_MARCH сильнее детекта"                     elbrus-v2 "$(FAKE_MACROS="$M6"; PT_E2K_MARCH=elbrus-v2 detect_e2k_march cc)"

# --- 5. Настоящие читатели: безопасность под set -euo pipefail + CLI --------
. "$HERE/e2k_isa_detect.sh"   # вернуть настоящие _e2k_read_*
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
check "несуществующий компилятор, модель E2S → v3, без обрыва" elbrus-v3 \
      "$(PT_E2K_TEST_HOST_MODEL=E2S; export PT_E2K_TEST_HOST_MODEL; unset PT_E2K_MARCH; detect_e2k_march "$T/no-such-cc")"
check "e2k_cc_is_e2k(несуществующий) = нет" 1 "$(if e2k_cc_is_e2k "$T/no-such-cc"; then echo 0; else echo 1; fi)"
cat > "$T/lcc126" <<'EOF'
#!/bin/sh
for a in "$@"; do
  case "$a" in
    -dM) printf '#define __e2k__ 1\n#define __iset__ 4\n'; exit 0 ;;
    --version) echo 'lcc:1.26.25:Dec-25-2021:e2k-v4-linux'; echo 'gcc (GCC) 9.3.0 compatible'; exit 0 ;;
  esac
done
exit 0
EOF
chmod +x "$T/lcc126"
check "e2k_cc_is_e2k(подставной LCC) = да" 0 "$(if e2k_cc_is_e2k "$T/lcc126"; then echo 0; else echo 1; fi)"
check "CLI --march: LCC v4 на хосте E2S → elbrus-v3" elbrus-v3 \
      "$(CC="$T/lcc126" PT_E2K_TEST_HOST_MODEL=E2S bash "$HERE/e2k_isa_detect.sh" --march)"
check "CLI --march --no-host: LCC v4 → elbrus-v4" elbrus-v4 \
      "$(CC="$T/lcc126" PT_E2K_TEST_HOST_MODEL=E2S bash "$HERE/e2k_isa_detect.sh" --march --no-host)"

# --- 6. build-elbrus.sh синтаксически цел и берёт выбор отсюда ---------------
if bash -n "$HERE/build-elbrus.sh"; then check "build-elbrus.sh: bash -n" ok ok; else check "build-elbrus.sh: bash -n" ok FAIL; fi
check "build-elbrus.sh подключает e2k_isa_detect.sh" 1 \
      "$(grep -c '^\. "\$SCRIPT_DIR/e2k_isa_detect.sh"' "$HERE/build-elbrus.sh" || true)"

echo "---"
echo "e2k_isa_detect selftest: passed=$pass failed=$fail"
[ "$fail" -eq 0 ]
