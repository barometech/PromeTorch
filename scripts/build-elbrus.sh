#!/bin/bash
# ============================================================================
# Build PromeTorch на Эльбрусе (локально, без SSH, без PyTorch)
# ============================================================================
# Запускается прямо на Эльбрус-машине из любой директории внутри репо.
# НЕ требует PyTorch (наш namespace torch:: — это PromeTorch собственный,
# не имеет отношения к pytorch.org).
# НЕ требует Python (Python bindings отключены через PT_BUILD_PYTHON=OFF).
#
# Поддерживаемые ОС:
#   - Альт Линукс под Эльбрус
#   - Эльбрус Linux от МЦСТ (PDK)
#   - Astra Linux SE for Elbrus
#
# Поддерживаемые компиляторы (auto-detect):
#   1. LCC 1.29+ (MCST, default на Эльбрус Linux)
#   2. gcc-elbrus (новые ядра, Альт)
#   3. system gcc если e2k-aware
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="${PT_BUILD_DIR:-$PROJECT_DIR/build_elbrus}"
TOOLCHAIN="$PROJECT_DIR/cmake/toolchains/e2k-elbrus.cmake"

# Parse CLI flags.
USE_EML="${PT_USE_EML_BLAS:-ON}"  # default ON; --no-eml выключает.
for arg in "$@"; do
    case "$arg" in
        --no-eml|--without-eml)
            USE_EML=OFF
            ;;
        --help|-h)
            cat <<'HELP'
Usage: ./scripts/build-elbrus.sh [--no-eml]

Опции:
  --no-eml      собрать без libeml_mt (fallback на TUDA 6×6 микроядро).
                Нужно когда системный EML несовместим с CPU
                (например МЦСТ bugzilla #10075 на E16C).

Env:
  PT_E2K_MARCH=elbrus-vN       override -march (default — auto-detect)
  PT_E2K_MTUNE=elbrus-8c2      override -mtune (по умолчанию не передаётся)
  PT_BUILD_DIR=path            build dir (default: build_elbrus/)
  PT_TARGETS="..."             список targets
  PT_JOBS=N                    параллельность сборки
  PT_RECONFIGURE=1             принудительный re-configure
  PT_USE_EML_BLAS=OFF          то же что --no-eml
HELP
            exit 0
            ;;
    esac
done

# Targets по умолчанию — минимальный рабочий набор без Python bindings
# и без всех examples/. Полный набор тянет gguf, promeserve, etc — overhead.
DEFAULT_TARGETS="aten_cpu torch_autograd tuda_tests_standalone tuda_tests test_gguf_inference"
TARGETS="${PT_TARGETS:-$DEFAULT_TARGETS}"

echo "================================================================"
echo " PromeTorch: native build для Эльбрус E2K (без SSH, без PyTorch)"
echo "================================================================"
echo "  Project: $PROJECT_DIR"
echo "  Build:   $BUILD_DIR"
echo "  Targets: $TARGETS"
echo

# ============================================================================
# 1. Проверка системных зависимостей
# ============================================================================
MISSING=()

check_header() {
    # Реальный compile-test через текущий $CXX. Это надёжнее find+grep
    # потому что компилятор сам знает свои include paths (особенно когда
    # omp.h лежит внутри /opt/mcst/lcc-home/.../include и подтягивается
    # автоматически только этим компилятором).
    local header="$1"; local pkg="$2"
    local compiler="${CXX:-${CC:-gcc}}"
    if ! echo "#include <$header>
int main(){return 0;}" | "$compiler" -fsyntax-only -x c++ - 2>/dev/null; then
        MISSING+=("$pkg ($header)")
    fi
}

check_lib() {
    # NB: set -o pipefail + grep -q | echo "$var" — pipe закрывается рано,
    # echo получает SIGPIPE → pipeline=141. Поэтому используем bash-builtin
    # pattern match (без pipe вообще, мгновенно).
    local lib="$1"; local pkg="$2"
    local ld_cache; ld_cache="$(ldconfig -p 2>/dev/null || true)"
    if [[ "$ld_cache" == *"lib$lib.so"* ]]; then
        return 0
    fi
    # Fallback: проверяем напрямую конкретные пути без рекурсии find.
    for d in /usr/lib64 /usr/lib /opt/mcst/lib64 /opt/mcst/lib /opt/mcst/eml/lib; do
        for ext in "" ".0" ".1" ".2"; do
            if [ -e "$d/lib$lib.so$ext" ]; then
                return 0
            fi
        done
    done
    MISSING+=("$pkg (lib$lib.so)")
}

check_bin() {
    if ! command -v "$1" >/dev/null 2>&1; then
        MISSING+=("$2 (executable: $1)")
    fi
}

# Auto-detect компилятор. Возможные варианты:
#   - LCC + lcc++  (Альт под Эльбрус: pkg lcc-c++)
#   - LCC + l++    (MCST PDK: /opt/mcst/bin/lcc, /opt/mcst/bin/l++)
#   - gcc-elbrus / g++-elbrus
#   - system gcc / g++ если поддерживает -march=elbrus-v4
detect_compiler() {
    # CMake требует FULL PATH в -DCMAKE_CXX_COMPILER, иначе ругается
    # "lcc++ is not a full path and was not found in the PATH" при первом
    # configure. Поэтому возвращаем абсолютные пути через command -v.
    local cc="" cxx=""
    if command -v lcc >/dev/null 2>&1; then
        cc="$(command -v lcc)"
        if command -v lcc++ >/dev/null 2>&1; then
            cxx="$(command -v lcc++)"
        elif command -v l++ >/dev/null 2>&1; then
            cxx="$(command -v l++)"
        fi
    fi
    if [ -z "$cxx" ] && command -v gcc-elbrus >/dev/null 2>&1; then
        cc="$(command -v gcc-elbrus)"
        cxx="$(command -v g++-elbrus)"
    fi
    if [ -z "$cxx" ] && command -v gcc >/dev/null 2>&1 && \
         echo "int main(){return 0;}" | gcc -march=elbrus-v4 -x c - -o /dev/null 2>/dev/null; then
        cc="$(command -v gcc)"
        cxx="$(command -v g++)"
    fi
    if [ -z "$cxx" ]; then
        return 1
    fi
    export CC="$cc"
    export CXX="$cxx"
    echo "[deps] Компилятор: $cc / $cxx ($("$cc" --version 2>&1 | head -1))"
}

echo "[deps] Проверка зависимостей..."

# Бинарники
check_bin cmake cmake
check_bin make "make или ninja-build"

# Компилятор
if ! detect_compiler; then
    cat <<'EOF'

ERROR: не найден ни LCC, ни gcc-elbrus, ни system gcc с поддержкой e2k.

Установи компилятор:

  # Альт Линукс под Эльбрус:
  apt-get install -y lcc lcc-c++
  # или
  apt-get install -y gcc-elbrus

  # Эльбрус Linux МЦСТ:
  # LCC обычно уже предустановлен (в составе PDK)

EOF
    exit 1
fi

# Headers + libs.
# EML обязателен ТОЛЬКО когда PT_USE_EML_BLAS=ON. С --no-eml пропускаем.
# libnuma и libomp — optional, CMakeLists сам fallback'нется (multi-core параллелизм
# через c10::ThreadPool работает без libnuma; OpenMP — без него single-thread, но
# сборка пройдёт).
if [ "$USE_EML" = "ON" ]; then
    check_header "eml/cblas.h" "eml-devel"
    check_lib    eml_mt        "eml-devel"
fi

# Опциональные зависимости — предупреждаем, но не блокируем.
OPTIONAL_MISSING=()
opt_check_header() {
    local header="$1"; local pkg="$2"
    local compiler="${CXX:-${CC:-gcc}}"
    if ! echo "#include <$header>
int main(){return 0;}" | "$compiler" -fsyntax-only -x c++ - 2>/dev/null; then
        OPTIONAL_MISSING+=("$pkg ($header)")
    fi
}
opt_check_lib() {
    local lib="$1"; local pkg="$2"
    local ld_cache; ld_cache="$(ldconfig -p 2>/dev/null || true)"
    if [[ "$ld_cache" == *"lib$lib.so"* ]]; then return 0; fi
    for d in /usr/lib64 /usr/lib /opt/mcst/lib64 /opt/mcst/lib; do
        for ext in "" ".0" ".1" ".2"; do
            if [ -e "$d/lib$lib.so$ext" ]; then return 0; fi
        done
    done
    OPTIONAL_MISSING+=("$pkg (lib$lib.so)")
}
opt_check_header "omp.h"  "libomp11-devel или libomp-devel"
opt_check_header "numa.h" "libnuma-devel"
opt_check_lib    numa     "libnuma-devel"

if [ "${#OPTIONAL_MISSING[@]}" -gt 0 ]; then
    echo "[deps] WARNING: optional зависимости не найдены (сборка пройдёт, но без оптимизаций):"
    for m in "${OPTIONAL_MISSING[@]}"; do echo "    - $m"; done
    echo "       Без libnuma — single-NUMA fallback (нет 4-chip NUMA-tiled GEMM)."
    echo "       Без libomp — single-threaded ATen ops (есть только c10::ThreadPool)."
    echo
fi

if [ "${#MISSING[@]}" -gt 0 ]; then
    echo
    echo "ERROR: отсутствуют ОБЯЗАТЕЛЬНЫЕ зависимости:"
    for m in "${MISSING[@]}"; do echo "    - $m"; done
    cat <<'EOF'

Установи одной командой (под root или через sudo):

  # Альт Линукс под Эльбрус:
  apt-get install -y eml-devel libomp11-devel libnuma-devel cmake make

  # Эльбрус Linux МЦСТ / Astra SE for Elbrus:
  apt-get install -y eml-devel libomp-devel libnuma-devel cmake make

Затем перезапусти этот скрипт.
EOF
    exit 1
fi

echo "[deps] OK — все зависимости найдены."
echo

# ============================================================================
# 2. Host CPU detection — march/mtune под текущую машину
# ============================================================================
# ВАЖНО: LCC принимает РАЗНЫЕ форматы в -march и -mtune:
#   -march: elbrus-v3 / v4 / v5 / v6  (ISA-версии)
#           ИЛИ названия моделей (elbrus-8c, elbrus-16c и т.д.)
#   -mtune: ТОЛЬКО названия моделей (native, elbrus-4c, elbrus-8c,
#           elbrus-8c2, elbrus-16c, elbrus-12c, elbrus-2c3, ...)
#
# Это две разные таблицы. Подача -mtune=elbrus-vN роняет сборку:
#   lcc: error: incorrect argument for "-mtune" switch
#
# Стратегия:
#   - march по умолчанию = ISA версия хоста (elbrus-v4/5/6 — стабильный API)
#   - mtune по умолчанию = "native" (LCC сам выберет оптимальную модель)
#   - Override через PT_E2K_MARCH / PT_E2K_MTUNE для cross-build.
detect_e2k_march() {
    if [ -n "${PT_E2K_MARCH:-}" ]; then
        echo "$PT_E2K_MARCH"; return
    fi
    # LCC version string может содержать ДВА разных формата:
    #   старый: "lcc:1.29.15:Oct--5-2025:e2k-v4-linux"  (ISA-версия e2k-vN)
    #   новый:  "lcc:1.29.16:Jan-22-2026:e2k-8c2-linux" (модель e2k-Nc*)
    # Без матча обоих форматов мы падали на safe-default elbrus-v4 на 8C2,
    # что давало __iset__=4 → выключало PT_E2K_VNNI → ломало qpmaddubsh →
    # TP-4 qwen3-4b деградировал 11.4 → 5.0 tok/s (real-world 2026-05-20).
    if command -v lcc >/dev/null 2>&1; then
        local t
        t="$(lcc --version 2>&1 | head -1)"
        case "$t" in
            # Формат ISA-версии — наиболее точный
            *e2k-v6*) echo "elbrus-v6"; return ;;
            *e2k-v5*) echo "elbrus-v5"; return ;;
            *e2k-v4*) echo "elbrus-v4"; return ;;
            *e2k-v3*) echo "elbrus-v3"; return ;;
            # Формат модели — мапим в ISA: 16C → v6, 8C2/8СВ → v5, 8C → v4
            *e2k-16c*)                echo "elbrus-v6"; return ;;
            *e2k-8c2*|*e2k-8cb*)      echo "elbrus-v5"; return ;;
            *e2k-8c*)                 echo "elbrus-v4"; return ;;
            *e2k-4c*|*e2k-2c*)        echo "elbrus-v3"; return ;;
        esac
    fi
    # lscpu fallback
    local model
    model="$(lscpu 2>/dev/null | awk -F: '/Model name|Имя модели/ {gsub(/^ +/,"",$2); print $2; exit}')"
    case "$model" in
        *E16C*|*16С*)            echo "elbrus-v6"; return ;;
        *E8CB*|*8СВ*|*E8C2*)     echo "elbrus-v5"; return ;;
        *E8C*|*8С*)              echo "elbrus-v4"; return ;;
        *E4C*|*4С*|*E2C*|*2С*)   echo "elbrus-v3"; return ;;
    esac
    if [ -r /proc/cpuinfo ]; then
        if grep -qiE "E16C|elbrus-v6"      /proc/cpuinfo; then echo "elbrus-v6"; return; fi
        if grep -qiE "E8CB|E8C2|elbrus-v5" /proc/cpuinfo; then echo "elbrus-v5"; return; fi
        if grep -qiE "E8C|elbrus-v4"       /proc/cpuinfo; then echo "elbrus-v4"; return; fi
        if grep -qiE "E4C|E2C|elbrus-v3"   /proc/cpuinfo; then echo "elbrus-v3"; return; fi
    fi
    echo "elbrus-v4"  # safe default — все 8C/8C2/8СВ
}

export PT_E2K_MARCH="${PT_E2K_MARCH:-$(detect_e2k_march)}"
# PT_E2K_MTUNE по умолчанию НЕ устанавливается. Если юзер захочет
# конкретный tuning model — может export'ить вручную. Хардкод
# -mtune=anything ломал сборку на ряде машин — поэтому только -march.
echo "[deps] E2K target ISA:"
echo "       -march=$PT_E2K_MARCH  (ISA version)"
if [ -n "${PT_E2K_MTUNE:-}" ]; then
    echo "       -mtune=$PT_E2K_MTUNE  (explicit override)"
else
    echo "       -mtune НЕ передан (LCC сам подберёт под -march)"
fi
echo "       (override через PT_E2K_MARCH / PT_E2K_MTUNE)"
echo "[deps] EML BLAS: $USE_EML"
if [ "$USE_EML" = "OFF" ]; then
    echo "       (TUDA 6×6 микроядро fallback — медленнее ~30× в GEMM,"
    echo "        но не зависит от системного libeml_mt.so)"
fi
echo

# ============================================================================
# 3. CMake configure
# ============================================================================
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

NEED_RECONFIGURE=0
[ ! -f CMakeCache.txt ] && NEED_RECONFIGURE=1
[ "${PT_RECONFIGURE:-0}" = "1" ] && NEED_RECONFIGURE=1

if [ "$NEED_RECONFIGURE" = "1" ]; then
    echo "[cmake] Configuring..."
    cmake "$PROJECT_DIR" \
        -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER="$CC" \
        -DCMAKE_CXX_COMPILER="$CXX" \
        ${PT_E2K_MTUNE:+-DPT_E2K_MTUNE="$PT_E2K_MTUNE"} \
        -DPT_USE_TUDA=ON \
        -DPT_USE_LINQ=OFF \
        -DPT_USE_CUDA=OFF \
        -DPT_USE_NMCARD=OFF \
        -DPT_USE_EML_BLAS="$USE_EML" \
        -DPT_BUILD_TESTS=ON \
        -DPT_BUILD_PYTHON=OFF \
        -DPT_BUILD_SHARED_LIBS=ON 2>&1 | tee $BUILD_DIR/pt_cmake.log

    echo
    echo "[cmake] Результат поиска зависимостей:"
    # «BLAS (e2k): ...» — итог выбора провайдера (EML / OpenBLAS / TUDA) и
    # режим (нативная/кросс-сборка); строки «BLAS: ...» — почему так.
    grep -E "Elbrus toolchain|BLAS|EML headers|libnuma found|NUMA-aware|Found OpenMP|TUDA: " "$BUILD_DIR/pt_cmake.log" || true
    echo
fi

# ============================================================================
# 3. Сборка ВСЕХ нужных targets ОДНИМ cmake --build вызовом.
# ============================================================================
# Раньше было `for tgt in $TARGETS; do cmake --build . --target $tgt -j $JOBS`,
# что собирало targets последовательно. Между target'ами параллелизм терялся.
# gguf_model.h (6000 строк) компилировался в 1 thread, остальные ядра пустовали.
# Сейчас передаём все targets одним вызовом — cmake/gmake запускает -j $JOBS
# по ВСЕМ .cpp одновременно, в т.ч. между разными target'ами.
JOBS="${PT_JOBS:-$(nproc)}"
echo "[build] Targets: $TARGETS · jobs=$JOBS"

# Собираем массив `--target X --target Y ...` для одного cmake call.
TARGET_ARGS=()
for tgt in $TARGETS; do
    TARGET_ARGS+=(--target "$tgt")
done

if ! cmake --build . "${TARGET_ARGS[@]}" --parallel "$JOBS"; then
    echo
    echo "ERROR: сборка упала. Проверь логи в $BUILD_DIR/CMakeFiles/*.dir/"
    echo "       Полный вывод CMake configure: $BUILD_DIR/pt_cmake.log"
    exit 1
fi

# ============================================================================
# 4. Quick sanity test (без падения скрипта)
# ============================================================================
echo
echo "================================================================"
echo " Build complete: $BUILD_DIR"
echo "================================================================"
echo

if [ -x "$BUILD_DIR/tuda_tests_standalone" ]; then
    echo "[sanity] Запуск tuda_tests_standalone (без autograd)..."
    if "$BUILD_DIR/tuda_tests_standalone"; then
        echo "[sanity] ✓ TUDA primitives — PASS"
    else
        echo "[sanity] ✗ TUDA primitives — FAIL"
        exit 2
    fi
fi

cat <<EOF

Дальнейшие шаги:

  ./build_elbrus/tuda_tests              # full test с autograd
  ./scripts/run_tp_elbrus.sh prompt      # GGUF inference (TP, auto-detect NUMA)
  ./scripts/run_1proc_elbrus.sh prompt   # single-process inference

Override через env:
  PT_BUILD_DIR=...   путь до build dir (default: build_elbrus/)
  PT_TARGETS="..."   список targets
  PT_JOBS=N          параллельность сборки
  PT_RECONFIGURE=1   принудительный re-configure

EOF
