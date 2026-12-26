# Сборка и запуск PromeTorch на Эльбрусе

Полный практический гайд: от `git clone` на голом сервере до `tok/s`-цифр,
матчащих `BENCH_ELBRUS.md`. Все команды реальные, скрипты существуют в репо,
env-переменные проверены на 4-NUMA E8C2. Библиотека, тесты и модуль Python
проверяются и на Эльбрус-4С (E2S, v3, LCC 1.26): там нет libnuma и `qp`-команд,
скрипт сборки учитывает это сам.

## Содержание

- [1. Целевое железо и ОС](#1-целевое-железо-и-ос)
- [2. Подключение к серверу](#2-подключение-к-серверу-только-если-работаешь-удалённо)
- [3. Сборка](#3-сборка)
- [4. Запуск GGUF inference](#4-запуск-gguf-inference)
- [5. Бенчмарки и сравнение с llama.cpp](#5-бенчмарки-и-сравнение-с-llamacpp)
- [6. Поддерживаемые модели](#6-поддерживаемые-модели)
- [7. Подводные камни / Troubleshooting](#7-подводные-камни--troubleshooting)
- [8. Известные ограничения](#8-известные-ограничения)
- [9. PIR 250M training](#9-pir-250m-training)
- [10. Ссылки](#10-ссылки)

---

## 1. Целевое железо и ОС

Набор команд скрипт определяет сам; собирается всё от v3 до v6:

| Процессор | `-march` | Пакетные команды | Состояние |
|---|---|---|---|
| E2S (Эльбрус-4С) | `elbrus-v3` | 64 бита | сборка и тесты на живой машине |
| E8C, E1C+ | `elbrus-v4` | 64 бита | проверяется только выбор набора команд |
| E8C2 (Эльбрус-8СВ) | `elbrus-v5` | 128 бит | основная машина, цифры ниже |
| E16C, E12C, E2C3 | `elbrus-v6` | 128 бит, FMA | EML для v6 может не загрузиться: `--no-eml` или OpenBLAS |

Цифры этого гайда сняты на таком сервере:

| Параметр | Значение |
|----------|----------|
| Процессор | Эльбрус-8СВ (E8C2), VLIW v5 |
| Чипов на сервере | 4 |
| Ядер на чип | 8 |
| Ядер всего | **32** |
| Частота | 1500 МГц |
| FP32 пик на чип | 576 GFLOPS (6 ALU × 4 FP32 × 2 FMA × 1.5 GHz) |
| FP32 пик на сервер | **2304 GFLOPS** |
| RAM | 125 ГБ DDR4 ECC, 4 NUMA-нода |
| Bandwidth | 4 × 68.3 ГБ/с (одна нода) |
| L1d / L2 / L3 | 64 КБ / 512 КБ / 16 МБ |

ОС и тулчейн:

- **ОС:** Эльбрус Linux 6.1.0 (ALT) или Astra Linux SE for Elbrus
- **Компилятор:** LCC 1.26 или новее; под именем `lcc`/`lcc++`, `l++`, `gcc-elbrus`
  или `gcc`/`g++` — скрипт сборки находит его сам.
- **CMake:** 3.20+; с установленным Ninja сборка загружает все ядра
- **Python:** 3.9+, нужен только для модуля `prometorch`
- **Зависимости:** EML (Elbrus Math Library, BLAS/LAPACK от МЦСТ), OpenMP; libnuma по желанию
- **`-march`:** `scripts/build-elbrus.sh` берёт набор команд компилятора, но не
  выше набора команд процессора. Не определился — ключ не передаётся. Override:
  `PT_E2K_MARCH=elbrus-vN`. **`-mtune` не
  передаётся вообще** — каждый LCC release принимает разный набор
  моделей, любой hardcode ломал сборку у кого-то. Если нужен явный
  `-mtune` — `PT_E2K_MTUNE=elbrus-8c2 ./scripts/build-elbrus.sh`.

EML ищется автоматически. libnuma нужна только многочиповым серверам: без неё
матричное умножение не раскладывается по NUMA-узлам. Без EML PromeTorch свалится на TUDA 6×6
микроядро (рабочее, но в ~30× медленнее на GEMM).

### Установка зависимостей

**Альт Линукс под Эльбрус** (проверено 2026-05-04):

```bash
# Под root или через sudo
apt-get update
apt-get install -y \
    eml-devel \
    libomp11-devel \
    libnuma-devel \
    cmake \
    git
```

Если `eml-devel` не находится — проверь подключённые репозитории Альт.
EML устанавливается в `/opt/mcst/eml/` (заголовки и `libeml.so`). LCC
(`lcc`/`l++`) обычно идёт уже предустановленным с системой.

**Эльбрус Linux от МЦСТ** (стандартная сборка):

```bash
# Обычно EML и libnuma уже в составе системы.
# Дополнительно:
apt-get install -y libomp-devel cmake git
```

**Astra Linux SE for Elbrus**:

```bash
# Аналогично Альт — eml-devel + libomp-devel + libnuma-devel
apt-get install -y eml-devel libomp-devel libnuma-devel cmake git
```

Если CMake при конфигурации пишет `EML BLAS not found` или
`OpenMP_CXX: NOT FOUND` — пакеты выше не установлены или установлены
не туда. Проверь `find /opt/mcst -name "cblas.h"` (для EML) и
`find / -name "omp.h" 2>/dev/null` (для OpenMP).

### ⚠️ EML не линкуется молча (закэшированная проба) — проверять ldd

CMake проверяет EML через `try_run`, и результат пробы **кэшируется**:
если она хоть раз зафейлилась, все последующие `cmake` в этом
build-каталоге молча собирают с сериальным TudaBLAS-фолбэком (~10-25×
медленнее GEMM), хотя `PT_USE_EML_BLAS:BOOL=ON` в кэше выглядит
включённым.

**После каждого configure проверяй:**

```bash
ldd build_elbrus/examples/pir/train_pir_elbrus | grep eml
# libeml_mt.so или libeml.so → OK.  Пусто → фолбэк!
```

**Фикс** (сброс кэша пробы + принудительное включение):

```bash
cd build_elbrus
cmake -U '_PT_EML*' -DPT_EML_RUNTIME_OK=ON .
make -j8
```

Симптомы фолбэка в рантайме: время шага не зависит от `OMP_NUM_THREADS`,
`mpstat -P ALL 1 1` показывает 1 загруженное ядро на процесс, GEMM
~5 GFLOPS вместо 120-240. Реальный случай: тренировка PIR шла в 14×
медленнее, пока фолбэк не заметили (2026-07-23).

---

> ⚠️ **Никакого PyTorch не нужно.** Namespace `torch::` в нашем коде —
> это `torch::autograd::GradMode` PromeTorch'а, своя реализация. Не
> путать с pytorch.org. Под Альт Линукс/Эльбрус нет официального
> порта PyTorch, и он нам не требуется. Модуль Python собирается ключом
> `--python`.

## 2. Подключение к серверу (только если работаешь удалённо)

Скрипты сборки и запуска **работают локально** прямо на Эльбрус-машине.
Этот раздел — только если у тебя сервер удалённо и ты хочешь подключиться.

```bash
plink.exe -P <port> -i <ssh-key>.ppk \
  -hostkey "<hostkey>" \
  <user>@<elbrus-host>
```

Из Linux/Mac:

```bash
ssh -p <port> -i <ssh-key> <user>@<elbrus-host>
```

### tmux / screen для долгих задач

Сборка ~15-25 мин, бенчмарки до 30 мин на модель. SSH-сессия не выживет.

```bash
tmux new -s build       # сборка
tmux new -s bench       # бенчмарки
tmux attach -t build    # вернуться
```

### loginctl enable-linger — ОБЯЗАТЕЛЬНО

`systemd-logind` по умолчанию убивает все процессы пользователя при
SSH disconnect. Это касается и tmux — без linger'а сессия умрёт.

```bash
loginctl enable-linger $USER
```

Делать **после каждого reboot сервера**. Скрипты `run_tp_elbrus.sh` и
`run_1proc_elbrus.sh` пытаются вызвать его сами, но без sudo это no-op
если не было выполнено вручную хотя бы раз.

---

## 3. Сборка

### Один-командный путь

```bash
cd ~/prometorch
bash scripts/build-elbrus.sh            # библиотека и тесты
bash scripts/build-elbrus.sh --python   # и модуль для Python
```

После сборки с `--python`:

```bash
export PYTHONPATH=~/prometorch/python
python3 -c 'import prometorch as p; print(p.randn([2, 3]).mm(p.randn([3, 4])).shape)'
```

Для `--python` нужен `Python.h` (пакет `python3-dev`). Если поставить пакет нельзя,
укажите папку с заголовками: `PT_PYTHON_INCLUDE_DIR=/путь/include/python3.9`.

Обычный `pip install .` тоже работает: на E2S (16 ядер) сборка пакета занимает около
25 минут. Если `Python.h` лежит не в системе:

```bash
export CMAKE_ARGS="-DPython3_INCLUDE_DIR=/путь/include/python3.9 -DPython3_LIBRARY=/путь/libpython3.9.so"
pip install .
```

Что делает скрипт:

1. Проверяет компилятор, `cmake`, EML и другие зависимости; чего не хватает — называет пакет.
2. Создаёт `build_elbrus/`.
3. Конфигурит CMake с toolchain'ом `cmake/toolchains/e2k-elbrus.cmake`:
   - `CMAKE_TOOLCHAIN_FILE=cmake/toolchains/e2k-elbrus.cmake`
   - `CMAKE_BUILD_TYPE=Release`
   - `PT_USE_TUDA=ON`
   - `PT_BUILD_TESTS=ON`
   - `PT_BUILD_SHARED_LIBS=ON`
4. Собирает на всех ядрах через Ninja (без него — make, заметно дольше).
5. Запускает короткую проверку.

### Что включается автоматически в CMake (для E2K)

CMake при `CMAKE_SYSTEM_PROCESSOR=e2k` (выставляется toolchain'ом) добавляет:

- `-DTUDA_E2K` — активация TUDA E2K-микроядра 6×6 (36 FMA-аккумуляторов)
- `-DPT_USE_EML_BLAS` — диспатч `cblas_sgemm` в EML
- `PT_EML_THREADS` — кто делит умножение матриц на потоки. `pool`: однопоточная `libeml`
  поверх нашего пула, выбирается сама для v1–v4 (на E2S в 2–30 раз быстрее `libeml_mt`).
  `library`: `libeml_mt`, выбирается сама для v5 и новее. Сменить: `-DPT_EML_THREADS=pool`
- `-DPT_USE_NUMA` — NUMA-aware tiled GEMM (5.7× ускорение от 324 до 1840 GFLOPS)
- `-O3 -ffast -fno-finite-math-only -faligned -fprefetch -fcache-opt -fswp-maxopers=800`
- `-march=elbrus-vN` (детектится по host CPU, override через `PT_E2K_MARCH`)
- `-fopenmp` (многоядерный параллелизм критичен)

`-frestrict-all` и `-frestrict-params` добавлять нельзя: они обещают компилятору,
что указатели никогда не пересекаются. LCC 1.26 с ними ломает обычный C++: запуск
потоков завершался ошибкой «Invalid argument».

`-fno-finite-math-only` убирать нельзя: с одним `-ffast` LCC считает, что NaN и
бесконечностей не бывает, и `isfinite(inf)` возвращает «да».

Флаги `-ffast` и `-faligned` обязательны для активации APB hardware prefetch на
ISA V1-V5 — даёт ×1.5 на streaming Q4_K reads.

### Output

```
build_elbrus/
  examples/gguf/test_gguf_inference     # основной inference binary
  examples/mnist/train_mnist_mlp        # MNIST training (15.2с/epoch на 32c)
  examples/pir/train_pir_elbrus         # PIR 342M training
  test/cpp/                              # тесты: ctest
```

Время полной сборки с тестами: 32 ядра E8C2 — 15–25 мин, 16 ядер E2S — около 40 мин.

### Ручная сборка (без скрипта)

```bash
mkdir build_elbrus && cd build_elbrus
cmake .. \
    -DCMAKE_TOOLCHAIN_FILE=../cmake/toolchains/e2k-elbrus.cmake \
    -DCMAKE_BUILD_TYPE=Release \
    -DPT_USE_TUDA=ON \
    -DPT_USE_CUDA=OFF \
    -DPT_USE_AVX=OFF -DPT_USE_AVX2=OFF \
    -DPT_BUILD_TESTS=ON
cmake --build . -j$(nproc)
```

### Только один target (быстро)

```bash
cmake --build build_elbrus --target test_gguf_inference -j 16
```

---

## 4. Запуск GGUF inference

Бинарник: `./build_elbrus/examples/gguf/test_gguf_inference`. Принимает GGUF Q4_K_M
файлы. Два режима запуска через готовые скрипты.

### 4.1. Single-process (для больших моделей где TP-4 OOM)

Использовать для qwen3-8B/14B, qwen2.5-7B, llama3-8B, deepseek-coder-7B —
TP-4 OOM-ит на ~32 ГБ per-rank.

```bash
bash scripts/run_1proc_elbrus.sh --greedy "Write a haiku about AI"
```

Что внутри:

```bash
OMP_NUM_THREADS=30 \
numactl --interleave=all \
    ./build_elbrus/examples/gguf/test_gguf_inference \
    "$MODEL" --max-tokens 100 --greedy "$PROMPT"
```

Ключевые env'ы:

- `OMP_NUM_THREADS=30` — 24-30 оптимально, 32 регрессирует на 8% (см. BENCH_ELBRUS.md)
- `numactl --interleave=all` — round-robin раскладка страниц по 4 DDR-контроллерам
- **НЕ ставить `PT_NUMA_REPLICATE=1`** в 1-proc — увеличивает рабочее множество в 4×,
  при этом BW в 1-proc уже сбалансирован interleave'ом
- **НЕ ставить `OMP_PLACES`/`OMP_PROC_BIND`** — горячий GEMV использует
  `c10::ThreadPool`, а не OpenMP, эти переменные не доходят до worker'ов

Указать другую модель:

```bash
PT_MODEL=$HOME/gguf_models/qwen3-8b-Q4_K_M.gguf \
    bash scripts/run_1proc_elbrus.sh --greedy "..."
```

### 4.2. Tensor Parallel TP-4 (4 чипа × 8 ядер)

Для моделей до 7B включительно. **Это основной production-режим.**

```bash
PT_Q8_SOA=1 bash scripts/run_tp_elbrus.sh --greedy "Write a haiku about AI"
```

Что внутри (для каждого rank=0..3):

```bash
PT_NO_NUMA_POOL=1 \
OMP_NUM_THREADS=8 \
PT_NUMA_REPLICATE=0 \
PT_DDP_SHM=1 \
PT_Q8_SOA=1 \
numactl --cpunodebind=$rank --membind=$rank \
    ./build_elbrus/examples/gguf/test_gguf_inference "$MODEL" \
    --nprocs 4 --rank $rank \
    --master-addr 127.0.0.1 --master-port 29500 \
    --max-tokens 100 --greedy --chat "$PROMPT" \
    > run_logs/tp4_rank${rank}.log 2>&1 &
```

Обязательные env'ы — **разбираем каждый**:

| Env | Зачем |
|-----|-------|
| `PT_Q8_SOA=1` | **СВЯТОЕ** — Q8 SoA4 4-row interleaved INT8 layout под `qpmaddubsh`. Без флага = 7.7 tok/s, с флагом = 11.4. Сэкономит часы дебага |
| `OMP_NUM_THREADS=8` | По одному NUMA-ноду на rank, sweet-spot после persistent ThreadPool (commit `a338ae6`) |
| `PT_NO_NUMA_POOL=1` | Отключает NUMA-aware ThreadPool у пользовательского кода — каждый rank уже numactl-привязан, замаскирует |
| `PT_DDP_SHM=1` | SHM AllReduce через `/dev/shm` вместо TCP loopback (~10× быстрее на 2560 floats) |
| `PT_NUMA_REPLICATE=0` | В TP уже membind'нуто к одному node, реплика бессмысленна |
| `numactl --cpunodebind=$rank --membind=$rank` | Жёсткая локализация compute и memory на свой NUMA-ноду |

**HARD GUARD: НЕ ставить `PT_PIN_THREADS=1`.** ThreadPool маппит worker_id на
абсолютные CPU ID 0..31. Ранки 1-3 numactl-привязаны к CPU 8-15/16-23/24-31, и
pin на 0..7 либо отбрасывается ядром, либо клампит всех воркеров на одно
allowed-CPU. Падение с 9.4 до **1.4 tok/s** (×7 регрессия). Скрипт явно проверяет
этот env и падает с ошибкой, если он = 1.

### Указать другую модель TP-4

```bash
PT_Q8_SOA=1 PT_MODEL=$HOME/gguf_models/mistral-7b-Q4_K_M.gguf \
    bash scripts/run_tp_elbrus.sh --greedy "Write code in Python"
```

Логи: `run_logs/tp4_rank{0,1,2,3}.log`. Output печатает только rank 0.

---

## 5. Бенчмарки и сравнение с llama.cpp

### Бенчмарк PromeTorch TP-4

```bash
PT_Q8_SOA=1 bash scripts/run_tp_elbrus.sh --greedy "Write code"
# смотреть tok/s в run_logs/tp4_rank0.log
```

### Fair compare с llama.cpp (32 потока, тот же NUMA interleave)

```bash
bash scripts/elbrus_llama_bench.sh
# результаты в /tmp/llama_bench.log
```

Скрипт прогоняет `~/llama.cpp/build/bin/llama-bench` через
`numactl --interleave=all -t 32 -p 32 -n 64 -r 2` для всех моделей.

### Реальные числа (из BENCH_ELBRUS.md, 2026-05-03)

**qwen3:4b Q4_K_M, decode tok/s:**

| Конфигурация | tok/s | Speedup |
|--------------|------:|---------|
| llama.cpp 32t pthread (pure-C) | 3.3 | baseline |
| PromeTorch 1-proc 32t plain | 2.8 | ×0.85 |
| PromeTorch 1-proc 24t + interleave=all | 3.8 | ×1.15 |
| PromeTorch 1-proc 30t + interleave=all + Q4_K prefetch | 4.7 | ×1.42 |
| PromeTorch TP-4 SHM (без Q8 SoA) | 7.7 | ×2.3 |
| **PromeTorch TP-4 + Q8 SoA4 (PT_Q8_SOA=1)** | **9.4** | **×2.85** |
| **PromeTorch TP-4 + Q8 SoA4 + persistent ThreadPool 8t** | **10.6** | **×3.2** |
| **PromeTorch TP-4 + fused QKV + AVX2 attn + Q8 SiLU+quant** ★ | **11.4** | **×3.5 lossless ceiling** |
| PromeTorch TP-4 + LayerSkip 12 alt (lossy) | 15.5 | ×4.7 |

### Speedups vs llama.cpp 32t (по моделям)

| Модель | PromeTorch | llama.cpp 32t | Ratio |
|--------|-----------:|--------------:|------:|
| qwen3-1.7B | 17.1 (TP-4) | 2.7 | **×6.3** |
| qwen3-4B | 10.9 (TP-4) | 1.8 | **×6.0** |
| gemma3-4B | 6.7 (TP-4) | 1.3 | **×5.2** |
| mistral-7B | 8.5 (TP-4) | 1.7 | **×4.9** |
| phi3.5-mini | 6.4 (TP-4) | 2.1 | **×3.1** |

11.4 tok/s lossless ceiling на qwen3-4B закреплён disassembly-анализом
(см. BENCH_ELBRUS.md): inner loop `q8_soa4_gemv` упаковывает 6 ops/cycle на
6-wide VLIW — peak instruction density, дальше не ускоряется без hand-asm.

---

## 6. Поддерживаемые модели

10/10 GGUF моделей работают на Эльбрусе (по состоянию на 2026-05-03):

| Модель | Mode | tok/s | Примечание |
|--------|------|------:|------------|
| qwen3-1.7B | TP-4 | 17.1 | sweet-spot, ×6.3 vs llama.cpp |
| qwen3-4B | TP-4 | 10.9 | baseline 11.4 — production target |
| qwen3-8B | SP | 2.6 | TP-4 OOM |
| qwen3-14B | SP | 1.5 | большая модель, только SP |
| qwen2.5-7B | SP | 2.9 | TP-4 OOM |
| mistral-7B | TP-4 | 8.5 | Llama-architecture compat |
| gemma3-4B | TP-4 | 6.7 | post-norm wire fix `0ba114a` |
| phi3.5-mini | TP-4 | 6.4 | mmap split fix `d9dce9e` |
| llama3-8B | SP | 2.7 | TP-4 OOM |
| deepseek-coder-7B | SP | 3.0 | rope.scale_linear legacy ключ `81a79bd` |
| qwen3-0.6B | — | — | capacity issue, не code-fixable |

**TP-4 OOM:** ~32 ГБ peak per rank, на 4 nodes = 128 ГБ. На моделях >7B parameter
+ KV-cache + activations это превышает 32 ГБ DDR на ноду. Для таких — SP режим.

**SP моделей пока без TP:** портирование на k-slice требует пересчёта raw-block
boundaries для конкретной FFN/attention shape. Roadmap.

---

## 7. Подводные камни / Troubleshooting

### Линкер: undefined reference to `torch::autograd::GradMode::get_enabled_()`

Симптом: `ld: test_tuda.cpp.o: in function 'at::Tensor::add(...)': undefined
reference to torch::autograd::GradMode::get_enabled_()` при сборке
`tuda_tests`.

Root cause: `test_tuda.cpp` использует `Tensor::add()` который inline-вызывает
GradMode::is_enabled() из autograd. На Linux ld строгий — нужен явный
`target_link_libraries(tuda_tests PRIVATE torch_autograd)`.

Фикс уже в `CMakeLists.txt` (commit 2026-05-04). Если ты на старой ветке —
обнови репо: `git pull && rm -rf build_elbrus && ./scripts/build-elbrus.sh`.

**Если `torch_autograd` целиком не нужен** (например на Альт под Эльбрус
без порта PyTorch headers), используй standalone-тесты — они линкуются
ТОЛЬКО с `aten_cpu`:

```bash
cmake --build build_elbrus --target tuda_tests_standalone -j 16
./build_elbrus/tuda_tests_standalone   # покажет PASS/FAIL по TUDA primitives
cmake --build build_elbrus --target linq_tests -j 16
./build_elbrus/linq_tests
```

Эти тесты проверяют только TUDA layer (VecF, sgemm, sgemv, vectorized math)
и LinQ — без `at::Tensor`, без `torch_autograd`, без PyTorch.

### Сборка падает на `cannot open source file "eml/cblas.h"` (catastrophic error #1696)

Симптом: aten_cpu валится с 9 errors про `eml_disabled`, `CblasRowMajor`,
`cblas_sgemm` и финалом `catastrophic error #1696: cannot open source file
"eml/cblas.h"`. CMake при этом пишет `EML BLAS: ON` — обманчиво, это
только нашёл `libeml_mt.so`, но header `<eml/cblas.h>` живёт в
`/opt/mcst/eml/include/` и не подхватывается LCC/gcc-elbrus автоматически.

Фикс уже в `CMakeLists.txt`: `find_path(EML_INCLUDE_DIR eml/cblas.h ...)`
ищет header в `/opt/mcst/eml/include`, `/usr/include`,
`/usr/local/include`, `/opt/eml/include` и добавляет в include path для
`aten_cpu`. Если CMake пишет `EML headers not found` — установи
`eml-devel` (см. раздел 1) либо проверь:

```bash
find /opt /usr -name "cblas.h" 2>/dev/null | grep eml
```

Должен вернуть `/opt/mcst/eml/include/eml/cblas.h` или аналог.

### `lcc: error: incorrect argument for "-mtune" switch`

**`-mtune` больше не передаётся по умолчанию.** Каждый LCC release
принимает разный набор моделей (`elbrus-8c`, `elbrus-8c2`, `elbrus-16c`,
...), `-mtune=elbrus-vN` (ISA-формат) LCC не понимает в принципе. Любой
default ломал сборку на каких-то машинах. Компилятор сам подберёт
tuning под `-march`.

Если хочешь явный `-mtune` (например для cross-build):

```bash
PT_E2K_MTUNE=elbrus-8c2 ./scripts/build-elbrus.sh
# или для cmake напрямую:
cmake .. -DPT_E2K_MTUNE=elbrus-16c
```

### `-march=elbrus-8c` unrecognised — старые версии LCC

Симптом: `lcc: unrecognized command line option '-march=elbrus-8c'`.
Решение: использовать ISA-версии (`elbrus-vN`). `scripts/build-elbrus.sh`
автоматически детектит:

| Машина          | ISA | По умолчанию `-march`  |
|-----------------|-----|------------------------|
| E2C+, E4C, 4×4C | v3  | `elbrus-v3`            |
| E8C             | v4  | `elbrus-v4`            |
| E8C2 / 8СВ      | v5  | `elbrus-v5`            |
| E16C            | v6  | `elbrus-v6`            |

Override:

```bash
# Бинарь под v4, кросс-build с E8C2:
PT_E2K_MARCH=elbrus-v4 ./scripts/build-elbrus.sh
```

### `__builtin_e2k_qpmaddubsh is not supported for current cpu mode`

Симптом: на E4C (v3) / E8C (v4) LCC выдаёт ошибку:
```
error: built-in function "__builtin_e2k_qpmaddubsh" is not supported
       for current cpu mode
```

Root cause: VNNI-intrinsics (`qpmaddubsh`, `qpfmuls`, `qpfadds`, ...)
доступны только с v5 (E8C2). На v3/v4 их нет.

Фикс уже в коде (commit e8c917a): макрос `PT_E2K_VNNI` =
`defined(__e2k__) && defined(__iset__) && __iset__ >= 5`. На v3/v4 авто
активируется scalar fallback в `torch/io/q8_soa_repack.h`. Q8 SoA4 path
будет недоступен на v3/v4 — Q4_K dequant kernel запустится в скалярном
режиме (медленнее ~3× но работает).

### Бинарь не запускается: "Ошибка формата выполняемого файла"

Симптом: сборка прошла, но запуск даёт
```
/path/to/binary: cannot execute binary file: Exec format error
```

Root cause: бинарь собран под более новый ISA чем у текущего процессора.
До commit 9e72494 CMakeLists хардкодил `-mtune=elbrus-8c2` (v5+).
LCC на E8C (v4) **принимал этот флаг как warning, не error**, поэтому
`check_cxx_compiler_flag` врал — `HAS_MTUNE_8C2=true`, генерировался v5
бинарь.

Фикс: `scripts/build-elbrus.sh` теперь детектит ISA через
`lcc --target-name` / `lscpu` / `/proc/cpuinfo`. Чистая пересборка:

```bash
rm -rf build_elbrus && ./scripts/build-elbrus.sh
```

### CMake: "lcc++ is not a full path and was not found in the PATH"

Симптом при reconfigure:
```
CMake Error at CMakeLists.txt:3 (project):
  The CMAKE_CXX_COMPILER: lcc++ is not a full path and was not found
  in the PATH.
```

Root cause: `scripts/build-elbrus.sh` экспортировал `CXX="lcc++"` —
имя без пути, а CMake требует absolute path для toolchain.

Фикс уже в коде (commit e8c917a): `CXX="$(command -v lcc++)"` отдаёт
full path. Просто `git pull` и пересобрать.

### Тесты `TensorImplTest.ReferenceCount` / `DeviceTest.InvalidStringThrows` падают

Эти тесты были **некорректны** на всех платформах (просто никто не
обнаружил на Windows). Фикс в commit 9e72494:

- `TensorImplTest.ReferenceCount` проверял intrusive `ref_count_`, но
  `make_tensor_impl` возвращает `std::shared_ptr` — копирование не
  дёргает `retain()`. Заменено на `impl.use_count()`.
- `DeviceTest.InvalidStringThrows` ожидал `std::runtime_error`, но
  `PT_ERROR` throws `c10::Error : public std::exception` (не
  `runtime_error`). Заменено на `EXPECT_THROW(..., c10::Error)`.

### Сборка падает с `omp.h: No such file` или `cblas.h not found`

На свежей Альт-инсталляции под Эльбрус (проверено 2026-05-04) **по
умолчанию НЕТ** пакетов `libomp11-devel` и `eml-devel`. CMake при этом
проходит, но `aten_cpu` валится при компиляции с десятком ошибок. Фикс:

```bash
apt-get install -y eml-devel libomp11-devel libnuma-devel
rm -rf build_elbrus && ./scripts/build-elbrus.sh
```

После установки `eml-devel` CMake должен залогировать `EML found`,
после `libomp11-devel` — `Found OpenMP_CXX`. Если всё ещё нет — проверь
include-пути в выводе CMake.

### Тренировка/inference умирает при SSH disconnect

```bash
loginctl enable-linger $USER
```

Без linger'а systemd-logind убьёт все процессы. Касается inference, тренировки,
tmux-сессий. См. JOURNAL.md 2026-04-16.

### EML SIGILL при cblas_sgemm из pthread

Симптом: SIGILL (illegal instruction) при первом вызове `cblas_sgemm` из любого
pthread, даже на 64×64 single-threaded матрице.

Root cause (2026-04-01): `cblas_sgemm` на E2K работает **только из main thread**.
Любой pthread/std::thread → SIGILL.

Фикс уже в коде: убраны все pthread NUMA-обёртки, EML обрабатывает NUMA через
свой внутренний OpenMP. См. CMakeLists.txt:181-184 комментарий.

### `PT_PIN_THREADS=1` в TP режиме

**НЕ ставить.** Падение с 9.4 до 1.4 tok/s. Скрипт `run_tp_elbrus.sh` падает с
ошибкой при таком env. Подробнее — секция 4.2 выше.

### `numactl` ругается "Conflicting policies"

Не использовать `--membind` и `--preferred` одновременно. На Эльбрусе numactl
строже чем на x86 — exit с ошибкой и rank умирает тихо. В TP режиме —
**только `--membind`**. См. `run_tp_elbrus.sh:50-52` комментарий.

### qwen3-4B TP-4 показывает 7.7 tok/s вместо 11.4

Забыл `PT_Q8_SOA=1`. Без него используется legacy GEMV path. **Этот баг ловят
20+ раз подряд — всегда проверять env первым делом.**

### LCC quirks

| Проблема | Workaround |
|----------|-----------|
| Structured bindings в лямбдах | Использовать поля структуры |
| `throw` внутри `#pragma omp parallel` | Вынести `throw` за пределы omp |
| Variadic macro `##__VA_ARGS__` | Явный `if/throw` |
| LTO + ar wrapper | `-fno-lto` по умолчанию |
| C++20 features | Не поддерживается, использовать C++17 |
| `-fwhole` | Не использовать — генерит EIR который `/usr/bin/ld` не принимает |

### phi3.5-mini не загружается / 0 токенов

Был баг mmap split на split-tensor блоках Q4_K_M. Фикс — commit `d9dce9e`. Если
сборка свежая, баг уже исправлен.

### deepseek-coder-7B даёт garbage output

GGUF использует legacy ключ `rope.scale_linear` вместо `rope.scaling.factor`.
Фикс — commit `81a79bd`. Проверить наличие в build_elbrus.

### gemma3-4B TP-4 даёт мусор

Post-norm wire не был подключён в TP режиме. Фикс — commit `0ba114a`.

### `/dev/shm/prometorch_ddp_*` остался от прошлого прогона

Если предыдущий TP-4 упал не штатно — SHM сегмент не был очищен. Симптом:
второй запуск висит на `shm_open`. Чистить:

```bash
rm -f /dev/shm/prometorch_ddp_*
```

---

## 8. Известные ограничения

- **TP-4 OOM на моделях >7B** — ~32 ГБ peak per rank; для qwen3-8B/14B,
  qwen2.5-7B, llama3-8B, deepseek-7B используем SP режим.
- **MoE архитектуры не поддерживаются** — ни qwen2-moe, ни mixtral.
- **Tied weights крашат для gemma3:27b** (известно для x86 build тоже).
- **`item()` в Python биндингах** возвращает 0 на float32 тензорах (E2K-specific
  dtype dispatch баг). Workaround: `tolist()[0]`.
- **`from_numpy()` на int64** несовместим. Использовать `np.int32` + `.long()`.
- **`pt.tensor([list])`** не принимает Python lists — обернуть в `np.array(...)`.
- **promeserve target** (Ollama-killer inference server) ещё не собирался на
  сервере — TODO.
- **`-fwhole` / `-fwhole-shared`** отключены — LCC EIR не линкуется системным
  `/usr/bin/ld`. Кросс-TU оптимизация частичная.
- **Lossless ceiling 11.4 tok/s** на qwen3-4B TP-4 закреплён disassembly. Дальше
  только hand-asm или EAGLE/спекулятивный декод.

---

## 9. PIR 250M training

Опционально — тренировка PIR 342M архитектуры (родственник Mamba/HGRN/RWKV) в
4-процесс Local SGD (file-based weight averaging, **не** DDP gradient AllReduce).

```bash
loginctl enable-linger $USER
for node in 0 1 2 3; do
  PT_NO_NUMA_POOL=1 OMP_NUM_THREADS=8 OMP_PLACES=cores OMP_PROC_BIND=close \
  numactl --cpunodebind=$node --preferred=$node \
  ./build_elbrus/examples/pir/train_pir_elbrus \
    --fused --full --batch_size 4 --rank $node --nprocs 4 \
    --max_steps 1000 --log_interval 50 --gen_interval 200 --gen_tokens 200 \
    --save_interval 200 --save_dir checkpoints \
    --grad_accum 10 --lr 0.0006 \
    --data data/russian_mega.txt &
done
```

Здесь `--preferred` допустим (Local SGD — не TP, нет numactl strict-conflict).

Реальные результаты (loss / tok/s на тренировке):

| Step | Loss | Perplexity | tok/s | Сэмпл генерации |
|------|------|-----------:|------:|-----------------|
| 200  | 1.41 | 4.1 | 158 | "соположение", "Кроины" |
| 400  | 1.23 | 3.4 | 147 | "Первой", "специального", "военных" |
| 600  | 1.15 | 3.1 | 147 | "Российская", "города", "музей" |
| 800  | 1.04 | 2.8 | 147 | "В России", "полагается", "15 марта 2008 года" |

Backward fix 2026-04-18 (commit полная сессия): `embedding`/`parallel_scan`/
`gate-value` backward были stub'ом, теперь полноценный.

---

## 10. Ссылки

- [BENCH_ELBRUS.md](https://github.com/barometech/PromeTorch/blob/main/BENCH_ELBRUS.md) — полная матрица бенчмарков, peak compute
  disassembly анализ, scaling sweeps
- [docs/elbrus/README_ELBRUS_RU.md](elbrus/README_ELBRUS_RU.md) — детальный
  архитектурный гайд по TUDA E2K, EML, NUMA-aware GEMM
- [docs/elbrus_report/ELBRUS_REPORT_v2.md](elbrus_report/ELBRUS_REPORT_v2.md) —
  отчёт о производительности для МЦСТ
- [docs/elbrus_report/PROMETORCH_ELBRUS_ARTICLE.pdf](elbrus_report/PROMETORCH_ELBRUS_ARTICLE.pdf) —
  публикационная версия
- [JOURNAL.md](https://github.com/barometech/PromeTorch/blob/main/JOURNAL.md) — полная история фиксов (2026-04-12..2026-05-03)
- [scripts/build-elbrus.sh](https://github.com/barometech/PromeTorch/blob/main/scripts/build-elbrus.sh) — build entry-point
- [scripts/run_tp_elbrus.sh](https://github.com/barometech/PromeTorch/blob/main/scripts/run_tp_elbrus.sh) — TP-4 runner
- [scripts/run_1proc_elbrus.sh](https://github.com/barometech/PromeTorch/blob/main/scripts/run_1proc_elbrus.sh) — SP runner
- [scripts/elbrus_llama_bench.sh](https://github.com/barometech/PromeTorch/blob/main/scripts/elbrus_llama_bench.sh) — fair-compare
  с llama.cpp 32t
- [cmake/toolchains/e2k-elbrus.cmake](https://github.com/barometech/PromeTorch/blob/main/cmake/toolchains/e2k-elbrus.cmake) —
  LCC toolchain
