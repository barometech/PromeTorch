# Тесты PromeTorch: три дерева и политика запуска

Число реально выполненных тестов даёт только `ctest`/`pytest`; `STATS.md` считает
макросы в исходниках, а не выполненные кейсы.

## `test/cpp/` — C++ (GoogleTest и самостоятельные программы), CTest

Имя CTest-теста для gtest-сьюта: `<исполняемый>.<Suite>.<Test>` (TEST_PREFIX в
`CMakeLists.txt`); несобранный бинарь регистрируется как `<исполняемый>_NOT_BUILT` и
падает. У каждого теста одна метка:

| Метка | Что | Где гоняется |
|-------|-----|--------------|
| `core` | `c10_tests`, `aten_tests`, `autograd_full_tests`, `optimizer_tests` | обязательный гейт `ci.yml` (Linux + Windows) и `build.yml` |
| `cpu` | остальные CPU-сьюты (`autograd_tests`, `optim_tests`, `data_tests`, `all_ops_tests`, `nn_*`, `attention_tests`, `edge_case_tests`, `ops_expansion_tests`, `distributed_tests`, `tuda_*`) | локально: `ctest -L '^(core\|cpu)$'` |
| `standalone` | `tests/test_*.cpp` — printf-проверки с кодом выхода | локально: `ctest -L '^standalone$'` |
| `posix-multiproc` | `ddp_tests`, `fsdp_tests` (fork, только POSIX) | локально |
| `cuda` | `tests/test_transformer_cuda_forward.cpp` (forward-smoke, нужен GPU) | регистрируется только при `PT_USE_CUDA=ON` |
| `nmcard-emulator`, `linq-emulator`, `generated` | за флагами `PT_USE_NMCARD`, `PT_USE_LINQ`, `PT_BUILD_GENERATED_TESTS` | локально |

Гейт: `ctest -R '^(c10_tests|aten_tests|autograd_full_tests|optimizer_tests)([.]|_NOT_BUILT$)' --no-tests=error --timeout 300`.
Пустая выборка, отсутствующий бинарь, падение, крэш и таймаут делают его красным.

Не зарегистрированы (осознанно): `test/cpp/test_mps.cpp` (только Apple/MPS),
`test/cpp/test_gguf_ddp.cpp` (нужен путь к GGUF-модели; собирается как `gguf_ddp_tests`).

Статус `standalone` на 1fe1c4a + A01: `test_to_autograd` падает (abort: CPU
`Tensor::to(Half)` не поддерживается — карточка A05); `test_autocast_wiring` проходит,
но проверяет только подключение autocast-преамбулы, а не корректность AMP — зелёный
статус не является приёмкой mixed precision.

## `python/tests/` — Python API, pytest

Гоняются против **установленного** пакета (`pip install .`/колесо) с реально
загруженным `_C`: `python/tests/conftest.py` прерывает сессию, если `_C` не загрузился;
`PT_TEST_REQUIRE_INSTALLED=1` дополнительно запрещает импорт из дерева исходников.
CI: job `python-tests` в `ci.yml` (колесо → чистый venv → `scripts/wheel_smoke.py` →
pytest из временного каталога). Допустимые пропуски — только явно условные (нет upstream
`torch` для interop-тестов), причины печатаются (`-rs`).

## `tests/promeserve/` — интеграция PromeServe, pytest

Поднимают реальный бинарь (`PROMESERVE_BIN`). В CI `PROMESERVE_STRICT=1`: занятый порт —
ошибка (а не skip всей сессии), сессия без единого прошедшего теста — провал. Тесты
инференса пропускаются, если нет модели (`has_model`) — это ожидаемо в CI.
