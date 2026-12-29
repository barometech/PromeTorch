# PromeTorch — STATS (auto-generated)

**НЕ редактировать вручную.** Сгенерировано `scripts/gen_stats.py` из
исходников. README/docs должны ссылаться на эти числа, не хардкодить их.
CI-гейт: `python scripts/gen_stats.py --check`.

Это **статические счётчики исходного кода**, а не число работающих или
проверенных возможностей: класс `*Backward` не означает проверенную производную,
определение `__global__` — рабочее ядро, макрос `TEST` — выполненный тест.
Число реально выполненных тестов даёт только `ctest` (CI: `.github/workflows/ci.yml`).

HEAD: `d42437a8`

| Метрика | Значение | Что считается |
|---------|---------:|---------------|
| Backward functions | 121 | классы/структуры `*Backward` в `torch/csrc/autograd/functions/` |
| CUDA kernels | 239 | определения `__global__` в `aten/src/ATen/cuda/*.cu` |
| Optimizers | 16 | классы `: public Optimizer` в `torch/optim/` |
| LR schedulers | 16 | классы `*LR`/`*Scheduler`/... в `torch/optim/lr_scheduler.h` |
| Test macros (gtest) | 1003 | `TEST`/`TEST_F`/`TEST_P`/`TYPED_TEST` в `test/`, `tests/` (с `<gtest/gtest.h>`), включая не собираемые по умолчанию |
| Standalone test programs | 19 | тест-программы со своим `main()` без gtest в `test/`, `tests/` |
| Строк C++/headers (всё) | 194,931 | все tracked `.cpp/.h/.hpp`, включая тесты и примеры |
| Строк C++/headers (ядро) | 121,367 | только `c10/`, `aten/`, `torch/` |
| Строк CUDA | 15,718 | все tracked `.cu/.cuh` |
| Строк Python | 29,864 | все tracked `.py` |
