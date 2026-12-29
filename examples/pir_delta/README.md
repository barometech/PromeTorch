# PIR-Δ на PromeTorch

Языковая модель на gated delta rule (arXiv:2412.06464), которую учит PromeTorch: свои CUDA-ядра
delta rule (`aten/src/ATen/cuda/DeltaRuleBF16.cu`) и слитый тренер `train_pir_delta.cu`.
Модель по умолчанию: 236 млн параметров, 16 слоёв, d=1024, 8 голов по 128, SwiGLU 2752, словарь 16064
(токенизатор `ru_bpe_16k`), связанные эмбеддинги.

Требования: GPU NVIDIA sm_80 и новее (A100, H100, RTX 30xx/40xx), CUDA 12, cuBLAS; для нескольких GPU — NCCL.

## Сборка

```bash
nvcc -O3 -arch=sm_80 -o train_pir_delta train_pir_delta.cu ../../aten/src/ATen/cuda/DeltaRuleBF16.cu -lcublas
# несколько GPU:
nvcc -O3 -arch=sm_80 -DPT_NCCL -o train_pir_delta train_pir_delta.cu ../../aten/src/ATen/cuda/DeltaRuleBF16.cu -lcublas -lnccl
```

## Данные

Тренеру нужен один файл токенов uint16 (`--data`); последние `--val_tokens` токенов — валидация.
Корпус из Википедии и FineWeb2-HQ на русском готовит `../pir_torch/data_prep.py` (шарды + `val.bin`):

```bash
python ../pir_torch/data_prep.py --out data --spm ru_bpe_16k.model --hq_files 20 --workers 64
cat data/wiki_*.bin data/hq_*.bin data/val.bin > train.u16   # хвост wiki_0000 из обучения убрать по data/VAL_FROM
```

## Обучение

Одна GPU:

```bash
./train_pir_delta --data train.u16 --val_tokens 5000000 --micro 8 --bs_tokens 524288 \
  --steps 8010 --warmup 300 --lr 2e-3 --wd 0.1 --log 20 --val 500 --save 500 --out ck/pre
```

8 GPU (каждый процесс — своя карта):

```bash
export NCCL_P2P_LEVEL=SYS   # в контейнерах NCCL иначе может выбрать медленный обмен через SHM
for r in 0 1 2 3 4 5 6 7; do RANK=$r WORLD_SIZE=8 LOCAL_RANK=$r ./train_pir_delta --data train.u16 ... & done; wait
```

Продолжение: `--init ck/pre_step2000.bin --init_opt ck/pre_step2000.opt --start 2000`.

SFT на диалогах (`train.u16`, `train.maskbits`, `train.docidx` и то же для `val`; потеря только на ответе):

```bash
./train_pir_delta --sft sftdir --init ck/pre_step3500.bin --micro 8 --bs_tokens 524288 --steps 1364 --warmup 50 --lr 3e-4 --out ck/sft
```

## Беседа

```bash
pip install sentencepiece numpy
python gen_prome.py --exe ./train_pir_delta --w ck/sft_step1364.bin --spm ru_bpe_16k.model --mode chat
```

Тренер в режиме `--serve` отдаёт логиты, `gen_prome.py` сэмплирует (жадно и t=0.5, top_p 0.9).

## Проверка правильности

`tests/` сверяет ядра с эталоном fp64 и замеряет их рядом с PyTorch+fla (PyTorch нужен только как оракул);
`ref_check.py` + `cmp_grads.py` сверяют потерю и градиенты всего тренера с PyTorch на одном пакете,
`./train_pir_delta --check batch.bin --init w.bin --grads g.bin` — режим сверки, `PT_PROF=1` — хронометраж стадий.

## Цифры (A100 SXM4 40 ГБ)

| | шаг 8×2048 токенов | токенов/с |
|---|---:|---:|
| PyTorch eager + fla | 472,8 мс | 34 654 |
| PyTorch + torch.compile + fla | 278,5 мс | 58 829 |
| PromeTorch | 215,6 мс | 76 000 |

8×A100: 576 тыс. токенов/с. Кривая валидации при обучении с нуля совпадает с PyTorch на тех же шагах
(подробно — `JOURNAL.md`, запись 2026-12-29).
