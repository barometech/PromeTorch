# PIR на PyTorch: лаборатория и PIR-Δ

Код честного сравнения рекуррентных смесителей с вниманием и обучения разговорной модели
на русском. Ядра на GPU — flash-linear-attention (MIT); на CPU — эталонные реализации.

| Файл | Что делает |
|---|---|
| `scans.py` | диагональный скан (HGRN) и gated delta rule: fla-ядра на GPU, эталон на CPU |
| `models.py` | общий каркас LM; смесители `attn`, `pir`, `gdn`, `pir2`, `pir2nodiag`, гибриды строкой слоёв |
| `data_prep.py` | скачивание и токенизация (ru_bpe_16k) Википедии, FineWeb2-HQ, FineWeb-2 на машине |
| `train.py` | обучение на 1 GPU или DDP (`torchrun`), претрейн и SFT с маской ответа |
| `gen.py` | беседы и продолжения, всегда «промпт → ответ», жадно и с температурой |
| `test_cpu.py` | проверки: скан без NaN, delta-rule, fla против эталона (`python test_cpu.py gpu`) |
| `ablation_8gpu.sh` | волна сравнения: 8 моделей по ~70M, по одной на GPU |

Запуск на машине с 8 GPU:

```bash
pip install flash-linear-attention sentencepiece "huggingface_hub[hf_xet]" pyarrow
python data_prep.py --out /root/data/pre --spm ru_bpe_16k.model --hq_files 50 --fw2_files 1 --workers 64
bash ablation_8gpu.sh
torchrun --standalone --nproc_per_node 8 train.py --name main --layers "gdn*16" --d 1024 --gdn_heads 8 \
  --tokens 4.2 --T 2048 --bs_tokens 524288 --micro 8 --lr 2e-3 --warmup 500 --data /root/data/pre --out /root/runs/main
```

Результаты и выводы — в `JOURNAL.md`, запись от 2026-12-29.
