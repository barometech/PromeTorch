#!/bin/bash
# Волна абляций: 8 моделей ~70M, по одной на GPU, одинаковые данные/токены/расписание.
cd "$(dirname "$0")"
COMMON="--d 640 --gdn_heads 5 --params 70 --tokens 0.5 --T 2048 --bs_tokens 262144 --micro 8 --warmup 200 --data /root/data/pre --eval_every 200 --save_every 100000"
run() { g=$1; name=$2; shift 2; mkdir -p /root/runs/$name
  CUDA_VISIBLE_DEVICES=$g nohup python train.py --name $name --out /root/runs/$name $COMMON "$@" > /root/runs/$name/out.log 2>&1 & }
run 0 tf      --layers "attn*12" --lr 3e-3
run 1 tf_lr15 --layers "attn*12" --lr 1.5e-3
run 2 pir     --layers "pir*12"  --lr 3e-3 --pir_np 4
run 3 gdn     --layers "gdn*12"  --lr 3e-3
run 4 pir2    --layers "pir2*12" --lr 3e-3
run 5 pir2nd  --layers "pir2nodiag*12" --lr 3e-3
run 6 pir2neg --layers "pir2*12" --lr 3e-3 --neg_eig 1
run 7 hyb     --layers "pir2*5,attn,pir2*5,attn" --lr 3e-3
sleep 2; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
