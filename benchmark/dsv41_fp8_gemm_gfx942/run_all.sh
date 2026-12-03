#!/bin/bash
# 6 个 decode 形状各占一张卡（GPU0-5），prefill 形状分两组顺序跑在 GPU6/7
D=$(cd "$(dirname "$0")" && pwd)
SHAPES=("1792 5120" "25600 6144" "4096 1280" "5120 1024" "5120 288" "576 5120")
cd /tmp
i=0
for s in "${SHAPES[@]}"; do
  set -- $s
  HIP_VISIBLE_DEVICES=$i python3 $D/tune_fp8_gemm.py --n $1 --k $2 --mode decode --out $D/results > $D/logs/decode_$1_$2.log 2>&1 &
  i=$((i+1))
done
( for s in "${SHAPES[@]:0:3}"; do set -- $s; HIP_VISIBLE_DEVICES=6 python3 $D/tune_fp8_gemm.py --n $1 --k $2 --mode prefill --out $D/results > $D/logs/prefill_$1_$2.log 2>&1; done ) &
( for s in "${SHAPES[@]:3:3}"; do set -- $s; HIP_VISIBLE_DEVICES=7 python3 $D/tune_fp8_gemm.py --n $1 --k $2 --mode prefill --out $D/results > $D/logs/prefill_$1_$2.log 2>&1; done ) &
wait
echo ALL_DONE
