#!/bin/bash
# FP8 GEMM 优化精度 A/B：base / opt / opt_bf16 依次起服务，各跑
#   1) logprob 探针第 1 遍  2) GSM8K 全量 1319 题 5-shot  3) MGSM-en 250 题（chat API）  4) logprob 探针第 2 遍
# 变体定义与 ../e2e_ab.sh 相同。用法: VARIANTS="base opt opt_bf16" bash acc_ab.sh
#   GSM_ONLY=1 GSM_REPEATS=3：只重复跑 GSM8K（估计运行间方差），跳过 logprob 探针与 MGSM
A=$(cd "$(dirname "$0")" && pwd)
BENCH=/root/workspace/bench
CFG=/opt/sglang/python/sglang/kernels/ops/gemm/configs
STASH=$A/../configs_stash
VARIANTS=${VARIANTS:-"base opt opt_bf16"}
OUT=$A/runs/$(date +%Y%m%d_%H%M%S); mkdir -p $OUT $STASH
URL=http://127.0.0.1:30000

restore_cfg() { mv $STASH/*.json $CFG/ 2>/dev/null; true; }
trap 'restore_cfg; [ -n "$SPID" ] && kill -- -$SPID 2>/dev/null' EXIT
stop_server() {
  [ -n "$SPID" ] && kill -- -$SPID 2>/dev/null
  for i in $(seq 120); do pgrep -f "sglang.launch_server" >/dev/null || break; sleep 2; done
  pkill -9 -f "sglang.launch_server" 2>/dev/null; sleep 10; SPID=
}
flush() { curl -s -X POST $URL/flush_cache >/dev/null; sleep 2; }

for V in $VARIANTS; do
  echo "######## [$(date +%T)] variant=$V"
  restore_cfg
  ENVS=()
  case $V in
    base) mv $CFG/*"AMD_Instinct_MI325X,dtype=fp8_w8a8,block_shape=[32, 32].json" $STASH/ 2>/dev/null
          ENVS=(SGLANG_OPT_HIP_MULTI_GROUP_QUANT=0) ;;
    opt) ;;
    opt_bf16) ENVS=(SGLANG_OPT_HIP_BLOCK_FP8_BF16=1) ;;
  esac
  D=$OUT/$V; mkdir -p $D
  LOG=$D/server.log
  (cd $BENCH && exec setsid env "${ENVS[@]}" ./launch_server_vllm_like.sh > $LOG 2>&1) &
  SPID=$!
  for i in $(seq 180); do
    grep -q "ready to roll" $LOG && break
    kill -0 $SPID 2>/dev/null || break
    sleep 5
  done
  if ! grep -q "ready to roll" $LOG; then echo "!! $V server failed"; tail -30 $LOG; stop_server; continue; fi
  echo "-- config lookup: default=$(grep -c 'Using default W8A8' $LOG) tuned=$(grep -c 'Using configuration from' $LOG)"

  [ -z "$GSM_ONLY" ] && { flush; python3 -I $A/logprob_probe.py --out $D/probe_1.json 2>&1 | tail -1; }
  for r in $(seq ${GSM_REPEATS:-1}); do
    G=$D/gsm8k_$r; mkdir -p $G
    flush
    (cd $G && python3 -m sglang.test.few_shot_gsm8k --data-path $A/data/gsm8k_test.jsonl \
        --num-questions 1319 --parallel 64 --max-new-tokens 512 > $G/gsm8k.log 2>&1)
    echo "-- gsm8k[$r] $(grep -E '^Accuracy|^Invalid' $G/gsm8k.log | tr '\n' ' ')"
  done
  [ -n "$GSM_ONLY" ] && { stop_server; continue; }
  flush
  (cd $D && python3 -m sglang.test.run_eval --base-url $URL --eval-name mgsm_en --num-examples 250 \
      --num-threads 64 --max-tokens 2048 --temperature 0 > $D/mgsm_en.log 2>&1)
  echo "-- mgsm_en $(grep -iE "score|accuracy" $D/mgsm_en.log | tail -2 | tr '\n' ' ')"
  flush; python3 -I $A/logprob_probe.py --out $D/probe_2.json 2>&1 | tail -1
  stop_server
done
restore_cfg
echo "ACC_DONE $OUT"
