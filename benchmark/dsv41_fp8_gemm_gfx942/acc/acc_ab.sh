#!/bin/bash
# FP8 GEMM 优化精度 A/B：base / opt / opt_bf16 依次起服务，各跑
#   1) logprob 探针第 1 遍  2) GSM8K 全量 1319 题 5-shot  3) MGSM-en 250 题（chat API）  4) logprob 探针第 2 遍
# 变体定义与 ../e2e_ab.sh 相同（base 检出原版分支，opt/opt_bf16 检出优化分支）。用法: VARIANTS="base opt opt_bf16" bash acc_ab.sh
#   GSM_ONLY=1 GSM_REPEATS=3：只重复跑 GSM8K（估计运行间方差），跳过 logprob 探针与 MGSM
A=$(cd "$(dirname "$0")" && pwd)
BENCH=/root/workspace/bench
SGL=/opt/sglang  # 运行用的 SGLang（源码安装）；脚本会切换它的版本，所以本脚本不能放在 $SGL 里运行
OUT_ROOT=${OUT_ROOT:-/root/workspace/fp8_gemm_tune}  # 测试输出与数据（不进 git）
export GSM8K_DATA=${GSM8K_DATA:-$OUT_ROOT/acc/data/gsm8k_test.jsonl}  # GSM8K 测试集（logprob_probe / gsm8k_flips 也读它）
BASE_REF=${BASE_REF:-a512ebfa2615b979c31c455af5d4817669c9105c}  # 原版 a512ebfa26（按提交号，不随分支移动）
OPT_REF=${OPT_REF:-dsv41-flash-gfx942-fp8-gemm}
[ -z "$(git -C $SGL status --porcelain)" ] || { echo "!! $SGL 有未提交改动，拒绝切换分支"; exit 1; }
VARIANTS=${VARIANTS:-"base opt opt_bf16"}
OUT=$OUT_ROOT/acc/runs/$(date +%Y%m%d_%H%M%S); mkdir -p $OUT
URL=http://127.0.0.1:30000

restore_cfg() { git -C $SGL checkout -q --detach $OPT_REF; }  # 结束/中断时回到优化分支
trap 'restore_cfg; [ -n "$SPID" ] && kill -- -$SPID 2>/dev/null' EXIT
stop_server() {
  [ -n "$SPID" ] && kill -- -$SPID 2>/dev/null
  for i in $(seq 120); do pgrep -f "sglang.launch_server" >/dev/null || break; sleep 2; done
  pkill -9 -f "sglang.launch_server" 2>/dev/null; sleep 10; SPID=
}
flush() { curl -s -X POST $URL/flush_cache >/dev/null; sleep 2; }

for V in $VARIANTS; do
  echo "######## [$(date +%T)] variant=$V"
  ENVS=()
  case $V in
    base) git -C $SGL checkout -q --detach $BASE_REF ;;
    opt) git -C $SGL checkout -q --detach $OPT_REF ;;
    opt_bf16) git -C $SGL checkout -q --detach $OPT_REF; ENVS=(SGLANG_OPT_HIP_BLOCK_FP8_BF16=1) ;;
  esac
  echo "-- sglang: $(git -C $SGL rev-parse --abbrev-ref HEAD) $(git -C $SGL log -1 --format=%h)"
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
    (cd $G && python3 -m sglang.test.few_shot_gsm8k --data-path $GSM8K_DATA \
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
