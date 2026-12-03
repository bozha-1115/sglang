#!/bin/bash
# FP8 GEMM 优化端到端 A/B：base / opt / opt_bf16 三个变体依次起服务、sanity、跑子矩阵，最后抓 trace。
#   base     : 移走 6 个调参 JSON + SGLANG_OPT_HIP_MULTI_GROUP_QUANT=0（等价于未打补丁的代码路径）
#   opt      : 补丁默认行为（调参 JSON + split-K + 多 group 量化）
#   opt_bf16 : opt + SGLANG_OPT_HIP_BLOCK_FP8_BF16=1（prefill BF16 权重缓存）
# 用法: VARIANTS="base opt opt_bf16" N=32 bash e2e_ab.sh
D=$(cd "$(dirname "$0")" && pwd)
BENCH=/root/workspace/bench
CFG=/opt/sglang/python/sglang/kernels/ops/gemm/configs
STASH=$D/configs_stash
VARIANTS=${VARIANTS:-"base opt opt_bf16"}
N=${N:-32}
OUT=$D/e2e/$(date +%Y%m%d_%H%M%S); mkdir -p $OUT $STASH
URL=http://127.0.0.1:30000

restore_cfg() { mv $STASH/*.json $CFG/ 2>/dev/null; true; }
trap 'restore_cfg; [ -n "$SPID" ] && kill -- -$SPID 2>/dev/null' EXIT

stop_server() {
  [ -n "$SPID" ] && kill -- -$SPID 2>/dev/null
  for i in $(seq 120); do pgrep -f "sglang.launch_server" >/dev/null || break; sleep 2; done
  pkill -9 -f "sglang.launch_server" 2>/dev/null; sleep 10; SPID=
}

for V in $VARIANTS; do
  echo "######## [$(date +%T)] variant=$V"
  restore_cfg
  ENVS=()
  case $V in
    base) mv $CFG/*"AMD_Instinct_MI325X,dtype=fp8_w8a8,block_shape=[32, 32].json" $STASH/ 2>/dev/null
          for f in $D/configs/*.json; do [ -f "$CFG/$(basename "$f")" ] && echo "!! config still present"; done
          ENVS=(SGLANG_OPT_HIP_MULTI_GROUP_QUANT=0) ;;
    opt) ;;
    opt_bf16) ENVS=(SGLANG_OPT_HIP_BLOCK_FP8_BF16=1) ;;
  esac
  LOG=$OUT/server_$V.log
  (cd $BENCH && exec setsid env "${ENVS[@]}" ./launch_server_vllm_like.sh > $LOG 2>&1) &
  SPID=$!
  for i in $(seq 180); do
    grep -q "ready to roll" $LOG && break
    kill -0 $SPID 2>/dev/null || break
    sleep 5
  done
  if ! grep -q "ready to roll" $LOG; then echo "!! $V server failed"; tail -30 $LOG; stop_server; continue; fi
  grep -m1 "Load weight end" $LOG
  grep -m1 -E "max_total_num_tokens|KV Cache is allocated" $LOG
  echo "-- W8A8 config lookup:"; grep -oE "(Using configuration from|Using default W8A8)[^,]*,K=[0-9]+" $LOG | sed 's#.*/##' | sort | uniq -c

  (cd $BENCH && PORT=30000 ./sanity.sh) > $OUT/sanity_$V.log 2>&1; tail -1 $OUT/sanity_$V.log
  RES=$OUT/res_$V.jsonl
  # run_matrix_e2e.sh：原 run_matrix.sh 的副本，日志写入 $OUT 而不覆盖 bench/logs，且不做整目录备份
  export LOGDIR=$OUT/logs_$V
  ISLS="32768 65536" OSLS="512" CACHES="0" $D/run_matrix_e2e.sh $N $RES
  ISLS="131072" OSLS="512" CACHES="0 0.3" $D/run_matrix_e2e.sh $N $RES
  ISLS="131072" OSLS="1024" CACHES="0" $D/run_matrix_e2e.sh $N $RES
  if [ "$V" = "${CAPTURE_VARIANT:-opt_bf16}" ]; then
    (cd $BENCH && SERVER_LOG=$LOG ./capture_trace.sh) > $OUT/capture_$V.log 2>&1; tail -3 $OUT/capture_$V.log
  fi
  stop_server
done
restore_cfg
echo "E2E_DONE $OUT"
