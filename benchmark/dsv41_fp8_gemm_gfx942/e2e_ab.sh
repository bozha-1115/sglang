#!/bin/bash
# FP8 GEMM 优化端到端 A/B：base / opt / opt_bf16 三个变体依次起服务、sanity、跑子矩阵，最后抓 trace。
#   base     : /opt/sglang 检出 $BASE_REF（原版 a512ebfa26）
#   opt      : 检出 $OPT_REF（优化分支）
#   opt_bf16 : opt + SGLANG_OPT_HIP_BLOCK_FP8_BF16=1（prefill BF16 权重缓存）
# 用法: VARIANTS="base opt opt_bf16" N=32 bash e2e_ab.sh
D=$(cd "$(dirname "$0")" && pwd)
BENCH=/root/workspace/bench
SGL=/opt/sglang  # 运行用的 SGLang（源码安装）；脚本会切换它的版本，所以本脚本不能放在 $SGL 里运行
OUT_ROOT=${OUT_ROOT:-/root/workspace/fp8_gemm_tune}  # 测试输出与数据（不进 git）
BASE_REF=${BASE_REF:-a512ebfa2615b979c31c455af5d4817669c9105c}  # 原版 a512ebfa26（按提交号，不随分支移动）
OPT_REF=${OPT_REF:-dsv41-flash-gfx942-fp8-gemm}
[ -z "$(git -C $SGL status --porcelain)" ] || { echo "!! $SGL 有未提交改动，拒绝切换分支"; exit 1; }
VARIANTS=${VARIANTS:-"base opt opt_bf16"}
N=${N:-32}
OUT=$OUT_ROOT/e2e/$(date +%Y%m%d_%H%M%S); mkdir -p $OUT
URL=http://127.0.0.1:30000

restore_cfg() { git -C $SGL checkout -q --detach $OPT_REF; }  # 结束/中断时回到优化分支
trap 'restore_cfg; [ -n "$SPID" ] && kill -- -$SPID 2>/dev/null' EXIT

stop_server() {
  [ -n "$SPID" ] && kill -- -$SPID 2>/dev/null
  for i in $(seq 120); do pgrep -f "sglang.launch_server" >/dev/null || break; sleep 2; done
  pkill -9 -f "sglang.launch_server" 2>/dev/null; sleep 10; SPID=
}

for V in $VARIANTS; do
  echo "######## [$(date +%T)] variant=$V"
  ENVS=()
  case $V in
    base) git -C $SGL checkout -q --detach $BASE_REF ;;
    opt) git -C $SGL checkout -q --detach $OPT_REF ;;
    opt_bf16) git -C $SGL checkout -q --detach $OPT_REF; ENVS=(SGLANG_OPT_HIP_BLOCK_FP8_BF16=1) ;;
  esac
  echo "-- sglang: $(git -C $SGL rev-parse --abbrev-ref HEAD) $(git -C $SGL log -1 --format=%h)"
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
