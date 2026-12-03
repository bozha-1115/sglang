#!/bin/bash
# 【常规对比测试】做完优化后的快速 A/B：几个变体依次起服务、sanity、跑代表场景，最后出对比表。
# 用法:
#   bash e2e_ab.sh                                   # base / opt / opt_bf16，5 个代表场景，每场景 32 请求（约 1 小时）
#   VARIANTS="base opt_bf16" N=64 bash e2e_ab.sh
#   SCENARIOS="32768/512/0 131072/512,1024/0" bash e2e_ab.sh
# SCENARIOS：空格分隔的若干组 "ISL/OSL/CACHE"，组内可用逗号列多个值，取笛卡尔积；同一组共用一次长度预热。
# CAPTURE_VARIANT：在该变体上额外抓 64K/2K trace（none 不抓）。
# 输出：$OUT_ROOT/e2e/<时间>/{server_<变体>.log, sanity_<变体>.log, res_<变体>.jsonl, compare.md}
D=$(cd "$(dirname "$0")" && pwd)
source $D/common.sh
VARIANTS=${VARIANTS:-"base opt opt_bf16"}
N=${N:-32}
SCENARIOS=${SCENARIOS:-"32768,65536/512/0 131072/512/0,0.3 131072/1024/0"}
CAPTURE_VARIANT=${CAPTURE_VARIANT:-opt_bf16}
OUT=$OUT_ROOT/e2e/$(date +%Y%m%d_%H%M%S); mkdir -p $OUT

require_clean_sglang
trap cleanup EXIT
echo "== 常规对比测试 → $OUT"
echo "   变体: $VARIANTS | 场景组: $SCENARIOS | 每场景 $N 请求"

for V in $VARIANTS; do
  echo "######## [$(date +%T)] variant=$V"
  start_variant $V $OUT/server_$V.log || continue
  run_sanity $OUT/sanity_$V.log
  export LOGDIR=$OUT/logs_$V
  for S in $SCENARIOS; do
    IFS=/ read -r isls osls caches <<< "$S"
    ISLS="${isls//,/ }" OSLS="${osls//,/ }" CACHES="${caches//,/ }" $D/run_matrix_e2e.sh $N $OUT/res_$V.jsonl
  done
  if [ "$V" = "$CAPTURE_VARIANT" ]; then
    (cd $BENCH && SERVER_LOG=$OUT/server_$V.log ./capture_trace.sh) > $OUT/capture_$V.log 2>&1; tail -3 $OUT/capture_$V.log
  fi
  stop_server
done
python3 -I $D/compare_variants.py $OUT res | tee $OUT/compare.md
echo "E2E_DONE $OUT"
