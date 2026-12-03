#!/bin/bash
# 【全量性能测试】ISL {32K,64K,128K} × OSL {512,1K,2K} × cache {0,30,60,90}% 共 36 场景，并发 8，每场景 64 请求；
# 每个变体输出一张与历史矩阵同格式的汇总表（summarize_matrix.py）。
# 用法:
#   bash full_matrix.sh                              # 只测 opt_bf16（约 2.5 小时）
#   VARIANTS="base opt_bf16" bash full_matrix.sh     # 同时测原版作对照（约 6 小时）
#   ISLS="131072" OSLS="512" bash full_matrix.sh     # 只测部分场景
#   OUT=<已有输出目录> bash full_matrix.sh            # 中断后续跑：已完成的场景会跳过
#   PREFILL_COL=1 bash full_matrix.sh                # 汇总表加“实际 prefill tok/s”列
# 输出：$OUT_ROOT/full/<时间>/{server_<变体>.log, matrix_<变体>.jsonl, matrix_<变体>_summary.{md,csv}, compare.md}
D=$(cd "$(dirname "$0")" && pwd)
source $D/common.sh
VARIANTS=${VARIANTS:-opt_bf16}
N=${N:-64}
export ISLS=${ISLS:-"32768 65536 131072"} OSLS=${OSLS:-"512 1024 2048"} CACHES=${CACHES:-"0 0.3 0.6 0.9"}
OUT=${OUT:-$OUT_ROOT/full/$(date +%Y%m%d_%H%M%S)}; mkdir -p $OUT

require_clean_sglang
trap cleanup EXIT
echo "== 全量性能测试 → $OUT"
echo "   变体: $VARIANTS | ISL: $ISLS | OSL: $OSLS | cache: $CACHES | 每场景 $N 请求"

for V in $VARIANTS; do
  echo "######## [$(date +%T)] variant=$V"
  LOG=$OUT/server_$V.log; [ -f $LOG ] && LOG=$OUT/server_${V}_$(date +%H%M%S).log  # 续跑时不覆盖旧日志
  start_variant $V $LOG || continue
  run_sanity $OUT/sanity_$V.log
  LOGDIR=$OUT/logs_$V $D/run_matrix_e2e.sh $N $OUT/matrix_$V.jsonl
  echo "-- 汇总表: $OUT/matrix_${V}_summary.md"
  stop_server
done
[ $(ls $OUT/matrix_*.jsonl 2>/dev/null | wc -l) -gt 1 ] && python3 -I $D/compare_variants.py $OUT matrix | tee $OUT/compare.md
echo "FULL_DONE $OUT"
