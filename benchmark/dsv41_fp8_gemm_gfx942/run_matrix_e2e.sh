#!/bin/bash
# 全量矩阵：ISL {32K,64K,128K} x OSL {512,1K,2K} x cache {0,30,60,90}%，并发 8
# 前提：服务已用 ./launch_server_vllm_like.sh --ep-size 8 启动
# 用法: ./run_matrix.sh [num_prompts] [results_file]
#   - 可中断后重跑：结果文件里已有的场景会跳过
#   - 只跑部分：ISLS="32768" OSLS="512 1024" CACHES="0 0.9" ./run_matrix.sh
cd /root/workspace/bench; LOGDIR=${LOGDIR:?}; mkdir -p "$LOGDIR"
MODEL=/models/DeepSeek-V4.1-Flash
URL=http://127.0.0.1:${PORT:-30000}
N=${1:-64}
RES=${2:-results/matrix.jsonl}
ISLS=${ISLS:-"32768 65536 131072"}
OSLS=${OSLS:-"512 1024 2048"}
CACHES=${CACHES:-"0 0.3 0.6 0.9"}
mkdir -p results logs

bench() {  # $1=dataset $2=out_len $3=num_prompts $4=output_file [$5=tag]
  python3 -m sglang.bench_serving --backend sglang --base-url $URL \
    --model $MODEL --served-model-name deepseek-v41-flash \
    --dataset-name custom --dataset-path $1 --sharegpt-output-len $2 \
    --num-prompts $3 --max-concurrency 8 --request-rate inf \
    --warmup-requests 0 --cache-report --disable-tqdm \
    --output-file $4 ${5:+--tag "$5"}
}
flush() { curl -s -X POST $URL/flush_cache >/dev/null; sleep 2; }
# 每个场景跑完后备份结果与日志（防止服务/容器被停导致数据丢失）
backup() { :; }
alive() { curl -s -m 10 $URL/health >/dev/null; }

for ISL in $ISLS; do
  K=$((ISL/1024))k
  # 每种输入长度先跑一轮全局预热（触发该长度下的 kernel JIT 编译），结果丢弃
  echo "== [$(date +%T)] warmup ISL=$K"
  flush; bench data/in${K}_c0.jsonl 16 8 /dev/null > $LOGDIR/matrix_warmup_${K}.log 2>&1

  for OSL in $OSLS; do
  for C in $CACHES; do
    TAG="isl=$ISL;osl=$OSL;cache=$C"
    if [ -f "$RES" ] && grep -q "\"tag\": \"$TAG\"" "$RES"; then echo "-- skip $TAG (done)"; continue; fi
    alive || { echo "!! server not healthy, stop at $TAG"; exit 1; }
    echo "== [$(date +%T)] $TAG"
    flush
    # cache>0：先用“同前缀 + 不同后缀”的请求把共享前缀写入 radix cache
    [ "$C" != "0" ] && bench data/in${K}_c${C}_warmup.jsonl 8 1 /dev/null > /dev/null 2>&1
    LOG=$LOGDIR/matrix_${K}_out${OSL}_c${C}.log
    bench data/in${K}_c${C}.jsonl $OSL $N $RES "$TAG" > $LOG 2>&1
    grep -E "P90 TTFT|Mean TPOT|P90 TPOT|Cache hit rate" $LOG | tr -s ' ' | paste -sd'|' -
    backup
  done
  done
done

python3 summarize_matrix.py $RES ${RES%.jsonl}_summary > /dev/null
backup
