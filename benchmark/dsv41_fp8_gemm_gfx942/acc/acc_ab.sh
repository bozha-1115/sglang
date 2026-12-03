#!/bin/bash
# 【精度对比测试】几个变体依次起服务，各跑：
#   1) logprob 探针第 1 遍  2) GSM8K 5-shot  3) MGSM-en 250 题（chat API）  4) logprob 探针第 2 遍（同变体的噪声基线）
# 用法:
#   bash acc/acc_ab.sh                               # base / opt / opt_bf16（每变体约 20 分钟）
#   GSM_ONLY=1 GSM_REPEATS=3 bash acc/acc_ab.sh      # 只重复 GSM8K，估计运行间波动
#   GSM_NUM=200 bash acc/acc_ab.sh                   # GSM8K 只跑前 200 题（默认全量 1319）
# 输出：$OUT_ROOT/acc/runs/<时间>/<变体>/；分析用 compare_probe.py、gsm8k_flips.py
A=$(cd "$(dirname "$0")" && pwd)
source $A/../common.sh
export GSM8K_DATA=${GSM8K_DATA:-$OUT_ROOT/acc/data/gsm8k_test.jsonl}  # logprob_probe / gsm8k_flips 也读它
VARIANTS=${VARIANTS:-"base opt opt_bf16"}
GSM_NUM=${GSM_NUM:-1319}
OUT=$OUT_ROOT/acc/runs/$(date +%Y%m%d_%H%M%S); mkdir -p $OUT

require_clean_sglang
trap cleanup EXIT
echo "== 精度对比测试 → $OUT"

for V in $VARIANTS; do
  echo "######## [$(date +%T)] variant=$V"
  D=$OUT/$V; mkdir -p $D
  start_variant $V $D/server.log || continue
  [ -z "$GSM_ONLY" ] && { flush; python3 -I $A/logprob_probe.py --out $D/probe_1.json 2>&1 | tail -1; }
  for r in $(seq ${GSM_REPEATS:-1}); do
    G=$D/gsm8k_$r; mkdir -p $G
    flush
    (cd $G && python3 -m sglang.test.few_shot_gsm8k --data-path $GSM8K_DATA \
        --num-questions $GSM_NUM --parallel 64 --max-new-tokens 512 > $G/gsm8k.log 2>&1)
    echo "-- gsm8k[$r] $(grep -E '^Accuracy|^Invalid' $G/gsm8k.log | tr '\n' ' ')"
  done
  if [ -z "$GSM_ONLY" ]; then
    flush
    (cd $D && python3 -m sglang.test.run_eval --base-url $URL --eval-name mgsm_en --num-examples 250 \
        --num-threads 64 --max-tokens 2048 --temperature 0 > $D/mgsm_en.log 2>&1)
    echo "-- mgsm_en $(grep -oE 'mgsm_en_score=[0-9.]+' $D/mgsm_en.log | tail -1)"
    flush; python3 -I $A/logprob_probe.py --out $D/probe_2.json 2>&1 | tail -1
  fi
  stop_server
done
echo "ACC_DONE $OUT"
