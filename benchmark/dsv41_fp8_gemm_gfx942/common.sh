# e2e_ab.sh / full_matrix.sh / acc/acc_ab.sh 共用：切换 /opt/sglang 版本、启停服务。用 source 引入，不单独运行。
#
# 变体（VARIANT）：
#   base     : /opt/sglang 检出 $BASE_REF（原版 a512ebfa26，按提交号，不随分支移动）
#   opt      : 检出 $OPT_REF（优化分支）
#   opt_bf16 : opt + SGLANG_OPT_HIP_BLOCK_FP8_BF16=1（prefill BF16 权重缓存）
# 脚本会切换 /opt/sglang 的版本，而 a512ebfa26 中没有本目录，所以本目录的脚本不能放在 /opt/sglang 里运行。

SGL=/opt/sglang                                    # 运行用的 SGLang（源码安装）
BENCH=/root/workspace/bench                        # launch_server_vllm_like.sh、sanity.sh、压测数据集
OUT_ROOT=${OUT_ROOT:-/root/workspace/fp8_gemm_tune}  # 测试输出与数据（不进 git）
BASE_REF=${BASE_REF:-a512ebfa2615b979c31c455af5d4817669c9105c}
OPT_REF=${OPT_REF:-dsv41-flash-gfx942-fp8-gemm}
URL=http://127.0.0.1:30000
SPID=
SERVER_PAT='^python3 -m sglang\.launch_server'  # 只匹配服务进程本身，不误中命令行里含该字样的 shell

require_clean_sglang() {
  if [ -n "$(git -C $SGL status --porcelain)" ]; then
    echo "!! $SGL 有未提交改动，拒绝切换版本"; exit 1
  fi
  if pgrep -f "$SERVER_PAT" >/dev/null; then
    echo "!! 已有 sglang 服务在运行，先停止再测"; exit 1
  fi
}

flush() { curl -s -X POST $URL/flush_cache >/dev/null; sleep 2; }

stop_server() {
  [ -n "$SPID" ] && kill -- -$SPID 2>/dev/null
  for i in $(seq 120); do pgrep -f "$SERVER_PAT" >/dev/null || break; sleep 2; done
  pkill -9 -f "$SERVER_PAT" 2>/dev/null; sleep 10; SPID=
}

# 结束或中断时：停服务，/opt/sglang 回到优化分支
cleanup() { [ -n "$SPID" ] && stop_server; git -C $SGL checkout -q --detach $OPT_REF; }

# start_variant <变体> <服务日志>：切版本、起服务、等就绪；失败返回 1（已停服务）
start_variant() {
  local V=$1 LOG=$2 envs=()
  case $V in
    base) git -C $SGL checkout -q --detach $BASE_REF ;;
    opt) git -C $SGL checkout -q --detach $OPT_REF ;;
    opt_bf16) git -C $SGL checkout -q --detach $OPT_REF; envs=(SGLANG_OPT_HIP_BLOCK_FP8_BF16=1) ;;
    *) echo "!! 未知变体 $V（可选 base / opt / opt_bf16）"; return 1 ;;
  esac
  echo "-- sglang: $(git -C $SGL log -1 --format='%h %s' | cut -c1-80) ${envs[*]}"
  (cd $BENCH && exec setsid env "${envs[@]}" ./launch_server_vllm_like.sh > $LOG 2>&1) &
  SPID=$!
  for i in $(seq 180); do
    grep -q "ready to roll" $LOG && break
    kill -0 $SPID 2>/dev/null || break
    sleep 5
  done
  if ! grep -q "ready to roll" $LOG; then echo "!! $V 服务启动失败"; tail -30 $LOG; stop_server; return 1; fi
  grep -m1 "Load weight end" $LOG | sed 's/^.*Load weight end/-- Load weight end/'
  echo "-- W8A8 配置: default=$(grep -c 'Using default W8A8' $LOG) tuned=$(grep -c 'Using configuration from' $LOG)"
}

# run_sanity <输出文件>：4 道确定答案的题，打印通过数
run_sanity() { (cd $BENCH && PORT=30000 ./sanity.sh) > $1 2>&1; tail -1 $1; }
