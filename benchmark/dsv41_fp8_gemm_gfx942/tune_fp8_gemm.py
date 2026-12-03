"""DeepSeek-V4.1-Flash（block_shape=[32,32]、ue8m0）block-FP8 GEMM 调参 / kernel 选型。

候选 kernel 家族（输入与 SGLang 运行时一致：激活由 sglang_per_token_group_quant_fp8(..., 32,
scale_ue8m0=True) 量化；gfx942 上 FP8 为 e4m3fnuz）：
  orig   : SGLang 现用的 _w8a8_block_fp8_matmul（BLOCK_K ≤ 32，无 split-K）
  hopper : SGLang 已有的 _w8a8_block_fp8_matmul_hopper（split-K + 归约 kernel；当前仅 sm90 启用）
  dq     : block32_dq_kernel.py 新 kernel（寄存器内反量化 + BF16 dot，BLOCK_K 可 >32，split-K）
  bf16   : （仅 prefill）SGLang 已有的“激活反量化 + BF16 权重缓存 + torch linear(hipBLASLt)”路径

计时：HIP Graph 捕获多次调用后回放（与 decode 的 CUDA graph 场景一致），split-K 含归约 kernel。
每个候选先做正确性校验（相对 fp32 参考的 max 相对误差 < 1e-2），失败则淘汰。

用法:
  python3 -I tune_fp8_gemm.py --n 1792 --k 5120 --mode decode --out results/
"""
import argparse
import itertools
import json
import os
import sys
import time

import torch
import triton

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from block32_dq_kernel import block32_fp8_dq_matmul  # noqa: E402
from sglang.kernels.ops.gemm.fp8_kernel import (  # noqa: E402
    _reduce_block_fp8_split_k,
    _w8a8_block_fp8_matmul,
    _w8a8_block_fp8_matmul_hopper,
)
from sglang.kernels.ops.quantization.fp8_kernel import (  # noqa: E402
    dequant_group_fp8_to_bf16,
    sglang_per_token_group_quant_fp8,
)

BLOCK = 32
DECODE_M = [1, 2, 4, 8, 16, 24, 32, 48]
PREFILL_M = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
DEFAULT_CFG = dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=32, BLOCK_SIZE_K=32,
                   GROUP_SIZE_M=32, num_warps=4, num_stages=3)


def cfgs(keys, *vals):
    return [dict(zip(keys, v)) for v in itertools.product(*vals)]


def search_space(mode):
    K = ["BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "num_warps", "num_stages", "waves_per_eu"]
    if mode == "decode":
        orig = cfgs(K, [16, 32], [16, 32, 64, 128], [32], [1], [1, 2, 4], [1, 2], [0, 2])
        hop = cfgs(K + ["SPLIT_K"], [16], [16, 32, 64, 128], [32], [1], [1, 2, 4], [1, 2], [0, 2], [2, 4, 8, 16])
        dq = cfgs(["BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "num_warps", "num_stages", "waves_per_eu", "SPLIT_K"],
                  [16], [16, 32, 64, 128], [128, 256], [2, 4], [1, 2], [0, 2], [1, 2, 4, 8])
        return [("orig", c) for c in orig] + [("hopper", c) for c in hop] + [("dq", c) for c in dq]
    orig = cfgs(K + ["kpack"], [64, 128, 256], [64, 128, 256], [32], [8], [4, 8], [2, 3], [0, 2], [1, 2])
    orig = [c for c in orig if c["BLOCK_SIZE_M"] * c["BLOCK_SIZE_N"] <= 256 * 128]
    return [("orig", c) for c in orig]


def make_runner(family, cfg, q, B, s, Bs, C, ws):
    M, K = q.shape
    N = B.shape[0]
    kcfg = {k: v for k, v in cfg.items() if k != "SPLIT_K"}
    if family == "orig":
        grid = (triton.cdiv(M, cfg["BLOCK_SIZE_M"]) * triton.cdiv(N, cfg["BLOCK_SIZE_N"]),)

        def run():
            _w8a8_block_fp8_matmul[grid](
                q, B, C, s, Bs, M, N, K, BLOCK, BLOCK,
                q.stride(-2), q.stride(-1), B.stride(1), B.stride(0), C.stride(-2), C.stride(-1),
                s.stride(-2), s.stride(-1), Bs.stride(1), Bs.stride(0),
                **kcfg, needs_masking=bool(K % cfg["BLOCK_SIZE_K"]))
        return run
    if family == "hopper":
        sk = cfg["SPLIT_K"]
        P = ws[: sk * M * N].view(sk, M, N)
        grid = (triton.cdiv(M, cfg["BLOCK_SIZE_M"]) * triton.cdiv(N, cfg["BLOCK_SIZE_N"]), sk)

        def run():
            _w8a8_block_fp8_matmul_hopper[grid](
                q, B, P, s, Bs, M, N, K, BLOCK, BLOCK,
                q.stride(-2), q.stride(-1), B.stride(1), B.stride(0), C.stride(-2), C.stride(-1),
                s.stride(-2), s.stride(-1), Bs.stride(1), Bs.stride(0),
                **kcfg, needs_masking=bool(K % cfg["BLOCK_SIZE_K"]), SPLIT_K=sk)
            _reduce_block_fp8_split_k[(triton.cdiv(M * N, 256),)](P, C, M * N, sk, 256)
        return run
    if family == "dq":
        sk = cfg["SPLIT_K"]
        P = ws[: sk * M * N].view(sk, M, N) if sk > 1 else None

        def run():
            block32_fp8_dq_matmul(q, B, s, Bs, [BLOCK, BLOCK], torch.bfloat16, cfg, out=C, workspace=P)
        return run
    raise ValueError(family)


def graph_time_us(fn, iters):
    """捕获 iters 次调用为一张 graph，回放 5 次取中位数，返回单次耗时(us)。"""
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(st)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            fn()
    g.replay(); torch.cuda.synchronize()
    ts = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); b.synchronize()
        ts.append(a.elapsed_time(b) * 1e3 / iters)
    del g
    return sorted(ts)[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--mode", choices=["decode", "prefill"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-configs", type=int, default=0, help="调试用：每个家族只试前 N 个配置")
    args = ap.parse_args()
    N, K = args.n, args.k
    Ms = DECODE_M if args.mode == "decode" else PREFILL_M
    torch.manual_seed(0)
    dev = "cuda"

    fp8 = torch.float8_e4m3fnuz if torch.version.hip else torch.float8_e4m3fn
    B = (torch.randn(N, K, device=dev) * 0.5).to(fp8)
    Bs = torch.exp2(torch.randint(-10, -4, (triton.cdiv(N, BLOCK), triton.cdiv(K, BLOCK)), device=dev).float())
    W_bf16 = (B.float() * Bs.repeat_interleave(BLOCK, 0)[:N].repeat_interleave(BLOCK, 1)[:, :K]).bfloat16()
    ws = torch.empty(16 * max(Ms) * N if args.mode == "decode" else 1, device=dev, dtype=torch.float32)

    data = {}
    for M in Ms:
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        q, s = sglang_per_token_group_quant_fp8(x, BLOCK, scale_ue8m0=True)
        ref = dequant_group_fp8_to_bf16(q, s).float() @ W_bf16.float().t()
        data[M] = (q, s, torch.empty(M, N, device=dev, dtype=torch.bfloat16), ref)

    def iters_for(M):
        return max(5, min(100, int(2e11 / (2 * M * N * K))))

    def check(M, run):
        C, ref = data[M][2], data[M][3]
        C.fill_(float("nan"))
        run(); torch.cuda.synchronize()
        err = ((C.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-6)).item()
        return err < 1e-2, err  # NaN -> False

    res = {"N": N, "K": K, "mode": args.mode, "device": torch.cuda.get_device_name(),
           "default": {}, "best": {}, "best_by_family": {}, "bf16": {}}
    for M in Ms:
        q, s, C, _ = data[M]
        run = make_runner("orig", DEFAULT_CFG, q, B, s, Bs, C, ws)
        ok, err = check(M, run)
        res["default"][M] = {"us": graph_time_us(run, iters_for(M)), "ok": ok, "err": err}
        if args.mode == "prefill":
            def bf16_path(q=q, s=s):
                torch.nn.functional.linear(dequant_group_fp8_to_bf16(q, s), W_bf16)
            res["bf16"][M] = {"us": graph_time_us(bf16_path, iters_for(M))}

    space = search_space(args.mode)
    if args.max_configs:
        seen = {}
        space = [x for x in space if seen.setdefault(x[0], 0) < args.max_configs and not seen.update({x[0]: seen[x[0]] + 1})]
    best = {M: {} for M in Ms}  # M -> family -> (us, cfg)
    t0, nfail = time.time(), 0
    for i, (fam, cfg) in enumerate(space):
        try:
            mid = Ms[len(Ms) // 2]
            q, s, C, _ = data[mid]
            ok, _ = check(mid, make_runner(fam, cfg, q, B, s, Bs, C, ws))
            if not ok:
                nfail += 1
                continue
            for M in Ms:
                q, s, C, _ = data[M]
                t = graph_time_us(make_runner(fam, cfg, q, B, s, Bs, C, ws), iters_for(M))
                if t < best[M].get(fam, (float("inf"),))[0]:
                    best[M][fam] = (t, cfg)
        except Exception:
            nfail += 1
            torch.cuda.synchronize()
        if i % 100 == 0:
            print(f"  [{N},{K},{args.mode}] {i}/{len(space)} {time.time() - t0:.0f}s fail={nfail}", flush=True)

    for M in Ms:
        res["best_by_family"][M] = {}
        for fam, (t, cfg) in best[M].items():
            q, s, C, _ = data[M]
            ok, err = check(M, make_runner(fam, cfg, q, B, s, Bs, C, ws))  # 每个 M 的最终配置再校验
            res["best_by_family"][M][fam] = {"us": t, "cfg": cfg, "ok": ok, "err": err}
        valid = {f: v for f, v in res["best_by_family"][M].items() if v["ok"]}
        if valid:
            fam = min(valid, key=lambda f: valid[f]["us"])
            res["best"][M] = dict(family=fam, **valid[fam])

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.mode}_N={N},K={K}.json")
    json.dump(res, open(path, "w"), indent=1)
    fams = sorted({f for M in Ms for f in res["best_by_family"][M]})
    hdr = "| M | default | " + " | ".join(fams) + (" | bf16 |" if args.mode == "prefill" else " |")
    print(f"\n### N={N},K={K} {args.mode}（单位 us，耗时 {time.time() - t0:.0f}s）\n" + hdr)
    for M in Ms:
        row = [f"{res['default'][M]['us']:.1f}"]
        row += [f"{res['best_by_family'][M].get(f, {}).get('us', float('nan')):.1f}" for f in fams]
        if args.mode == "prefill":
            row.append(f"{res['bf16'][M]['us']:.1f}")
        print(f"| {M} | " + " | ".join(row) + " |")
    print("saved", path)


if __name__ == "__main__":
    main()
