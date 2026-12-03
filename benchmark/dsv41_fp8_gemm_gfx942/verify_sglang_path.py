"""经 SGLang 真实入口 triton_w8a8_block_fp8_linear（act_scale_ue8m0=True，与 DSV4.1 运行时一致）
对比优化前后（耗时含激活量化），并校验正确性：
  before   : 默认 Triton 配置（屏蔽调参 JSON）+ 原单 group 量化 kernel，FP8 GEMM
  after    : 调参 JSON（decode 走 split-K）+ 多 group 量化 kernel，FP8 GEMM
  after+bf16: after 基础上 M>=64 走 BF16 权重缓存（需 SGLANG_OPT_HIP_BLOCK_FP8_BF16=1）
用法: HIP_VISIBLE_DEVICES=0 python3 -I verify_sglang_path.py
"""
import os
import sys

import torch
import triton

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tune_fp8_gemm import graph_time_us  # noqa: E402
import sglang.kernels.ops.gemm.fp8_kernel as gk  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.layers.quantization.fp8_utils import (  # noqa: E402
    block_quant_dequant,
    triton_w8a8_block_fp8_linear,
)
from sglang.kernels.ops.quantization.fp8_kernel import (  # noqa: E402
    dequant_group_fp8_to_bf16,
    sglang_per_token_group_quant_fp8,
)

SHAPES = [(1792, 5120), (25600, 6144), (4096, 1280), (5120, 1024), (5120, 288), (576, 5120)]
MS = [1, 8, 16, 32, 64, 512, 2048, 8192]
tuned_lookup = gk.get_w8a8_block_fp8_configs
torch.manual_seed(0)
fails = 0
print("| N,K | M | before us | after us | after+bf16 us | 加速(最佳) | max rel err |\n|---|---|---|---|---|---|---|")
for N, K in SHAPES:
    B = (torch.randn(N, K, device="cuda") * 0.5).to(torch.float8_e4m3fnuz)
    Bs = torch.exp2(torch.randint(-10, -4, (triton.cdiv(N, 32), triton.cdiv(K, 32)), device="cuda").float())
    W = block_quant_dequant(B, Bs, [32, 32], torch.bfloat16)
    for M in MS:
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        q, s = sglang_per_token_group_quant_fp8(x, 32, scale_ue8m0=True)
        ref = dequant_group_fp8_to_bf16(q, s).float() @ W.float().t()
        iters = max(5, min(100, int(2e11 / (2 * M * N * K))))
        t, errs = {}, []
        for mode in ("before", "after", "after+bf16"):
            if mode == "after+bf16" and M < 64:
                continue
            gk.get_w8a8_block_fp8_configs = (lambda *a: None) if mode == "before" else tuned_lookup
            wb = W if mode == "after+bf16" else None
            with envs.SGLANG_OPT_HIP_MULTI_GROUP_QUANT.override(mode != "before"):
                fn = lambda: triton_w8a8_block_fp8_linear(x, B, [32, 32], Bs, act_scale_ue8m0=True, weight_bf16=wb)
                out = fn(); torch.cuda.synchronize()
                errs.append(((out.float() - ref).abs().max() / ref.abs().max()).item())
                t[mode] = graph_time_us(fn, iters)
        err = max(errs)
        fails += not err < 1e-2
        best = min(v for k, v in t.items() if k != "before")
        print(f"| {N},{K} | {M} | {t['before']:.1f} | {t['after']:.1f} | "
              f"{t.get('after+bf16', float('nan')):.1f} | {t['before'] / best:.1f}x | {err:.1e}{'' if err < 1e-2 else ' FAIL'} |",
              flush=True)
gk.get_w8a8_block_fp8_configs = tuned_lookup
print("FAILS", fails)
