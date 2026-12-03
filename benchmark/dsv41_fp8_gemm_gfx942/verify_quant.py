"""校验 ROCm UE8M0 多 group 量化 kernel 与原单 group kernel 逐位一致，并对比耗时。
用法: HIP_VISIBLE_DEVICES=0 python3 -I verify_quant.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tune_fp8_gemm import graph_time_us  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8  # noqa: E402

torch.manual_seed(0)
bad = 0
print("| M | K | 原 kernel us | 新 kernel us | 加速 | 逐位一致 |\n|---|---|---|---|---|---|")
for K in (288, 1024, 1280, 5120, 6144):
    for M in (1, 8, 32, 64, 512, 2048, 8192, 16384):
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * torch.rand(M, 1, device="cuda", dtype=torch.bfloat16) * 10
        x[0, :32] = 0  # 全零 group 覆盖 eps 分支
        res = {}
        for flag in (False, True):
            with envs.SGLANG_OPT_HIP_MULTI_GROUP_QUANT.override(flag):
                q, s = sglang_per_token_group_quant_fp8(x, 32, scale_ue8m0=True)
                torch.cuda.synchronize()
                us = graph_time_us(lambda: sglang_per_token_group_quant_fp8(x, 32, scale_ue8m0=True), 20)
            res[flag] = (q.view(torch.uint8).clone(), s.clone(), us)
        same = torch.equal(res[False][0], res[True][0]) and torch.equal(res[False][1], res[True][1])
        bad += not same
        print(f"| {M} | {K} | {res[False][2]:.1f} | {res[True][2]:.1f} | {res[False][2] / res[True][2]:.1f}x | {same} |", flush=True)
print("MISMATCH", bad)
