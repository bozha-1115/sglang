"""gfx942 小 M（decode）用的 block-FP8 GEMM：寄存器内反量化到 BF16 后做 BF16 dot，支持 split-K。

背景：DeepSeek-V4.1-Flash 权重为 32x32 block、ue8m0（2 的幂）scale。SGLang 原 kernel 要求
BLOCK_SIZE_K 整除 32，且 HIP 上没有 split-K，decode 时 grid 只有 N/BLOCK_N 个 workgroup，
每个串行跑 K/32 次循环，严重欠并行。

数值：e4m3(fnuz) 值 × 2 的幂次 scale 在 BF16 中可精确表示（8 bit 尾数 > 3 bit），乘积在 fp32
累加，与 SGLang 已有的“dequant 到 BF16 + BF16 GEMM”路径等价（仅累加顺序不同）。
decode 是访存瓶颈，BF16 dot 的算力损失不影响耗时。
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _block32_fp8_dq_matmul(
    A, B, C, As, Bs,
    M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    stride_As_m, stride_As_k, stride_Bs_k, stride_Bs_n,
    GROUP_N: tl.constexpr, GROUP_K: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    SPLIT_K: tl.constexpr, EVEN_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    split = tl.program_id(2)

    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    tiles_per_split = tl.cdiv(k_tiles, SPLIT_K)
    t0 = split * tiles_per_split
    t1 = tl.minimum(t0 + tiles_per_split, k_tiles)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    m_mask = offs_m < M
    n_mask = offs_n < N
    offs_m_c = tl.where(m_mask, offs_m, 0)
    offs_n_c = tl.where(n_mask, offs_n, 0)

    a_ptrs = A + offs_m_c[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_k[:, None] * stride_bk + offs_n_c[None, :] * stride_bn
    as_row = As + offs_m_c[:, None] * stride_As_m
    bs_col = Bs + (offs_n_c // GROUP_N)[None, :] * stride_Bs_n

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for t in range(t0, t1):
        k0 = t * BLOCK_SIZE_K
        kk = k0 + offs_k
        if EVEN_K:
            a = tl.load(a_ptrs + k0 * stride_ak)
            b = tl.load(b_ptrs + k0 * stride_bk)
        else:
            a = tl.load(a_ptrs + k0 * stride_ak, mask=kk[None, :] < K, other=0.0)
            b = tl.load(b_ptrs + k0 * stride_bk, mask=kk[:, None] < K, other=0.0)
        kg = tl.where(kk < K, kk, 0) // GROUP_K
        sa = tl.load(as_row + kg[None, :] * stride_As_k)        # [BM, BK]
        sb = tl.load(bs_col + kg[:, None] * stride_Bs_k)        # [BK, BN]
        a_bf = (a.to(tl.float32) * sa).to(tl.bfloat16)
        b_bf = (b.to(tl.float32) * sb).to(tl.bfloat16)
        acc += tl.dot(a_bf, b_bf)

    c_ptrs = C + split * M * N + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=c_mask)


@triton.jit
def _split_k_reduce(P, Out, ELEMENTS, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < ELEMENTS
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLITS):
        acc += tl.load(P + s * ELEMENTS + offs, mask=mask, other=0.0)
    tl.store(Out + offs, acc.to(Out.dtype.element_ty), mask=mask)


def block32_fp8_dq_matmul(A, B, As, Bs, block_size, output_dtype, config, out=None, workspace=None):
    """A:[M,K] fp8, B:[N,K] fp8, As:[M,K/gk] fp32, Bs:[N/gn,K/gk] fp32 -> C:[M,N]."""
    M, K = A.shape
    N = B.shape[0]
    gn, gk = block_size
    C = out if out is not None else torch.empty((M, N), device=A.device, dtype=output_dtype)
    sk = config.get("SPLIT_K", 1)
    bm, bn, bk = config["BLOCK_SIZE_M"], config["BLOCK_SIZE_N"], config["BLOCK_SIZE_K"]
    assert bk % gk == 0 or gk % bk == 0
    if sk > 1:
        P = workspace if workspace is not None else torch.empty(
            (sk, M, N), device=A.device, dtype=torch.float32)
    else:
        P = C
    extra = {k: v for k, v in config.items()
             if k in ("num_warps", "num_stages", "waves_per_eu", "matrix_instr_nonkdim", "kpack")}
    grid = (triton.cdiv(N, bn), triton.cdiv(M, bm), sk)
    _block32_fp8_dq_matmul[grid](
        A, B, P, As, Bs, M, N, K,
        A.stride(0), A.stride(1), B.stride(1), B.stride(0), N, 1,
        As.stride(0), As.stride(1), Bs.stride(1), Bs.stride(0),
        GROUP_N=gn, GROUP_K=gk, BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk,
        SPLIT_K=sk, EVEN_K=(K % bk == 0), **extra)
    if sk > 1:
        RB = 1024
        _split_k_reduce[(triton.cdiv(M * N, RB),)](P, C, M * N, SPLITS=sk, BLOCK=RB)
    return C
