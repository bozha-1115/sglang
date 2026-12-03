"""把 results/ 下的调参结果转成 SGLang 的 block-FP8 Triton 配置 JSON。

decode 的 M 取 orig / hopper(split-K) 中最快者（dq 未接入 SGLang，不参与）；
prefill 的 M 取 orig 的最佳配置（启用 SGLANG_OPT_HIP_BLOCK_FP8_BF16 后 M>=64 走 BF16 路径，
这些配置作为未开 BF16 缓存时的回退）。
用法: python3 -I gen_configs.py <results_dir> <out_dir>
"""
import glob
import json
import os
import sys

res_dir, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
shapes = {}
for p in glob.glob(os.path.join(res_dir, "*.json")):
    r = json.load(open(p))
    shapes.setdefault((r["N"], r["K"]), {})[r["mode"]] = r

for (N, K), modes in sorted(shapes.items()):
    table = {}
    for mode in ("decode", "prefill"):
        r = modes.get(mode)
        if not r:
            continue
        for M, fams in r["best_by_family"].items():
            cands = {f: v for f, v in fams.items() if f in ("orig", "hopper") and v["ok"]}
            if not cands:
                continue
            f = min(cands, key=lambda x: cands[x]["us"])
            cfg = dict(cands[f]["cfg"])
            if f == "orig":
                cfg.pop("SPLIT_K", None)
            table[int(M)] = cfg
    name = f"N={N},K={K},device_name=AMD_Instinct_MI325X,dtype=fp8_w8a8,block_shape=[32, 32].json"
    with open(os.path.join(out_dir, name), "w") as fh:
        json.dump({str(m): table[m] for m in sorted(table)}, fh, indent=2)
    print(name, sorted(table))
