"""比较两次 logprob 采集结果（同一 prompt 集合）。
input logprob：逐 token |Δ|（prefill 数值偏差）；output：greedy 32 token 是否一致、首个分歧位置，
以及分歧前 token 的 |Δ logprob|（decode 数值偏差）。
用法: python3 -I compare_probe.py A.json B.json [label]
"""
import json
import sys

import numpy as np

a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
label = sys.argv[3] if len(sys.argv) > 3 else f"{sys.argv[1]} vs {sys.argv[2]}"
assert len(a) == len(b)
row = {}
for kind in ("gsm8k", "in32k", "in128k", "all"):
    idx = [i for i in range(len(a)) if kind == "all" or a[i]["kind"] == kind]
    din, dout, same, div = [], [], 0, []
    for i in idx:
        x, y = a[i], b[i]
        assert x["in_tok"] == y["in_tok"], "prompt tokenization differs"
        p = np.array([v if v is not None else np.nan for v in x["in_lp"]], float)
        q = np.array([v if v is not None else np.nan for v in y["in_lp"]], float)
        din.append(np.abs(p - q)[~np.isnan(p - q)])
        k = next((j for j, (s, t) in enumerate(zip(x["out_tok"], y["out_tok"])) if s != t), len(x["out_tok"]))
        same += k == len(x["out_tok"])
        div.append(k)
        dout.append(np.abs(np.array(x["out_lp"][:k]) - np.array(y["out_lp"][:k])))
    din, dout = np.concatenate(din), np.concatenate(dout)
    # 平均 input logprob（越接近 0 越好；= -log 困惑度），检测系统性偏移
    mlp = lambda r: float(np.mean(np.concatenate([np.array([v for v in r[i]["in_lp"] if v is not None]) for i in idx])))
    row[kind] = dict(n=len(idx), in_tokens=int(din.size), in_mean=float(din.mean()), in_p99=float(np.percentile(din, 99)),
                     in_max=float(din.max()), out_same=f"{same}/{len(idx)}", out_first_div_mean=float(np.mean(div)),
                     out_mean=float(dout.mean()) if dout.size else float("nan"), mlp_a=mlp(a), mlp_b=mlp(b))
print(f"### {label}")
print("| prompt | n | input tok | input |Δlp| mean | p99 | max | output 32tok 完全一致 | 平均首分歧位置 | output |Δlp| mean | 平均 input lp A / B |")
print("|---|---|---|---|---|---|---|---|---|---|")
for k, r in row.items():
    print(f"| {k} | {r['n']} | {r['in_tokens']} | {r['in_mean']:.2e} | {r['in_p99']:.2e} | {r['in_max']:.2e} | "
          f"{r['out_same']} | {r['out_first_div_mean']:.1f} | {r['out_mean']:.2e} | {r['mlp_a']:.4f} / {r['mlp_b']:.4f} |")
