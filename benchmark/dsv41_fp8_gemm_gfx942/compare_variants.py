"""把同一输出目录下各变体的压测结果整理成对比表（相对 base 的变化）。
用法: python3 -I compare_variants.py <输出目录> <文件前缀 res|matrix>
读取 <输出目录>/<前缀>_<变体>.jsonl（bench_serving 输出，tag 形如 isl=..;osl=..;cache=..）。
判定标准与 summarize_matrix.py 相同：TPOT mean ≤ 50 ms 且 TPOT P90 ≤ 70 ms。
"""
import glob
import json
import os
import sys

out_dir, prefix = sys.argv[1], sys.argv[2]
ORDER = ["base", "opt", "opt_bf16"]
TPOT_MEAN_MAX, TPOT_P90_MAX = 50, 70

data = {}
for path in glob.glob(os.path.join(out_dir, f"{prefix}_*.jsonl")):
    v = os.path.basename(path)[len(prefix) + 1:-len(".jsonl")]
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        kv = dict(x.split("=") for x in r.get("tag", "").split(";") if "=" in x)
        if kv:
            data.setdefault((int(kv["isl"]), int(kv["osl"]), float(kv["cache"])), {})[v] = r  # 重跑取最后一次
variants = sorted({v for d in data.values() for v in d}, key=lambda v: (ORDER.index(v) if v in ORDER else 99, v))
if not data:
    sys.exit(f"no {prefix}_*.jsonl in {out_dir}")


def fmt_list(vals, nd):
    return " / ".join("—" if x is None else f"{x:.{nd}f}" for x in vals)


def delta(vals):
    if "base" not in variants or vals[variants.index("base")] in (None, 0):
        return ""
    b = vals[variants.index("base")]
    return " / ".join(f"{(x / b - 1):+.0%}" for v, x in zip(variants, vals) if v != "base" and x is not None)


def status(r):
    if r is None:
        return "—"
    bad = r["mean_tpot_ms"] > TPOT_MEAN_MAX or r["p90_tpot_ms"] > TPOT_P90_MAX
    return "超标" if bad else "通过"


def hit(r):
    cr = r.get("cache_report") if r else None
    return cr.get("cache_hit_rate") if isinstance(cr, dict) else None


print(f"# 变体对比：{' / '.join(variants)}（{out_dir}）\n")
print("Δ 为各变体相对 base 的变化；TPOT/TTFT 越小越好，吞吐越大越好。判定：TPOT mean ≤ 50 ms 且 P90 ≤ 70 ms。\n")
print("| ISL/OSL | cache | TPOT mean (ms) | Δ | TPOT P90 (ms) | TTFT P90 (s) | Δ | Output tok/s | Δ | 成功 | 判定 |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for (isl, osl, cache) in sorted(data):
    rs = [data[(isl, osl, cache)].get(v) for v in variants]
    g = lambda k, s=1: [r[k] / s if r and r.get(k) is not None else None for r in rs]
    tm, tp, tt, ot = g("mean_tpot_ms"), g("p90_tpot_ms"), g("p90_ttft_ms", 1000), g("output_throughput")
    h = next((x for x in map(hit, rs) if x is not None), None)
    osl_s = f"{osl // 1024}K" if osl >= 1024 else str(osl)
    print(f"| {isl // 1024}K/{osl_s} | {cache:.0%}" + (f" ({h:.1%})" if h is not None else "") +
          f" | {fmt_list(tm, 2)} | {delta(tm)} | {fmt_list(tp, 2)} | {fmt_list(tt, 2)} | {delta(tt)} | "
          f"{fmt_list(ot, 1)} | {delta(ot)} | {' / '.join(str(r['completed']) if r else '—' for r in rs)} | "
          f"{' / '.join(status(r) for r in rs)} |")
