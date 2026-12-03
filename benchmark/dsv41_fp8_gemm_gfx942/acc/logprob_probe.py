"""对固定 prompt 集合采集 input/output token logprob（greedy），用于比较不同 kernel 变体的数值偏差。

prompt 集合：48 道 GSM8K 题（短 prompt，prefill M 小）+ 6 条 32K + 2 条 128K 长文本（chunked prefill
M=chunk，覆盖 BF16 缓存路径），每条生成 32 token（decode，覆盖 split-K 路径）。
请求逐条串行发送，避免 batch 组成差异引入的额外噪声。
用法: python3 -I logprob_probe.py --out probe_base_1.json [--port 30000]
"""
import argparse
import json
import os
import time
import urllib.request

D = os.path.dirname(os.path.abspath(__file__))
BENCH = "/root/workspace/bench/data"


def prompts():
    out = []
    for i, l in enumerate(open(os.environ.get("GSM8K_DATA", "/root/workspace/fp8_gemm_tune/acc/data/gsm8k_test.jsonl"))):
        if i >= 48:
            break
        q = json.loads(l)["question"]
        out.append(("gsm8k", f"Question: {q}\nAnswer:"))
    for name, n in (("in32k_c0.jsonl", 6), ("in128k_c0.jsonl", 2)):
        with open(os.path.join(BENCH, name)) as f:
            for i, l in enumerate(f):
                if i >= n:
                    break
                out.append((name.split("_")[0], json.loads(l)["conversations"][0]["content"]))
    return out


def generate(port, text):
    body = json.dumps({
        "text": text,
        "sampling_params": {"temperature": 0, "max_new_tokens": 32, "ignore_eos": True},
        "return_logprob": True,
        "logprob_start_len": 0,
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=30000)
    args = ap.parse_args()
    res = []
    t0 = time.time()
    for kind, text in prompts():
        m = generate(args.port, text)["meta_info"]
        res.append({
            "kind": kind,
            "in_lp": [x[0] for x in m["input_token_logprobs"]],
            "in_tok": [x[1] for x in m["input_token_logprobs"]],
            "out_lp": [x[0] for x in m["output_token_logprobs"]],
            "out_tok": [x[1] for x in m["output_token_logprobs"]],
        })
    json.dump(res, open(args.out, "w"))
    print(f"probe saved {args.out}: {len(res)} prompts, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
