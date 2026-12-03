"""GSM8K 逐题对比：从 few_shot_gsm8k 的 tmp_output_gsm8k.txt 提取各题预测（与评测脚本同一规则：
最后一个 "Answer:" 之后文本中的最后一个整数），统计两次运行之间对错翻转的题数。
同一变体两次运行的翻转数 = 噪声基线；跨变体翻转数显著更多才说明有精度影响。
用法: python3 -I gsm8k_flips.py name1=path/tmp_output_gsm8k.txt name2=...
"""
import ast
import itertools
import json
import os
import re
import sys

D = os.path.dirname(os.path.abspath(__file__))
labels = [int(json.loads(l)["answer"].split("####")[-1].strip().replace(",", ""))
          for l in open(os.environ.get("GSM8K_DATA", "/root/workspace/fp8_gemm_tune/acc/data/gsm8k_test.jsonl"))]


def answer_value(s):
    nums = re.findall(r"\d+", s.replace(",", ""))
    if not nums:
        return None
    try:
        return ast.literal_eval(nums[-1])
    except SyntaxError:
        return None


def load(path):
    blocks = re.split(r"^=+ (\d+) =+$", open(path).read(), flags=re.M)
    preds = {}
    for i in range(1, len(blocks), 2):
        body = blocks[i + 1].rsplit("\n" + "=" * 80, 1)[0]
        preds[int(blocks[i])] = answer_value(body.rsplit("Answer:", 1)[-1])
    return [preds.get(i) == labels[i] for i in range(len(labels))]


runs = {kv.split("=", 1)[0]: load(kv.split("=", 1)[1]) for kv in sys.argv[1:]}
print("| 运行 | 正确率 |\n|---|---|")
for k, v in runs.items():
    print(f"| {k} | {sum(v) / len(v):.3f} |")
print("\n| A | B | 翻转题数 | A对B错 | A错B对 |\n|---|---|---|---|---|")
for (ka, a), (kb, b) in itertools.combinations(runs.items(), 2):
    ab = sum(x and not y for x, y in zip(a, b))
    ba = sum(y and not x for x, y in zip(a, b))
    print(f"| {ka} | {kb} | {ab + ba} | {ab} | {ba} |")
