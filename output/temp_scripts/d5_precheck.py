"""D5 第 3 步的预检（本地，只读，无 GPU；口径见设计稿 §十二第 21 条）。

对每个靶子操作，在构造测试集该操作的全部字段上，比较：
  专家单独写值的正确率   E<k>_WRITER_TEST.jsonl（worker_expert 的单独验收）
  P0 一次写完的正确率    EVAL/P0/OUTPUT.jsonl（worker_eval P0，基座写整条调用）
逐字段配对（McNemar 精确二项）。高 ≥ 5 个百分点且 p < 0.05 算过。
同时列出其余写值模块（另一个专家、S1、S1B，如果已经训完）与 B0 写整条调用时漏写该字段的数量。

输入（data/OP17_MINIMAL/ 下）：TARGETS.json、CONSTRUCT_test.jsonl、EVAL/P0/OUTPUT.jsonl、E1/、E2/、S1/、S1B/。
用法：python output/temp_scripts/d5_precheck.py [目录，缺省 data/OP17_MINIMAL]
"""
import collections
import json
import math
import os
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
from operation_pyramid import scoring_v2 as S2

MARGIN, ALPHA = 5.0, 0.05


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def mcnemar(a, b):
    keys = sorted(set(a) & set(b))
    only_a = sum(1 for k in keys if a[k] and not b[k])
    only_b = sum(1 for k in keys if b[k] and not a[k])
    n = only_a + only_b
    if n == 0:
        p = 1.0
    else:
        k = min(only_a, only_b)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return 100 * (only_a - only_b) / len(keys), only_a, only_b, p, len(keys)


def main(base):
    ops = json.load(open(f"{base}/TARGETS.json", encoding="utf-8"))["ops"]
    test = {r["query_id"]: r for r in load(f"{base}/CONSTRUCT_test.jsonl")}
    p0 = {}
    for rec in load(f"{base}/EVAL/P0/OUTPUT.jsonl"):
        if rec["split"] != "TEST":
            continue
        row = test[rec["query_id"]]
        gen = S2.parse_output(rec["text"])
        gen = gen if isinstance(gen, dict) else {}
        for f in row["_targets"]:
            p0[(rec["query_id"], f)] = dict(present=f in gen, ok=f in gen and S2.value_eq(gen[f], row["arguments"][f]))
    writers = {}
    for g in ("E1", "E2", "S1", "S1B"):
        path = f"{base}/{g}/{g}_WRITER_TEST.jsonl"
        if os.path.exists(path):
            writers[g] = {(r["query_id"], r["field"]): bool(r["correct"]) for r in load(path)}
    report = dict(ops=ops, rule="专家单独写值 − P0 ≥ 5pp 且 p < 0.05（逐字段配对）", checks={})
    verdict = {}
    for k, op in enumerate(ops, 1):
        keys = sorted(key for key in p0 if test[key[0]]["_op"] == op)
        assert len(keys) == 288 and all(key in writers[f"E{k}"] for key in keys), (len(keys), op)
        a = {key: writers[f"E{k}"][key] for key in keys}
        b = {key: p0[key]["ok"] for key in keys}
        delta, win, loss, p, n = mcnemar(a, b)
        missing = sum(1 for key in keys if not p0[key]["present"])
        verdict[op] = bool(delta >= MARGIN and p < ALPHA)
        print(f"{op}（专家 E{k}）：专家单独写值 {sum(a.values())}/{n}，P0 一次写完 {sum(b.values())}/{n}"
              f"（其中 P0 整题里漏写这个字段 {missing} 个）；差 {delta:+.1f}pp，只专家对 {win}，只 P0 对 {loss}，p = {p:.3g}"
              f" → {'过' if verdict[op] else '不过'}")
        report["checks"][op] = dict(expert=f"E{k}", expert_correct=sum(a.values()), p0_correct=sum(b.values()),
                                    p0_missing=missing, delta=delta, b=win, c=loss, p=p, n=n, passed=verdict[op])
        by = collections.OrderedDict()
        for key in keys:
            v = by.setdefault(test[key[0]]["_variant"], [0, 0, 0])
            v[0] += int(a[key]); v[1] += int(b[key]); v[2] += 1
        print("    按细类（专家 / P0 / 字段数）：" + "  ".join(f"{v}={c}/{d}/{n}" for v, (c, d, n) in by.items()))
        report["checks"][op]["by_variant"] = {v: dict(expert=c, p0=d, n=n) for v, (c, d, n) in by.items()}
        for g, table in writers.items():
            if g != f"E{k}":
                print(f"    （{g} 在这个操作的字段上：{sum(table[key] for key in keys)}/{len(keys)}）")
                report["checks"][op][f"{g}_correct"] = sum(table[key] for key in keys)
    print(f"\n预检结论：{'都过' if all(verdict.values()) else '都不过' if not any(verdict.values()) else '只有一个过'} —— {verdict}")
    report["verdict"] = verdict
    report["decision"] = "都过：进第 4 步" if all(verdict.values()) else "都不过：停下" if not any(verdict.values()) \
        else "只有一个过：按操作分开处理，继续第 4 步（§十二第 21 条）"
    print(report["decision"])
    json.dump(report, open(f"{base}/PRECHECK.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0 if any(verdict.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/data/OP17_MINIMAL"))
