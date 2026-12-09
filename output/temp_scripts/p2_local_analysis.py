"""Round8-P2 本地分析（无 GPU）。

A) 语义口径失败分解（8 run FINAL_DEV）：仅编造 / 仅缺失 / 仅值错 / 混合 / 无效
   → O 格（Oracle 计划强制生成）的头寸预测；修正此前逐类表把 default_omit 计为错误的高估
B) 存在性头阈值扫描（后置过滤，完整对象正确率），DEV 家族对半分交叉校准
"""
import collections
import json
import random
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
from operation_pyramid import scoring as S

DATA = ROOT + "/data"
RUNS = DATA + "/OP13_MULTI_SEED"
SEEDS = ("S20270211", "S20270225", "S20270301", "S20270315")


def load_gold():
    return {json.loads(l)["query_id"]: json.loads(l)
            for l in open(DATA + "/CYCLE3_DATA/DEV.jsonl", encoding="utf-8")}


def decompose(proc, gold, schema):
    g = proc or {}
    extras = [f for f in g if f not in gold]
    missing = []
    for f, v in gold.items():
        if f not in g:
            spec = schema.get(f, {})
            default = spec.get("default") if isinstance(spec, dict) else None
            if not (default is not None and S._norm(default) == S._norm(v)):
                missing.append(f)
    wrong = [f for f in gold if f in g and S._norm(g[f]) != S._norm(gold[f])]
    return extras, missing, wrong


def part_a(gold):
    print("=" * 78)
    print("A) 语义口径失败分解（FINAL_DEV，P1 之后；n=4140）")
    print(f"{'run':22s} {'对':>5s} {'无效':>4s} {'仅编造':>6s} {'仅缺失':>6s} {'仅值错':>6s} {'混合':>4s} | {'O格上限预测':>10s}")
    summary = {}
    for s in SEEDS:
        for arm in ("shared", "experts"):
            run = f"{s}_{arm}"
            c = collections.Counter()
            for line in open(f"{RUNS}/{run}/FINAL_DEV.jsonl", encoding="utf-8"):
                r = json.loads(line)
                rec = gold[r["query_id"]]
                schema = rec["tool"]["parameters"]
                raw = S.parse_output(r["stream"]["text"])
                if raw is None:
                    c["invalid"] += 1
                    continue
                proc = S.program_layer(raw, schema)
                if S.score_semantic(proc, rec["arguments"], schema):
                    c["correct"] += 1
                    continue
                ex, mi, wr = decompose(proc, rec["arguments"], schema)
                k = (bool(ex), bool(mi), bool(wr))
                c[{(1, 0, 0): "extra", (0, 1, 0): "missing", (0, 0, 1): "wrong",
                   (0, 0, 0): "equiv?"}.get(k, "mixed")] += 1
            # O 格上限：结构类失败（编造/缺失）全部修复且被强制字段的值正确
            ceiling = c["correct"] + c["extra"] + c["missing"]
            summary[run] = dict(c, ceiling=ceiling)
            print(f"{run:22s} {c['correct']:5d} {c['invalid']:4d} {c['extra']:6d} {c['missing']:6d}"
                  f" {c['wrong']:6d} {c['mixed']:4d} | {ceiling} ({100*ceiling/4140:.2f}%)")
    for arm in ("shared", "experts"):
        agg = collections.Counter()
        for s in SEEDS:
            agg.update(summary[f"{s}_{arm}"])
        ceiling = agg["correct"] + agg["extra"] + agg["missing"]
        print(f"  {arm:8s} 均值: 对 {agg['correct']/4:.0f}  仅编造 {agg['extra']/4:.1f}  仅缺失 {agg['missing']/4:.1f}"
              f"  仅值错 {agg['wrong']/4:.1f}  混合 {agg['mixed']/4:.1f}  无效 {agg['invalid']/4:.1f}"
              f"  → O 格上限 {ceiling/4:.0f} ({100*ceiling/4/4140:.2f}%)")
    return summary


def filtered_correct(r, rec, tau):
    raw = S.parse_output(r["stream"]["text"])
    if raw is None:
        return 0
    schema = rec["tool"]["parameters"]
    probs = r.get("inclusion_probs") or []
    pmap = dict(zip(list(schema), probs))
    keep = {f: v for f, v in raw.items() if not (f in pmap and pmap[f] < tau)}
    return int(S.score_semantic(S.program_layer(keep, schema), rec["arguments"], schema))


def part_b(gold):
    print("=" * 78)
    print("B) 存在性头阈值扫描：后置过滤后完整对象正确数（DEV 4140）")
    fams = sorted({g["family_id"] for g in gold.values()})
    rng = random.Random(20261209)
    rng.shuffle(fams)
    half = {f: "A" for f in fams[:len(fams) // 2]}
    half.update({f: "B" for f in fams[len(fams) // 2:]})
    taus = [0.0] + [round(0.30 + 0.01 * i, 2) for i in range(70)]  # 0.30..0.99
    report = {}
    for s in SEEDS:
        for arm in ("shared", "experts"):
            run = f"{s}_{arm}"
            acc = {t: {"A": 0, "B": 0} for t in taus}
            for line in open(f"{RUNS}/{run}/FINAL_DEV.jsonl", encoding="utf-8"):
                r = json.loads(line)
                rec = gold[r["query_id"]]
                h = half.get(r["family_id"], "A")
                for t in taus:
                    acc[t][h] += filtered_correct(r, rec, t)
            base = acc[0.0]["A"] + acc[0.0]["B"]
            best = {h: max(taus, key=lambda t: acc[t][h]) for h in "AB"}
            cross = {"A→B": acc[best["A"]]["B"], "B→A": acc[best["B"]]["A"]}
            report[run] = dict(base=base, best_tau=best, acc_at_best={h: acc[best[h]][h] for h in "AB"},
                               cross_eval=cross, curve={str(t): acc[t]["A"] + acc[t]["B"] for t in taus})
            print(f"{run:22s} 不过滤={base}  最优τ(A半)={best['A']}→{acc[best['A']]['A']}  "
                  f"最优τ(B半)={best['B']}→{acc[best['B']]['B']}  | 交叉评估 A→B={cross['A→B']} B→A={cross['B→A']}")
    json.dump(report, open(RUNS + "/PRESENCE_THRESHOLD_SCAN.json", "w", encoding="utf-8"), indent=1)
    r0 = report["S20270211_experts"]
    print("  S20270211_experts 全曲线（τ: 总正确数，不过滤=%d）:" % r0["base"])
    print("   " + "  ".join(f"{t}:{r0['curve'][str(t)]}" for t in taus[::5]))


if __name__ == "__main__":
    gold = load_gold()
    summary = part_a(gold)
    json.dump(summary, open(RUNS + "/FAILURE_DECOMPOSITION.json", "w", encoding="utf-8"), indent=1)
    part_b(gold)
