"""评分口径 v2.1 的历史重评（本地，无 GPU，只读历史输出；历史分数文件不改写）。

v2.1（2026-12-12）：description 里声明的默认值也按"显式填充 ≡ 省略"双向处理；其余与 v2 相同。
对冻结 OP13 的 A/E/F/G/O（4 种子 × 2 臂）与 I1 的 L/Z/P/N/O（2 种子 × 2 臂）逐题同时算 v2 与 v2.1，
输出：各格正确数与正确率（全量 / 干净 / 核心面板）、改判的题数与方向、以及既有关键对比在两种口径下的数值。

输出：data/OP13_MULTI_SEED/RESCORE_V21.json
"""
import collections
import json
import os
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
from operation_pyramid import scoring_v2 as S2

DATA = ROOT + "/data"
RUNS = DATA + "/OP13_MULTI_SEED"
I1 = DATA + "/OP15_I1_LOCAL"
SEEDS = ("S20270211", "S20270225", "S20270301", "S20270315")
FROZEN = {"A": "FINAL_DEV.jsonl", "E": "E_DEV.jsonl", "F": "F_DEV.jsonl", "G": "PLAN_G_DEV.jsonl", "O": "PLAN_O_DEV.jsonl"}
I1_CELLS = ("L", "Z", "P", "N", "O")


def text_of(r):
    return r["stream"]["text"] if "stream" in r else r["text"]


def main():
    gold = {json.loads(l)["query_id"]: json.loads(l) for l in open(DATA + "/CYCLE3_DATA/DEV.jsonl", encoding="utf-8")}
    judge = json.load(open(DATA + "/CYCLE3_DATA/DEV_JUDGMENT.json", encoding="utf-8"))
    clean = {q for q, j in judge.items() if j["keep"]}
    subsets = {"full": set(gold), "clean": clean, "core": {q for q in clean if not judge[q]["knowledge"] and not judge[q]["unit_undeclared"]}}
    sizes = {k: len(v) for k, v in subsets.items()}
    per = {}                                    # per[(seed, arm, cell)][qid] = (v2, v21)
    files = []
    for s in SEEDS:
        for arm in ("shared", "experts"):
            for cell, fn in FROZEN.items():
                files.append(((s, arm, cell), f"{RUNS}/{s}_{arm}/{fn}"))
            if s in SEEDS[:2]:
                for cell in I1_CELLS:
                    p = f"{I1}/{s}_{arm}/{cell}_DEV.jsonl"
                    if os.path.exists(p):
                        files.append(((s, arm, "I1" + cell), p))
    flips = collections.defaultdict(collections.Counter)
    for key, path in files:
        rows = {}
        for l in open(path, encoding="utf-8"):
            r = json.loads(l)
            rec = gold[r["query_id"]]
            schema = rec["tool"]["parameters"]
            t = text_of(r)
            v2 = int(S2.evaluate(t, rec["arguments"], schema, desc_defaults=False)["semantic"])
            v21 = int(S2.evaluate(t, rec["arguments"], schema)["semantic"])
            rows[r["query_id"]] = (v2, v21)
            if v2 != v21 and r["query_id"] in clean:
                raw = S2.parse_output(t) or {}
                wrote = [f for f in raw if f not in rec["arguments"] and S2._is_default(raw[f], schema.get(f, {}), S2.value_eq, True)
                         and not S2._is_default(raw[f], schema.get(f, {}), S2.value_eq, False)]
                flips[key]["模型多写默认值字段" if wrote else "金标写了取默认值字段而模型省略"] += 1
        per[key] = rows
    out = dict(criterion="v2.1", sizes=sizes, cells={}, flips={f"{k[0]}_{k[1]}_{k[2]}": dict(v) for k, v in sorted(flips.items())})
    seeds_of = lambda cell: SEEDS if cell in FROZEN else SEEDS[:2]

    def mean(cell, arm, sub, i):
        ks = [(s, arm, cell) for s in seeds_of(cell) if (s, arm, cell) in per]
        return sum(sum(v[i] for q, v in per[k].items() if q in subsets[sub]) for k in ks) / len(ks)

    print("子集规模：", sizes)
    print("\n语义正确数（多种子均值；括号内正确率）：v2 = 2026-12-10 口径，v2.1 = 纳入 description 默认值")
    for sub in ("full", "clean"):
        print(f"\n[{sub}] n={sizes[sub]}")
        print(f"  {'格':4s} {'臂':8s} {'v2':>18s} {'v2.1':>18s} {'Δ 题':>7s} {'Δ pp':>7s}")
        for cell in list(FROZEN) + ["I1" + c for c in I1_CELLS]:
            if not any((s, "shared", cell) in per for s in seeds_of(cell)):
                continue
            for arm in ("shared", "experts"):
                a, b = mean(cell, arm, sub, 0), mean(cell, arm, sub, 1)
                out["cells"][f"{cell}_{arm}_{sub}"] = dict(v2=round(a, 1), v21=round(b, 1), delta=round(b - a, 1),
                                                          v2_pct=round(100 * a / sizes[sub], 2), v21_pct=round(100 * b / sizes[sub], 2))
                print(f"  {cell:4s} {arm:8s} {a:8.1f} ({100 * a / sizes[sub]:5.2f}%) {b:8.1f} ({100 * b / sizes[sub]:5.2f}%) {b - a:+7.1f} {100 * (b - a) / sizes[sub]:+6.2f}")

    print("\n既有关键对比在两种口径下（题/百分点，多种子均值）：")
    comps = []
    for sub in ("full", "clean"):
        n = sizes[sub]
        for arm in ("shared", "experts"):
            comps += [(f"{sub}: O − A（包含头寸，{arm}）", "O", arm, "A", arm, "pp"),
                      (f"{sub}: O − F（{arm}）", "O", arm, "F", arm, "pp"),
                      (f"{sub}: F − A（{arm}）", "F", arm, "A", arm, "pp")]
        comps += [(f"{sub}: experts − shared（A）", "A", "experts", "A", "shared", "pp"),
                  (f"{sub}: experts − shared（F）", "F", "experts", "F", "shared", "pp"),
                  (f"{sub}: experts − shared（O）", "O", "experts", "O", "shared", "pp"),
                  (f"{sub}: I1 L − 冻结 F", "I1L", "shared", "I1F_ref", "shared", "pp")]
    out["comparisons"] = {}
    for name, c1, a1, c2, a2, unit in comps:
        sub = name.split(":")[0]
        if c1 == "I1L":       # 同种子配对：I1 L 对冻结 F、I1 O 对冻结 O（两臂合并）
            vals = []
            for i in (0, 1):
                d = 0.0; k = 0
                for s in SEEDS[:2]:
                    for arm in ("shared", "experts"):
                        ks = (s, arm, "I1L"); kf = (s, arm, "F")
                        if ks in per and kf in per:
                            d += sum(per[ks][q][i] - per[kf][q][i] for q in subsets[sub]); k += 1
                vals.append(d / max(1, k))
        else:
            vals = [mean(c1, a1, sub, i) - mean(c2, a2, sub, i) for i in (0, 1)]
        out["comparisons"][name] = dict(v2=round(vals[0], 1), v21=round(vals[1], 1), v2_pp=round(100 * vals[0] / sizes[sub], 2),
                                        v21_pp=round(100 * vals[1] / sizes[sub], 2))
        print(f"  {name:34s} v2 {vals[0]:+7.1f}（{100 * vals[0] / sizes[sub]:+5.2f}pp）   v2.1 {vals[1]:+7.1f}（{100 * vals[1] / sizes[sub]:+5.2f}pp）")

    print("\n改判方向（干净面板，逐 run）：")
    for k, v in out["flips"].items():
        if v:
            print(f"  {k:24s} " + "  ".join(f"{n} {c}" for n, c in v.items()))

    # O 格逐类错值字段（干净面板）是否不变：键集合由计划约束，按构造应完全相同
    same = all(sum(per[(s, arm, "O")][q][0] for q in clean) == sum(per[(s, arm, "O")][q][1] for q in clean) for s in SEEDS for arm in ("shared", "experts"))
    out["o_cell_identical"] = bool(same)
    print("\n冻结 O 格在两种口径下逐 run 正确数完全相同：", same)

    # 附注（未采纳）：模型给金标省略的字段写 null 的次数（各格合计 / run）
    nulls = collections.Counter()
    for key, path in files:
        for l in open(path, encoding="utf-8"):
            r = json.loads(l)
            rec = gold[r["query_id"]]
            raw = S2.parse_output(text_of(r))
            if raw and any(f not in rec["arguments"] and f in rec["tool"]["parameters"] and v is None for f, v in raw.items()):
                nulls[f"{key[2]}"] += 1
    out["null_extra_fields_per_run"] = {c: round(n / (8 if c in FROZEN else 4), 1) for c, n in sorted(nulls.items())}
    print("附注：输出给金标省略的 schema 字段写 null 的次数（每 run）：", out["null_extra_fields_per_run"])
    json.dump(out, open(RUNS + "/RESCORE_V21.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
