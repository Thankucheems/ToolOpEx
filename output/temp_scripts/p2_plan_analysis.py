"""Round8-P2 计划约束解码结果分析（本地，无 GPU）。

1) 各格总分复算（与服务器 CELL 行核对）
2) 失败分解按格对照：A（裸基座）/ F（训练一致前缀）/ G（金标许可集）/ O（金标计划）
3) F→O 逐题转移：按 F 的失败类别看 O 的修复率
4) O 格剩余错误的逐类值错误率（金标字段的 taxonomy 类别）
"""
import collections
import json
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
from operation_pyramid import scoring as S
from operation_pyramid.taxonomy import classify_v2, query_numbers

DATA = ROOT + "/data"
RUNS = DATA + "/OP13_MULTI_SEED"
SEEDS = ("S20270211", "S20270225", "S20270301", "S20270315")
CELL_FILES = {"A": "FINAL_DEV.jsonl", "F": "F_DEV.jsonl", "G": "PLAN_G_DEV.jsonl", "O": "PLAN_O_DEV.jsonl"}


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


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


def category(row, rec):
    schema = rec["tool"]["parameters"]
    raw = S.parse_output(row["stream"]["text"] if "stream" in row else row["text"])
    if raw is None:
        return "invalid"
    proc = S.program_layer(raw, schema)
    if S.score_semantic(proc, rec["arguments"], schema):
        return "correct"
    ex, mi, wr = decompose(proc, rec["arguments"], schema)
    return {(1, 0, 0): "extra", (0, 1, 0): "missing", (0, 0, 1): "wrong", (0, 0, 0): "equiv"}.get(
        (bool(ex), bool(mi), bool(wr)), "mixed")


def main():
    gold = {json.loads(l)["query_id"]: json.loads(l) for l in open(DATA + "/CYCLE3_DATA/DEV.jsonl", encoding="utf-8")}
    out = {"totals": {}, "decomp": {}, "transition": {}, "wrong_class": {}}
    server = {"S20270211_shared": {"O": 3736, "G": 3695}, "S20270225_shared": {"O": 3721, "G": 3680},
              "S20270301_shared": {"O": 3735, "G": 3695}, "S20270315_shared": {"O": 3739, "G": 3701},
              "S20270211_experts": {"O": 3750, "G": 3715}, "S20270225_experts": {"O": 3727, "G": 3699},
              "S20270301_experts": {"O": 3730, "G": 3691}, "S20270315_experts": {"O": 3744, "G": 3711}}
    print("=" * 96)
    print("1) 各格语义正确数（/4140；复算自文件）与失败分解")
    print(f"{'run':22s} " + " ".join(f"{c:>22s}" for c in "AFGO"))
    print(f"{'':22s} " + " ".join(f"{'对  编+缺+错+混':>22s}" for _ in "AFGO"))
    for s in SEEDS:
        for arm in ("shared", "experts"):
            run = f"{s}_{arm}"
            out["totals"][run], out["decomp"][run] = {}, {}
            cells = {}
            for c, fn in CELL_FILES.items():
                rows = load(f"{RUNS}/{run}/{fn}")
                assert len(rows) == 4140, (run, c, len(rows))
                sem = sum(r["result"]["semantic"] for r in rows)
                cats = collections.Counter(category(r, gold[r["query_id"]]) for r in rows)
                cells[c] = {r["query_id"]: (r, category(r, gold[r["query_id"]])) for r in rows}
                out["totals"][run][c] = sem
                out["decomp"][run][c] = dict(cats)
                if c in server[run]:
                    assert sem == server[run][c], (run, c, sem, server[run][c])
            def fmt(c):
                d = out["decomp"][run][c]
                g = lambda k: d.get(k, 0)
                return (f"{out['totals'][run][c]:5d}  {g('extra'):3d}+{g('missing'):3d}+{g('wrong'):3d}+{g('mixed'):3d}"
                        + (f"+i{g('invalid')}" if g('invalid') else ""))
            print(f"{run:22s} " + " ".join(f"{fmt(c):>22s}" for c in "AFGO"))
            # 3) F -> O 转移
            tr = collections.defaultdict(collections.Counter)
            for qid, (r, cat) in cells["F"].items():
                tr[cat][cells["O"][qid][1]] += 1
            out["transition"][run] = {k: dict(v) for k, v in tr.items()}
    print("  服务器 CELL 行核对：全部一致 ✓")
    print("\n   均值（4 种子）:")
    for arm in ("shared", "experts"):
        line = f"   {arm:8s}"
        for c in "AFGO":
            m = sum(out["totals"][f"{s}_{arm}"][c] for s in SEEDS) / 4
            d = {k: sum(out["decomp"][f"{s}_{arm}"][c].get(k, 0) for s in SEEDS) / 4
                 for k in ("extra", "missing", "wrong", "mixed", "invalid")}
            line += f"  {c}: {m:6.1f} ({100*m/4140:.2f}%) [{d['extra']:.0f}+{d['missing']:.0f}+{d['wrong']:.0f}+{d['mixed']:.0f}]"
        print(line)

    print("=" * 96)
    print("2) F→O 逐题转移（行=F 的失败类别，列=O 的类别；均值/run）")
    for arm in ("shared", "experts"):
        agg = collections.defaultdict(collections.Counter)
        for s in SEEDS:
            for k, v in out["transition"][f"{s}_{arm}"].items():
                agg[k].update(v)
        print(f"  [{arm}]")
        for k in ("correct", "extra", "missing", "wrong", "mixed"):
            v = agg[k]
            n = sum(v.values())
            print(f"    F={k:8s} n={n/4:6.1f} → O: 正确 {v['correct']/4:6.1f}  仅值错 {v['wrong']/4:6.1f}"
                  f"  混合 {v['mixed']/4:5.1f}  其他 {(n - v['correct'] - v['wrong'] - v['mixed'])/4:5.1f}")

    print("=" * 96)
    print("3) O 格剩余错误：金标字段的逐类值错误率（4 种子合计）")
    for arm in ("shared", "experts"):
        fc, wc = collections.Counter(), collections.Counter()
        items_wrong = 0
        for s in SEEDS:
            rows = load(f"{RUNS}/{s}_{arm}/PLAN_O_DEV.jsonl")
            for r in rows:
                rec = gold[r["query_id"]]
                gen = S.parse_output(r["text"]) or {}
                qnums = query_numbers(rec["query"])
                bad = 0
                for f, v in rec["arguments"].items():
                    spec = rec["tool"]["parameters"].get(f, {})
                    if not isinstance(spec, dict):
                        continue
                    cls = classify_v2(f, v, spec, rec["query"], qnums)
                    ok = f in gen and json.dumps(gen[f], default=str) == json.dumps(v, default=str)
                    fc[cls] += 1
                    if not ok:
                        wc[cls] += 1
                        bad += 1
                items_wrong += int(bad > 0)
        out["wrong_class"][arm] = {c: dict(fields=fc[c], wrong=wc[c], err=round(100 * wc[c] / fc[c], 2))
                                   for c in fc}
        tot_w = sum(wc.values())
        print(f"  [{arm}] 含错值字段的问题数 {items_wrong/4:.0f}/run；错值字段 {tot_w/4:.0f}/run")
        for c in sorted(fc, key=lambda x: -wc[x]):
            if wc[c]:
                print(f"    {c:18s} 错 {wc[c]/4:6.1f}/{fc[c]/4:6.0f} = {100*wc[c]/fc[c]:5.1f}%   占错值 {100*wc[c]/tot_w:5.1f}%")
    json.dump(out, open(RUNS + "/P2_PLAN_ANALYSIS.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
