"""D3（I1 字段局部条件前缀）结果分析（本地，无 GPU）。

输入：data/OP15_I1_LOCAL/{S种子_臂}/{L,Z,P,N,O}_DEV.jsonl（服务器已按 v2 口径评分）。
对照：既有冻结 run 的 F 格（训练一致全局前缀）与 O 格（金标计划），同口径 v2 重评。

输出：data/OP15_I1_LOCAL/I1_ANALYSIS.json，并打印
  1) 各格在全量 / 干净面板上的语义正确率，与同种子冻结 F / O 并排
  2) 干预差：L − Z / L − P / L − N（模型是否读取状态）
  3) O 格逐类值错误（金标字段的 taxonomy 类别），与冻结 O 并排
"""
import collections
import json
import os
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
from operation_pyramid import scoring_v2 as S2
from operation_pyramid.taxonomy import classify_v2, query_numbers

DATA = ROOT + "/data"
I1 = DATA + "/OP15_I1_LOCAL"
OLD = DATA + "/OP13_MULTI_SEED"
CELLS = ("L", "Z", "P", "N", "O")


def load_run(path):
    out = {}
    for cell in CELLS:
        p = f"{path}/{cell}_DEV.jsonl"
        if os.path.exists(p):
            out[cell] = {json.loads(l)["query_id"]: json.loads(l) for l in open(p, encoding="utf-8")}
    return out


def wrong_fields(rec, gen):
    """金标字段中值不等者 → [(类, 字段)]（与 clean_panel_rescore 同一比较函数）。"""
    qnums = query_numbers(rec["query"])
    bad = []
    for f, v in rec["arguments"].items():
        spec = rec["tool"]["parameters"].get(f, {})
        if not isinstance(spec, dict):
            continue
        if not (f in gen and S2.norm_eq(gen[f], v)):
            bad.append((classify_v2(f, v, spec, rec["query"], qnums), f))
    return bad


def main():
    gold = {json.loads(l)["query_id"]: json.loads(l) for l in open(DATA + "/CYCLE3_DATA/DEV.jsonl", encoding="utf-8")}
    judge = json.load(open(DATA + "/CYCLE3_DATA/DEV_JUDGMENT.json", encoding="utf-8"))
    clean = {q for q, j in judge.items() if j["keep"]}
    core = {q for q in clean if not judge[q]["knowledge"] and not judge[q]["unit_undeclared"]}
    runs = sorted(d for d in os.listdir(I1) if os.path.isdir(f"{I1}/{d}") and d[0] == "S" and "SMOKE" not in d
                  and "old_" not in d)
    out = {}
    print(f"运行：{runs}")
    print("\n1) 语义正确率（v2）：全量 n=4140 / 干净 n=%d / 核心 n=%d；括号内为同种子冻结 F（训练一致全局前缀）与 O" % (
        len(clean), len(core)))
    for run in runs:
        cells = load_run(f"{I1}/{run}")
        if not cells:
            continue
        seed = run.split("_")[0]
        ref = {}
        for name, fn in (("F", "F_DEV.jsonl"), ("O", "PLAN_O_DEV.jsonl")):
            p = f"{OLD}/{run}/{fn}"
            if os.path.exists(p):
                ref[name] = {}
                for l in open(p, encoding="utf-8"):
                    r = json.loads(l)
                    rec = gold[r["query_id"]]
                    ref[name][r["query_id"]] = int(S2.evaluate(
                        r["stream"]["text"] if "stream" in r else r["text"], rec["arguments"],
                        rec["tool"]["parameters"])["semantic"])
        res = {}
        for name in list(CELLS) + ["F", "O_ref"]:
            rows = cells.get(name) if name in CELLS else ref.get("O" if name == "O_ref" else name)
            if not rows:
                continue
            def ok(q):
                return int(rows[q]["result"]["semantic"]) if name in CELLS else rows[q]
            n = len(rows)
            res[name] = dict(
                n=n, full=sum(ok(q) for q in rows) / n * 100,
                clean=sum(ok(q) for q in rows if q in clean) / max(1, sum(q in clean for q in rows)) * 100,
                core=sum(ok(q) for q in rows if q in core) / max(1, sum(q in core for q in rows)) * 100)
        out[run] = res
        for name in ("L", "Z", "P", "N", "O"):
            if name in res:
                extra = ""
                if name == "L" and "F" in res:
                    extra = f"   冻结 F {res['F']['full']:.2f} / {res['F']['clean']:.2f}"
                if name == "O" and "O_ref" in res:
                    extra = f"   冻结 O {res['O_ref']['full']:.2f} / {res['O_ref']['clean']:.2f}"
                print(f"  {run:20s} {name}  全量 {res[name]['full']:5.2f}  干净 {res[name]['clean']:5.2f}"
                      f"  核心 {res[name]['core']:5.2f}{extra}")

    print("\n2) 干预差（百分点；L − 各干预格；逐格 = 模型是否读取状态）")
    out["intervention"] = {}
    for run in runs:
        cells = load_run(f"{I1}/{run}")
        if not all(c in cells for c in ("L", "Z", "P", "N")):
            continue
        row = {}
        for sub, ids in (("全量", None), ("干净", clean)):
            ids = ids or set(cells["L"])
            n = sum(q in ids for q in cells["L"])
            rate = {c: sum(int(cells[c][q]["result"]["semantic"]) for q in ids) / n * 100 for c in "LZPN"}
            flipped = {c: (sum(1 for q in ids if cells["L"][q]["result"]["semantic"] and not cells[c][q]["result"]["semantic"]),
                           sum(1 for q in ids if not cells["L"][q]["result"]["semantic"] and cells[c][q]["result"]["semantic"]))
                       for c in "ZPN"}
            row[sub] = dict(rates=rate, L_minus={c: rate["L"] - rate[c] for c in "ZPN"},
                            flipped_Lwin_Lose={c: flipped[c] for c in "ZPN"})
            print(f"  {run:20s} [{sub}] L {rate['L']:.2f}  Z {rate['Z']:.2f}  P {rate['P']:.2f}  N {rate['N']:.2f}"
                  f"   L−Z {rate['L']-rate['Z']:+.2f}  L−P {rate['L']-rate['P']:+.2f}  L−N {rate['L']-rate['N']:+.2f}")
        out["intervention"][run] = row

    print("\n3) O 格逐类值错误（错值字段数；金标字段的 taxonomy 类别）")
    out["o_class"] = {}
    for run in runs:
        cells = load_run(f"{I1}/{run}")
        if "O" not in cells:
            continue
        row = {}
        for name, path in (("I1", None), ("冻结", f"{OLD}/{run}/PLAN_O_DEV.jsonl")):
            wc = collections.Counter()
            fc = collections.Counter()
            items_bad = 0
            if name == "I1":
                for q, r in cells["O"].items():
                    if q not in clean:
                        continue
                    bad = wrong_fields(gold[q], S2.parse_output(r["text"]) or {})
                    items_bad += bool(bad)
                    for cls, _ in bad:
                        wc[cls] += 1
            else:
                if not os.path.exists(path):
                    continue
                for l in open(path, encoding="utf-8"):
                    r = json.loads(l)
                    if r["query_id"] not in clean:
                        continue
                    bad = wrong_fields(gold[r["query_id"]], S2.parse_output(r["text"]) or {})
                    items_bad += bool(bad)
                    for cls, _ in bad:
                        wc[cls] += 1
            row[name] = dict(items_with_wrong=items_bad, wrong=dict(wc), total=sum(wc.values()))
        out["o_class"][run] = row
        print(f"  {run}（干净面板）")
        for name in ("I1", "冻结"):
            if name in row:
                print(f"    {name:4s} 含错值字段的问题 {row[name]['items_with_wrong']:4d}  错值字段 {row[name]['total']:4d}  "
                      + "  ".join(f"{k} {v}" for k, v in sorted(row[name]["wrong"].items(), key=lambda x: -x[1])))
    json.dump(out, open(I1 + "/I1_ANALYSIS.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
