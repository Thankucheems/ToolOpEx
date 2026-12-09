"""Round8-P1 专家功能矩阵分析：逐字段值准确率（金标类别 × 强制路径）+ G_k + 总分表。

路径（均在前缀注入接口下）：off=仅字段状态；infer/transform/inclusion=全部字段强制过该专家；
F=金标路由（对照）；shuffle/zero/scale 为附加对照。类别=金标字段经 taxonomy 的动作类。
"""
import json
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
from operation_pyramid import scoring as S
from operation_pyramid.taxonomy import classify_v2, query_numbers

DATA = ROOT + "/data"
RUNS = DATA + "/OP13_MULTI_SEED"
CELLS = ["off", "infer", "transform", "inclusion", "F"]
EXTRA = ["shuffle", "zero", "scale_0.25", "scale_0.5", "scale_2.0", "scale_4.0"]


def main():
    gold_rows = {json.loads(l)["query_id"]: json.loads(l) for l in open(DATA + "/CYCLE3_DATA/DEV.jsonl", encoding="utf-8")}
    report = {}
    for run in ("S20270211_experts", "S20270225_experts"):
        report[run] = {"totals": {}, "matrix": {}}
        rows_by_cell = {}
        for cell in CELLS + EXTRA:
            name = f"{cell}_DEV.jsonl" if cell == "F" else f"MATRIX_{cell}_DEV.jsonl"
            try:
                rows_by_cell[cell] = [json.loads(l) for l in open(f"{RUNS}/{run}/{name}", encoding="utf-8")]
            except FileNotFoundError:
                continue
        # 总分
        for cell, rows in rows_by_cell.items():
            sem = sum(r["result"]["semantic"] for r in rows)
            report[run]["totals"][cell] = dict(n=len(rows), semantic=sem, rate=round(100 * sem / len(rows), 2))
        # 逐字段：金标类别 × 路径 值准确率
        class_paths = {}  # class -> path -> [correct, total]
        for cell in CELLS:
            rows = rows_by_cell.get(cell)
            if not rows:
                continue
            for r in rows:
                rec = gold_rows[r["query_id"]]
                gen = S.parse_output(r["stream"]["text"]) or {}
                qnums = query_numbers(rec["query"])
                for f, v in rec["arguments"].items():
                    spec = rec["tool"]["parameters"].get(f, {})
                    if not isinstance(spec, dict):
                        continue
                    cls = classify_v2(f, v, spec, rec["query"], qnums)
                    ok = f in gen and json.dumps(gen[f], default=str) == json.dumps(v, default=str)
                    class_paths.setdefault(cls, {}).setdefault(cell, [0, 0])
                    class_paths[cls][cell][0] += int(ok)
                    class_paths[cls][cell][1] += 1
        report[run]["matrix"] = {c: {p: dict(acc=round(100 * k[0] / k[1], 2), n=k[1])
                                     for p, k in paths.items()}
                                 for c, paths in class_paths.items()}
    json.dump(report, open(RUNS + "/EXPERT_MATRIX.json", "w", encoding="utf-8"), indent=1)

    for run, rep in report.items():
        print(f"\n===== {run} =====")
        print("路径总分:", {c: f"{d['semantic']}({d['rate']}%)" for c, d in sorted(rep["totals"].items())})
        classes = [c for c in rep["matrix"] if any(p in rep["matrix"][c] for p in CELLS)]
        print(f"{'金标类别':>16s} " + " ".join(f"{p:>10s}" for p in CELLS))
        for c in sorted(classes, key=lambda x: -sum(rep['matrix'][x][p]['n'] for p in CELLS if p in rep['matrix'][x])):
            row = rep["matrix"][c]
            cells = [f"{row[p]['acc']:6.1f}%({row[p]['n']})" if p in row else "    -    " for p in CELLS]
            print(f"{c:>16s} " + " ".join(f"{x:>12s}" for x in cells))
        # G_k：专家路径相对 off 在该专家覆盖类别上的增益
        print("G_k（覆盖类别上 强制路径 - off，百分点）:")
        for path, classes_k in (("infer", ("infer_symbol", "infer_number")),
                                ("transform", ("transform",)), ("inclusion", ())):
            gains = []
            for c in classes_k:
                if c in rep["matrix"] and path in rep["matrix"][c] and "off" in rep["matrix"][c]:
                    gains.append(f"{c}:{rep['matrix'][c][path]['acc'] - rep['matrix'][c]['off']['acc']:+.1f}")
            print(f"  {path}: {' '.join(gains) if gains else '(inclusion 无金标填充字段，见 default_omit 行)'}")


if __name__ == "__main__":
    main()
