"""多种子（4 种子 × 2 臂）全量判定：SELECTED/FINAL 总分 + 逐类归因 + 机制指标 + 挑战面板。

适配本地化目录结构（repo/ + data/），供 OP13 多种子轮使用。
"""
import collections
import json
import os
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
from operation_pyramid import scoring as S
from operation_pyramid.taxonomy import classify_v2, query_numbers

DATA = ROOT + "/data"
RUNS = DATA + "/OP13_MULTI_SEED"
DEV_ROWS = {}
for line in open(DATA + "/CYCLE3_DATA/DEV.jsonl", encoding="utf-8"):
    r = json.loads(line)
    DEV_ROWS[r["query_id"]] = r

SEEDS = ("S20270211", "S20270225", "S20270301", "S20270315")
ARMS = [f"{s}_{a}" for s in SEEDS for a in ("shared", "experts")]
PANELS = ["CHA_INCLUSION", "CHA_INFER_SYM", "CHA_INFER_NUM", "CHA_NEST", "CHA_TRANSFORM"]


def load_outputs(run, label="SELECTED"):
    path = f"{RUNS}/{run}/{label}_DEV.jsonl"
    if not os.path.exists(path):
        return {}
    return {json.loads(l)["query_id"]: json.loads(l) for l in open(path, encoding="utf-8")}


def per_class_attribution(rec, gen_text):
    gen = S.parse_output(gen_text) or {}
    out = collections.Counter(), collections.Counter()
    for f, v in rec["arguments"].items():
        spec = rec["tool"]["parameters"].get(f, {})
        cls = classify_v2(f, v, spec, rec["query"], query_numbers(rec["query"]))
        out[0][cls] += 1
        wrong = (f not in gen) or (json.dumps(gen[f], default=str) != json.dumps(v, default=str))
        if wrong:
            out[1][cls] += 1
    for f in gen:
        if f not in rec["arguments"]:
            spec = rec["tool"]["parameters"].get(f, {})
            dv = spec.get("default") if isinstance(spec, dict) else None
            cls = "default_omit" if (dv is not None and str(gen[f]) == str(dv)) else "extra_nondefault"
            out[0][cls] += 1
            out[1][cls] += 1
    return out


def main():
    report = {"totals": {}, "per_class": {}, "mechanism": {}, "panels": {}}

    # 0. SELECTED/FINAL 总分（SELECTED 键被 FINAL 覆盖，从 JSONL 复算）
    for run in ARMS:
        report["totals"][run] = {}
        for label in ("SELECTED", "FINAL"):
            outputs = load_outputs(run, label)
            if not outputs:
                continue
            n = len(outputs)
            sem = sum(1 for d in outputs.values() if d["result"]["semantic"])
            report["totals"][run][label] = dict(n=n, semantic=sem, rate=round(100 * sem / n, 2))

    # 1. 逐类归因（SELECTED）
    for run in ARMS:
        outputs = load_outputs(run)
        if not outputs:
            continue
        fc, wc = collections.Counter(), collections.Counter()
        for qid, d in outputs.items():
            rec = DEV_ROWS[qid]
            f, w = per_class_attribution(rec, d["stream"]["text"])
            fc.update(f); wc.update(w)
        total_fields = sum(fc.values())
        total_wrong = sum(wc.values())
        report["per_class"][run] = {
            c: dict(fields=fc[c], wrong=wc[c],
                    err=round(100 * wc[c] / fc[c], 2) if fc[c] else 0,
                    mass=round(100 * wc[c] / total_wrong, 2))
            for c in fc if fc[c] > 0}
        report["per_class"][run]["_total"] = dict(fields=total_fields, wrong=total_wrong)

    # 2. 机制指标（UPDATES 末行）
    for run in ARMS:
        path = f"{RUNS}/{run}/UPDATES.jsonl"
        if not os.path.exists(path):
            continue
        lines = open(path, encoding="utf-8").readlines()
        last = json.loads(lines[-1])
        report["mechanism"][run] = {
            "final_router_acc": last.get("router_acc"),
            "final_inclusion_acc": last.get("inclusion_acc"),
            "final_copy_mix": last.get("copy_mix"),
            "final_copy": last.get("copy"),
            "final_ce": last.get("ce"),
            "final_expert_ce": last.get("expert_ce"),
            "mid_router_acc": json.loads(lines[len(lines)//2]).get("router_acc"),
        }

    # 3. 挑战面板（SELECTED 输出对面板金标）
    for panel_name in PANELS:
        panel_path = f"{DATA}/CYCLE3_DATA/{panel_name}.jsonl"
        if not os.path.exists(panel_path):
            continue
        panel_rows = [json.loads(l) for l in open(panel_path, encoding="utf-8")]
        report["panels"][panel_name] = {}
        for run in ARMS:
            outputs = load_outputs(run)
            if not outputs:
                continue
            n = correct = 0
            for row in panel_rows:
                qid = row["query_id"]
                if qid not in outputs:
                    continue
                d = outputs[qid]
                res = S.evaluate(d["stream"]["text"], row["arguments"], row["tool"]["parameters"])
                n += 1; correct += res["semantic"]
            report["panels"][panel_name][run] = dict(n=n, correct=correct,
                                                     rate=round(100 * correct / n, 2) if n else 0)

    out_path = RUNS + "/FULL_JUDGMENT_V2.json"
    json.dump(report, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("written", out_path)

    print("\n=== 总分（SELECTED / FINAL，semantic /4140）===")
    for s in SEEDS:
        t1 = report["totals"].get(f"{s}_shared", {})
        t2 = report["totals"].get(f"{s}_experts", {})
        sel_s, fin_s = t1.get("SELECTED", {}), t1.get("FINAL", {})
        sel_e, fin_e = t2.get("SELECTED", {}), t2.get("FINAL", {})
        print(f"  {s}: shared {sel_s.get('rate',0):5.2f}/{fin_s.get('rate',0):5.2f}"
              f"  experts {sel_e.get('rate',0):5.2f}/{fin_e.get('rate',0):5.2f}"
              f"  Δ(专-共) selected={sel_e.get('semantic',0)-sel_s.get('semantic',0):+d} final={fin_e.get('semantic',0)-fin_s.get('semantic',0):+d}")

    print("\n=== 逐类错误率（SELECTED，shared | experts）===")
    for s in SEEDS:
        parts = []
        for cls in ("base_copy", "infer_symbol", "infer_number", "default_omit",
                    "nested_structure", "transform", "extra_nondefault"):
            sh = report["per_class"].get(f"{s}_shared", {}).get(cls, {})
            ex = report["per_class"].get(f"{s}_experts", {}).get(cls, {})
            if sh or ex:
                parts.append(f"{cls} {sh.get('err',0):.1f}|{ex.get('err',0):.1f}")
        print(f"  {s}: " + "  ".join(parts))

    print("\n=== 机制 ===")
    for run in ARMS:
        m = report["mechanism"].get(run, {})
        print(f"  {run:22s} router={m.get('final_router_acc',0):.3f} inclusion={m.get('final_inclusion_acc',0):.3f}"
              f" copy_mix={m.get('final_copy_mix',0):.4f} ce={m.get('final_ce',0):.4f}")

    print("\n=== 面板 ===")
    for pn, arms in report["panels"].items():
        row_sh = [arms.get(f"{s}_shared", {}).get("rate", 0) for s in SEEDS]
        row_ex = [arms.get(f"{s}_experts", {}).get("rate", 0) for s in SEEDS]
        print(f"  {pn:16s} shared {row_sh}  experts {row_ex}")


if __name__ == "__main__":
    main()
