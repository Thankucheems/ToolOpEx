"""Full stage-B gate analysis: per-class attribution + mechanism metrics + panels."""
import collections
import json
import os
import sys

sys.path.insert(0, r"C:/Users/<USER>/.codex/worktrees/cd-scope-carrier/TokMem-experiment/side_research")
from cd_scope_carrier.operation_pyramid import scoring as S
from cd_scope_carrier.operation_pyramid.taxonomy import classify_v2, query_numbers

BASE = r"C:/Users/<USER>/.codex/worktrees/cd-scope-carrier/TokMem-experiment/side_research/cd_scope_carrier"
DEV_ROWS = {}
for line in open(BASE + r"/runs/CYCLE3_DATA_V1/DEV.jsonl", encoding="utf-8"):
    r = json.loads(line)
    DEV_ROWS[r["query_id"]] = r

ARMS = ["S20270211_shared", "S20270211_experts", "S20270225_shared", "S20270225_experts"]
PANELS = ["CHA_INCLUSION", "CHA_INFER_SYM", "CHA_INFER_NUM", "CHA_NEST", "CHA_TRANSFORM"]


def load_outputs(run, label="SELECTED"):
    path = f"{BASE}/runs/OP13_PYRAMID_V1/{run}/{label}_DEV.jsonl"
    if not os.path.exists(path):
        return {}
    return {json.loads(l)["query_id"]: json.loads(l) for l in open(path, encoding="utf-8")}


def parse_gen(text):
    return S.parse_output(text)


def per_class_attribution(rec, gen_text):
    """Field-level wrongness by taxonomy class."""
    gen = parse_gen(gen_text) or {}
    out = collections.Counter(), collections.Counter()  # fields, wrong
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
    report = {"per_class": {}, "mechanism": {}, "panels": {}}

    # 1. Per-class attribution on DEV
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

    # 2. Mechanism metrics from last UPDATES line
    for run in ARMS:
        path = f"{BASE}/runs/OP13_PYRAMID_V1/{run}/UPDATES.jsonl"
        if not os.path.exists(path):
            continue
        lines = open(path, encoding="utf-8").readlines()
        first = json.loads(lines[0])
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

    # 3. Challenge panels (score SELECTED outputs against panel gold)
    for panel_name in PANELS:
        panel_path = f"{BASE}/runs/CYCLE3_DATA_V1/{panel_name}.jsonl"
        if not os.path.exists(panel_path):
            continue
        panel_rows = [json.loads(l) for l in open(panel_path, encoding="utf-8")]
        report["panels"][panel_name] = {}
        for run in ARMS:
            outputs = load_outputs(run)
            if not outputs:
                continue
            # panels use constructed qids; score against panel gold via text match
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

    out_path = BASE + r"/runs/OP13_PYRAMID_V1/FULL_JUDGMENT.json"
    json.dump(report, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("written", out_path)

    # print summary
    print("\n=== PER-CLASS ERROR (SELECTED, experts vs shared) ===")
    for seed in ("S20270211", "S20270225"):
        for cls in ("base_copy", "infer_symbol", "infer_number", "default_omit",
                     "nested_structure", "transform", "extra_nondefault"):
            sh = report["per_class"].get(f"{seed}_shared", {}).get(cls, {})
            ex = report["per_class"].get(f"{seed}_experts", {}).get(cls, {})
            if sh or ex:
                print(f"  {seed} {cls:20s} shared_err={sh.get('err',0):6.2f}% ({sh.get('wrong',0):4d}/{sh.get('fields',0):4d})"
                      f"  experts_err={ex.get('err',0):6.2f}% ({ex.get('wrong',0):4d}/{ex.get('fields',0):4d})")

    print("\n=== MECHANISM ===")
    for run in ARMS:
        m = report["mechanism"].get(run, {})
        print(f"  {run:28s} router={m.get('final_router_acc',0):.3f} inclusion={m.get('final_inclusion_acc',0):.3f}"
              f" copy_mix={m.get('final_copy_mix',0):.4f} ce={m.get('final_ce',0):.4f}")

    print("\n=== PANELS ===")
    for pn, arms in report["panels"].items():
        for run in sorted(arms):
            print(f"  {pn:18s} {run:28s} {arms[run]['correct']}/{arms[run]['n']} = {arms[run]['rate']:.1f}%")


if __name__ == "__main__":
    main()
