"""Error attribution across reference lines: plain LoRA (clean) vs OP12 (expert-trained)."""
import collections
import json
import os
import sys

sys.path.insert(0, r"C:/Users/<USER>/.codex/tmp/zcode_takeover/bench")
from annotate_actions import classify, query_numbers

BASE = r"C:/Users/<USER>/.codex/worktrees/cd-scope-carrier/TokMem-experiment/side_research/cd_scope_carrier"
DEV = BASE + r"/inputs/APIGEN_NATIVE_PARAMS_FAMILY_V1/DEV.jsonl"

LINES = {
    "plain_lora": ["OP8_PRIORITY_BASELINES_V1/S20270211_lora", "OP8_PRIORITY_BASELINES_V1/S20270225_lora"],
    "op12": ["OP12_POINTER_COPY_V1/S20270211_shared", "OP12_POINTER_COPY_V1/S20270211_experts",
             "OP12_POINTER_COPY_V1/S20270225_shared", "OP12_POINTER_COPY_V1/S20270225_experts"],
}

records = {}
for line in open(DEV, encoding="utf-8"):
    r = json.loads(line)
    records[r["query_id"]] = r

CLASS_OF = {}


def field_class(rec, field, value):
    key = (rec["query_id"], field)
    if key not in CLASS_OF:
        spec = rec["tool"]["parameters"].get(field)
        CLASS_OF[key] = classify(field, value, spec, rec["query"], query_numbers(rec["query"]))
    return CLASS_OF[key]


def norm(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, default=str)


def fields_of(row):
    yield from row.get("arguments", []).items() if False else []


def run_line(paths):
    fields_by_class = collections.Counter()
    wrong_by_class = collections.Counter()
    wrong_questions = total_questions = 0
    for run in paths:
        for name in ("SELECTED_DEV.jsonl", "FINAL_DEV.jsonl", "DEV.jsonl"):
            path = f"{BASE}/runs/{run}/{name}"
            if os.path.exists(path):
                break
        else:
            raise FileNotFoundError(run)
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            gen = row.get("result", row).get("arguments")
            if isinstance(gen, str):
                try:
                    gen = json.loads(gen)
                except Exception:
                    gen = None
            if not isinstance(gen, dict):
                gen = {}
            rec = records[row["query_id"]]
            total_questions += 1
            wrong_questions += (not (row.get("result", row).get("correct")))
            for f, v in rec["arguments"].items():
                cls = field_class(rec, f, v)
                fields_by_class[cls] += 1
                if f not in gen or norm(gen[f]) != norm(v):
                    wrong_by_class[cls] += 1
            for f in gen:
                if f not in rec["arguments"]:
                    fields_by_class["extra_field"] += 1
                    wrong_by_class["extra_field"] += 1
    return fields_by_class, wrong_by_class, total_questions, wrong_questions


report = {}
for line, paths in LINES.items():
    fc, wc, nq, wq = run_line(paths)
    total_wrong = sum(wc.values())
    report[line] = dict(
        runs=len(paths), questions=nq, wrong_questions=wq, wrong_fields=total_wrong,
        by_action=[dict(action=c, fields=n, wrong=wc[c],
                        error_rate=round(100 * wc[c] / n, 2),
                        error_mass=round(100 * wc[c] / total_wrong, 2))
                   for c, n in fc.most_common()])
out = BASE + r"/runs/BENCH_ACTION_SURVEY_V1/ERROR_ATTRIBUTION_V2.json"
json.dump(report, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for line, r in report.items():
    print("=====", line, "wrong_questions=%d/%d wrong_fields=%d" % (r["wrong_questions"], r["questions"], r["wrong_fields"]))
    for x in r["by_action"]:
        print("  %-16s err=%6.2f%%  mass=%5.2f%%  (n=%d)" % (x["action"], x["error_rate"], x["error_mass"], x["fields"]))
