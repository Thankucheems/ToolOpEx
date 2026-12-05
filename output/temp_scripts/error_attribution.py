"""Error-mass attribution: which action classes do wrong fields fall into on natural DEV?"""
import collections
import json
import os
import sys

sys.path.insert(0, r"C:/Users/<USER>/.codex/tmp/zcode_takeover/bench")
from annotate_actions import classify, query_numbers

BASE = r"C:/Users/<USER>/.codex/worktrees/cd-scope-carrier/TokMem-experiment/side_research/cd_scope_carrier"
DEV = BASE + r"/inputs/APIGEN_NATIVE_PARAMS_FAMILY_V1/DEV.jsonl"
RUNS = ["OP12_POINTER_COPY_V1/S20270211_shared", "OP12_POINTER_COPY_V1/S20270211_experts",
        "OP12_POINTER_COPY_V1/S20270225_shared", "OP12_POINTER_COPY_V1/S20270225_experts"]

records = {}
for line in open(DEV, encoding="utf-8"):
    r = json.loads(line)
    records[r["query_id"]] = r


def field_class(rec, field, value):
    spec = rec["tool"]["parameters"].get(field)
    return classify(field, value, spec, rec["query"], query_numbers(rec["query"]))


def norm(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, default=str)


pools = {"all_runs": (collections.Counter(), collections.Counter())}  # class -> (fields, wrong)
per_run = {}
for run in RUNS:
    path = f"{BASE}/runs/{run}/SELECTED_DEV.jsonl"
    if not os.path.exists(path):
        path = f"{BASE}/runs/{run}/FINAL_DEV.jsonl"
    wrong_fields_by_class = collections.Counter()
    fields_by_class = collections.Counter()
    wrong_questions = 0
    total_questions = 0
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        qid = row["query_id"]
        rec = records[qid]
        gold = rec["arguments"]
        gen = row["result"].get("arguments")
        if isinstance(gen, str):
            try:
                gen = json.loads(gen)
            except Exception:
                gen = None
        total_questions += 1
        q_wrong = not row["result"]["correct"]
        wrong_questions += q_wrong
        if not isinstance(gen, dict):
            gen = {}
        for f, v in gold.items():
            cls = field_class(rec, f, v)
            fields_by_class[cls] += 1
            bad = (f not in gen) or (norm(gen[f]) != norm(v))
            if bad:
                wrong_fields_by_class[cls] += 1
        for f in gen:
            if f not in gold:
                fields_by_class["extra_field"] += 1
                wrong_fields_by_class["extra_field"] += 1
    per_run[run.split("/")[-1]] = dict(
        questions=total_questions, wrong_questions=wrong_questions,
        fields=fields_by_class, wrong=wrong_fields_by_class)

pooled_fields = collections.Counter()
pooled_wrong = collections.Counter()
for r in per_run.values():
    pooled_fields.update(r["fields"])
    pooled_wrong.update(r["wrong"])

total_wrong = sum(pooled_wrong.values())
rows = []
for cls, n in pooled_fields.most_common():
    w = pooled_wrong[cls]
    rows.append(dict(action=cls, fields=n, wrong=w,
                     error_rate=round(100 * w / n, 2),
                     share_of_error_mass=round(100 * w / total_wrong, 2)))
report = dict(pooled_over_4_runs=dict(total_wrong_fields=total_wrong, by_action=rows),
              per_run={k: dict(questions=v["questions"], wrong_questions=v["wrong_questions"],
                               wrong_by_action=dict(sorted(v["wrong"].items(), key=lambda x: -x[1])))
                       for k, v in per_run.items()},
              scope="field-level wrongness = missing field or serialized mismatch vs gold; action classes from v1 annotator")
out = BASE + r"/runs/BENCH_ACTION_SURVEY_V1/ERROR_ATTRIBUTION.json"
json.dump(report, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(report["pooled_over_4_runs"], ensure_ascii=False, indent=1))
print("written", out)
