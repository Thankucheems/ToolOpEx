"""Program-baseline ablation: what do constrained/assembler programs fix, what remains?

Post-hoc program processors applied to plain-LoRA outputs on DEV:
  P1 conservative: schema field filter + strip explicit-default fills + enum lexical repair
  P2 aggressive:   P1 + copy-filter (drop optional fields whose value appears nowhere in query)
Scoring: semantic (explicit default == omitted, both directions) and strict for reference.
"""
import collections
import json
import os
import re
import sys

sys.path.insert(0, r"C:/Users/<USER>/.codex/tmp/zcode_takeover/bench")
from annotate_v2 import classify_v2
from annotate_actions import query_numbers

BASE = r"C:/Users/<USER>/.codex/worktrees/cd-scope-carrier/TokMem-experiment/side_research/cd_scope_carrier"
RUNS = ["OP8_PRIORITY_BASELINES_V1/S20270211_lora", "OP8_PRIORITY_BASELINES_V1/S20270225_lora"]

records = {}
for line in open(BASE + r"/inputs/APIGEN_NATIVE_PARAMS_FAMILY_V1/DEV.jsonl", encoding="utf-8"):
    r = json.loads(line)
    records[r["query_id"]] = r


def norm(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, default=str).strip('"')


def in_query(value, q):
    s = str(value)
    if s and re.search(r"(?<![A-Za-z0-9_])" + re.escape(s) + r"(?![A-Za-z0-9_])", q):
        return True
    try:
        v = float(s.replace(",", ""))
        return any(abs(v - x) <= 1e-9 * max(1, abs(v)) for x in query_numbers(q))
    except Exception:
        return False


def enum_repair(value, spec, q):
    options = spec.get("enum") or []
    if not options or value in options:
        return value
    qtokens = set(re.findall(r"[a-z]+", q.lower()))
    best, score = value, 0
    for o in options:
        otokens = set(re.findall(r"[a-z]+", str(o).lower().replace("_", " ").replace("-", " ")))
        overlap = len(qtokens & otokens)
        if overlap > score:
            best, score = o, overlap
    return best


def program(gen, schema, q, aggressive):
    """schema: flat parameters map; returns processed arguments."""
    out = {}
    for f, v in (gen or {}).items():
        spec = schema.get(f)
        if spec is None:
            continue  # schema filter
        if isinstance(spec, dict) and "default" in spec and str(v) == str(spec["default"]):
            continue  # strip explicit-default fill (semantically == omitted)
        if isinstance(spec, dict) and spec.get("enum"):
            v = enum_repair(v, spec, q)
        out[f] = v
    if aggressive:
        kept = {}
        for f, v in out.items():
            spec = schema.get(f, {})
            required_like = isinstance(spec, dict) and spec.get("required")
            if required_like or in_query(v, q):
                kept[f] = v
        out = kept
    return out


def semantic_equal(gen, gold, schema):
    for f, v in gold.items():
        spec = schema.get(f, {})
        default = spec.get("default") if isinstance(spec, dict) else None
        if f in gen:
            if norm(gen[f]) != norm(v):
                return False
        elif default is not None and norm(default) == norm(v):
            continue  # gold filled default, model omitted -> equivalent
        else:
            return False
    for f, v in gen.items():
        if f in gold:
            continue
        spec = schema.get(f, {})
        default = spec.get("default") if isinstance(spec, dict) else None
        if default is None or norm(default) != norm(v):
            return False  # extra non-default value
    return True


def strict_equal(gen, gold):
    if set(gen or {}) != set(gold):
        return False
    return all(norm(gen[f]) == norm(v) for f, v in gold.items())


results = collections.Counter()
residual = collections.Counter()   # field errors remaining after P1+semantic
field_totals = collections.Counter()
for run in RUNS:
    for name in ("SELECTED_DEV.jsonl", "FINAL_DEV.jsonl", "DEV.jsonl"):
        path = f"{BASE}/runs/{run}/{name}"
        if os.path.exists(path):
            break
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        rec = records[row["query_id"]]
        schema = rec["tool"]["parameters"]
        q = rec["query"]
        gold = rec["arguments"]
        gen = row.get("result", row).get("arguments")
        if isinstance(gen, str):
            try:
                gen = json.loads(gen)
            except Exception:
                gen = None
        if not isinstance(gen, dict):
            gen = {}
        p1 = program(gen, schema, q, aggressive=False)
        p2 = program(gen, schema, q, aggressive=True)
        results["n"] += 1
        results["strict_raw"] += strict_equal(gen, gold)
        results["sem_raw"] += semantic_equal(gen, gold, schema)
        results["sem_p1"] += semantic_equal(p1, gold, schema)
        results["sem_p2"] += semantic_equal(p2, gold, schema)
        # residual field errors under P1 + semantic
        for f, v in gold.items():
            spec = schema.get(f, {})
            cls = classify_v2(f, v, spec, q, query_numbers(q))
            field_totals[cls] += 1
            default = spec.get("default") if isinstance(spec, dict) else None
            ok = f in p1 and norm(p1[f]) == norm(v)
            if not ok and not (f not in p1 and default is not None and norm(default) == norm(v)):
                residual[cls] += 1

total = results["n"]
table = {k: (v, round(100 * v / total, 2)) for k, v in results.items() if k != "n"}
out = dict(runs=RUNS, questions=total, scores=table,
           residual_after_p1_semantic={c: dict(wrong=residual[c], fields=field_totals[c],
                                               err=round(100 * residual[c] / field_totals[c], 2))
                                       for c in field_totals},
           scope="post-hoc program processors on plain LoRA DEV outputs")
path = BASE + r"/runs/BENCH_ACTION_SURVEY_V1/PROGRAM_BASELINE.json"
json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out["scores"], indent=1))
print("residual (P1+semantic):")
for c, x in sorted(out["residual_after_p1_semantic"].items(), key=lambda kv: -kv[1]["wrong"]):
    print("  %-16s wrong=%5d err=%6.2f%% (n=%d)" % (c, x["wrong"], x["err"], x["fields"]))
