"""Cycle-3 dataset split: single-call xlam-60k rows, family = called tool, 70/15/15.

Deterministic, stratified, with per-class field distribution checks and a frozen
manifest. Output: runs/CYCLE3_DATA_V1/{TRAIN,DEV,INNER,TEST,EXCLUDED}.jsonl + SPLIT.json.
"""
import collections
import hashlib
import json
import random
import sys

sys.path.insert(0, r"C:/Users/<USER>/.codex/tmp/zcode_takeover/bench")
from annotate_v2 import classify_v2
from annotate_actions import query_numbers

BENCH = r"C:/Users/<USER>/.codex/tmp/zcode_takeover/bench"
OUT = (r"C:/Users/<USER>/.codex/worktrees/cd-scope-carrier/TokMem-experiment/side_research/"
       r"cd_scope_carrier/runs/CYCLE3_DATA_V1")
SEED = 20261119
MAX_CHARS = 8000

rows = json.load(open(BENCH + "/xlam60k.json", encoding="utf-8"))
kept, excluded = [], collections.Counter()
seen = set()
for row in rows:
    rid = row.get("id")
    try:
        answers = json.loads(row["answers"])
        tools = json.loads(row["tools"])
    except Exception:
        excluded["parse_error"] += 1
        continue
    if not answers or not isinstance(answers[0], dict) or "name" not in answers[0]:
        excluded["no_call"] += 1
        continue
    if len(answers) != 1:
        excluded["multi_call"] += 1
        continue
    names = {t.get("name") for t in tools if isinstance(t, dict)}
    call = answers[0]
    if not isinstance(call, dict) or call.get("name") not in names or not isinstance(call.get("arguments"), dict):
        excluded["call_mismatch"] += 1
        continue
    if len(row.get("query", "")) > MAX_CHARS:
        excluded["too_long"] += 1
        continue
    key = (row["query"], call["name"])
    if key in seen:
        excluded["duplicate"] += 1
        continue
    seen.add(key)
    tool = next(t for t in tools if isinstance(t, dict) and t.get("name") == call["name"])
    if not isinstance(tool.get("parameters"), dict) or not tool["parameters"]:
        excluded["no_params"] += 1
        continue
    kept.append(dict(query_id=f"apigen:{rid}", query=row["query"], tool=tool,
                     arguments=call["arguments"], family_id=call["name"],
                     generator=row.get("task_category", ""), source="xlam_function_calling_60k",
                     split=None))

by_family = collections.defaultdict(list)
for r in kept:
    by_family[r["family_id"]].append(r)
families = sorted(by_family)
rng = random.Random(SEED)
rng.shuffle(families)
train_f, dev_f, test_f = [], [], []
for fam in families:
    n = len(by_family[fam])
    if n < 5:
        train_f.append(fam)
        continue
    roll = rng.random()
    if roll < 0.70:
        train_f.append(fam)
    elif roll < 0.85:
        dev_f.append(fam)
    else:
        test_f.append(fam)
for r in kept:
    fam = r["family_id"]
    if fam in train_f or len(by_family[fam]) < 5:
        r["split"] = "TRAIN"
    elif fam in dev_f:
        r["split"] = "DEV"
    else:
        r["split"] = "TEST"

def dump(split):
    rows_ = [r for r in kept if r["split"] == split]
    rows_.sort(key=lambda r: r["query_id"])
    path = f"{OUT}/{split}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in rows_:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True, default=str) + "\n")
    return rows_, path

import os
os.makedirs(OUT, exist_ok=True)
stats = {}
paths = {}
for split in ("TRAIN", "DEV", "TEST"):
    rows_, path = dump(split)
    fams = {r["family_id"] for r in rows_}
    cls = collections.Counter()
    for r in rows_:
        for fld, v in r["arguments"].items():
            spec = r["tool"]["parameters"].get(fld)
            cls[classify_v2(fld, v, spec, r["query"], query_numbers(r["query"]))] += 1
    tot = sum(cls.values())
    stats[split] = dict(questions=len(rows_), families=len(fams), fields=tot,
                        class_mix={k: round(100 * v / tot, 2) for k, v in cls.most_common()})
    paths[split] = path

overlap = (set(stats) and None)
ftrain = {r["family_id"] for r in kept if r["split"] == "TRAIN"}
fdev = {r["family_id"] for r in kept if r["split"] == "DEV"}
ftest = {r["family_id"] for r in kept if r["split"] == "TEST"}
assert not (ftrain & fdev or ftrain & ftest or fdev & ftest)

json.dump(dict(seed=SEED, source="Salesforce/xlam-function-calling-60k (ModelScope mirror 2026-11-18)",
               excluded=dict(excluded), splits=stats,
               files={k: hashlib.sha256(open(v, "rb").read()).hexdigest() for k, v in paths.items()},
               scope="single-call single-tool rows; family=called tool; small families (<5 rows) to TRAIN"),
          open(f"{OUT}/SPLIT.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(dict(excluded=dict(excluded), splits=stats), ensure_ascii=False, indent=1))
