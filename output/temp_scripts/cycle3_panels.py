"""Build the four remaining challenge panels from DEV families.

Natural selection first (queries whose gold contains >=1 field of the class);
transform panel additionally admits date/percent constructions on DEV rows
(same validated transforms as the material builder). Family-capped sampling.
"""
import collections
import json
import random
import re
import sys

sys.path.insert(0, r"C:/Users/<USER>/.codex/tmp/zcode_takeover/bench")
from annotate_v2 import classify_v2
from annotate_actions import query_numbers
from cycle3_material import (parse_back, natural_to_iso, iso_to_natural, rng_for,
                              field_classes)

OUT = (r"C:/Users/<USER>/.codex/worktrees/cd-scope-carrier/TokMem-experiment/side_research/"
       r"cd_scope_carrier/runs/CYCLE3_DATA_V1")
SEED = 20261120
TARGET = 600
FAMILY_CAP_FRAC = 0.10

rows = [json.loads(l) for l in open(OUT + "/DEV.jsonl", encoding="utf-8")]


def sample(pool, tag):
    rng = random.Random(int(f"{SEED}{hash(tag) % 97:02d}"))
    pool = sorted(pool, key=lambda r: r["query_id"])
    rng.shuffle(pool)
    cap = max(2, int(TARGET * FAMILY_CAP_FRAC))
    by_family = collections.Counter()
    picked = []
    for r in pool:
        if len(picked) >= TARGET:
            break
        if by_family[r["family_id"]] >= cap:
            continue
        by_family[r["family_id"]] += 1
        picked.append(r)
    return picked


def transform_variants(rec):
    out = []
    params = rec["tool"]["parameters"]
    for f, v in rec["arguments"].items():
        if not isinstance(v, str):
            continue
        iso = natural_to_iso(v)
        if iso and iso in rec["query"] and not re.search(r"\b(yyyy|yy|mm|dd|%Y|%m|%d)\b|format", rec["query"], re.I):
            new = dict(rec)
            new["query"] = rec["query"].replace(iso, iso_to_natural(iso, rng_for(rec["query_id"], "dateswap")), 1)
            new["query_id"] = rec["query_id"] + ":dateswap:" + f
            if parse_back(new, f, "transform"):
                out.append(new)
            break
        try:
            fv = float(str(v))
        except Exception:
            continue
        if 0 < fv < 1 and abs(fv * 100 - round(fv * 100)) < 1e-9:
            m = re.search(r"(?<![\d.])" + re.escape(str(v)) + r"(?![\d])", rec["query"])
            if m:
                new = dict(rec)
                new["query"] = rec["query"][:m.start()] + f"{fv * 100:g}%" + rec["query"][m.end():]
                new["query_id"] = rec["query_id"] + ":pctswap:" + f
                if parse_back(new, f, "transform"):
                    out.append(new)
                break
    return out


pools = collections.defaultdict(list)
for rec in rows:
    cls = set(field_classes(rec).values())
    if "infer_symbol" in cls:
        pools["CHA_INFER_SYM"].append(rec)
    if "infer_number" in cls:
        pools["CHA_INFER_NUM"].append(rec)
    if "nested_structure" in cls:
        pools["CHA_NEST"].append(rec)
    if "transform" in cls:
        pools["CHA_TRANSFORM"].append(rec)
    if "infer_symbol" not in cls and "transform" not in cls:
        for new in transform_variants(rec):
            pools["CHA_TRANSFORM"].append(new)

stats = {}
for name, pool in pools.items():
    picked = sample(pool, name)
    picked.sort(key=lambda r: r["query_id"])
    path = f"{OUT}/{name}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in picked:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True, default=str) + "\n")
    fams = len({r["family_id"] for r in picked})
    constructed = sum(1 for r in picked if ":dateswap:" in r["query_id"] or ":pctswap:" in r["query_id"])
    stats[name] = dict(pool=len(pool), picked=len(picked), families=fams, constructed=constructed)

json.dump(stats, open(OUT + "/PANELS.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(stats, indent=1))
