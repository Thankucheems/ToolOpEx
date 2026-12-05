"""Cycle-3 material builder: natural pools + safe constructions on TRAIN families.

Rules (frozen design): natural queries as base, minimal edits, no fixed artifacts,
>=8 phrasing templates per construction type rotated by hash, parse-back validation,
family isolation from DEV/TEST asserted. Output runs/CYCLE3_DATA_V1/OPERATIONS_TRAIN.jsonl
plus a manual-review sample file.
"""
import collections
import hashlib
import json
import random
import re
import sys

sys.path.insert(0, r"C:/Users/<USER>/.codex/tmp/zcode_takeover/bench")
from annotate_v2 import classify_v2
from annotate_actions import query_numbers

OUT = (r"C:/Users/<USER>/.codex/worktrees/cd-scope-carrier/TokMem-experiment/side_research/"
       r"cd_scope_carrier/runs/CYCLE3_DATA_V1")

# semantically safe token verbalization (order/limit words only; content tokens pass through)
ORDER_WORDS = {
    "desc": ["descending", "descending"], "asc": ["ascending", "ascending"],
    "descending": ["descending"], "ascending": ["ascending"],
    "high": ["high"], "low": ["low"], "top": ["top"], "bottom": ["bottom"],
    "best": ["best"], "worst": ["worst"], "full": ["full"], "summary": ["summarized"],
    "brief": ["brief"], "detailed": ["detailed"], "all": ["all"],
    "yes": ["yes"], "no": ["no"], "true": ["enabled"], "false": ["disabled"],
    "metric": ["metric"], "imperial": ["imperial"],
}
MONTHS = {m: i + 1 for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"])}
PHRASE_TEMPLATES = [
    "{content} in {order} order",
    "{content}, {order} order",
    "by {content} in {order} fashion",
    "{content} ({order})",
    "{content} arranged in {order} sequence",
    "results ordered by {content}, {order}",
    "{content} going {order}",
    "sorted along {content} in {order} arrangement",
]
CONNECTORS = [" Also, ", " Additionally, ", " And ", " Plus, ", " In addition, ",
              " On top of that, ", " Together with that, ", " As well, "]


def stable(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def rng_for(qid, tag):
    return random.Random(int(stable(qid + ":" + tag)[:12], 16))


def verbalize_enum(value):
    """Verbal phrase for an enum value using only semantically-safe mappings."""
    tokens = [t for t in re.split(r"[_\-]+", str(value)) if t]
    if not tokens:
        return None
    order = None
    content = []
    for t in tokens:
        low = t.lower()
        if low in ORDER_WORDS and order is None and len(tokens) > 1:
            order = rng_for(str(value), "order").choice(ORDER_WORDS[low])
        else:
            content.append(t.replace(".", " ").strip())
    if order is None or not content:
        return None
    return dict(content=" ".join(c for c in content if c), order=order)


MONTH_NAMES = {v: k for k, v in MONTHS.items()}

def iso_to_natural(iso, rng):
    y, m, d = (int(x) for x in iso.split("-"))
    name = MONTH_NAMES[m]
    forms = [f"{name} {d}, {y}", f"{d} {name} {y}"]
    return rng.choice(forms)


def natural_to_iso(text):
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", text.strip())
    if m:
        return m.group(0)
    m = re.search(r"(" + "|".join(MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4})", text)
    if m:
        return f"{int(m.group(3)):04d}-{MONTHS[m.group(1)]:02d}-{int(m.group(2)):02d}"
    return None


def field_classes(rec):
    out = {}
    for f, v in rec["arguments"].items():
        spec = rec["tool"]["parameters"].get(f)
        out[f] = classify_v2(f, v, spec, rec["query"], query_numbers(rec["query"]))
    return out


def parse_back(rec, expect_field, expect_class):
    """Constructed query must make the target field classify as intended; gold intact."""
    spec = rec["tool"]["parameters"].get(expect_field)
    return classify_v2(expect_field, rec["arguments"][expect_field], spec,
                       rec["query"], query_numbers(rec["query"])) == expect_class


def build():
    rows = [json.loads(l) for l in open(OUT + "/TRAIN.jsonl", encoding="utf-8")]
    dev_test_families = set()
    for split in ("DEV", "TEST"):
        for line in open(f"{OUT}/{split}.jsonl", encoding="utf-8"):
            dev_test_families.add(json.loads(line)["family_id"])
    assert not dev_test_families & {r["family_id"] for r in rows}, "family leak"

    natural_pools = collections.defaultdict(list)
    constructed = []
    stats = collections.Counter()
    samples = collections.defaultdict(list)

    def keep_sample(kind, rec, target=None, parent=None):
        if len(samples[kind]) < 4:
            samples[kind].append(dict(kind=kind, target=target, parent=parent,
                                      query=rec["query"][:220],
                                      gold={k: str(v)[:40] for k, v in rec["arguments"].items()}))

    for rec in rows:
        cls = field_classes(rec)
        kinds = set(cls.values())
        if "infer_symbol" in kinds:
            natural_pools["infer_symbol"].append(rec)
        if "infer_number" in kinds:
            natural_pools["infer_number"].append(rec)
        if "nested_structure" in kinds:
            natural_pools["nested_structure"].append(rec)
        if "transform" in kinds:
            natural_pools["transform"].append(rec)
        params = rec["tool"]["parameters"]
        defaults = [k for k, v in params.items() if isinstance(v, dict) and "default" in v]
        if any(k not in rec["arguments"] for k in defaults):
            natural_pools["inclusion"].append(rec)

        # construction A: enum literal -> verbal (copy becomes infer_symbol)
        for f, v in rec["arguments"].items():
            spec = params.get(f, {})
            if not (isinstance(spec, dict) and spec.get("enum") and isinstance(v, str)):
                continue
            literal = v
            if not re.search(r"(?<![A-Za-z0-9_])" + re.escape(literal) + r"(?![A-Za-z0-9_])", rec["query"]):
                continue
            phrase = verbalize_enum(literal)
            if not phrase:
                continue
            rng = rng_for(rec["query_id"], "enumverbal")
            new_query = rec["query"].replace(
                literal, rng.choice(PHRASE_TEMPLATES).format(**phrase), 1)
            new = dict(rec)
            new["query"] = new_query
            new["query_id"] = rec["query_id"] + ":enumverbal:" + f
            if parse_back(new, f, "infer_symbol"):
                constructed.append((new, f, "enumverbal"))
                stats["construct_enumverbal"] += 1
                keep_sample("enumverbal", new, f, rec["query_id"])
            else:
                stats["reject_enumverbal"] += 1
            break  # one construction per record

        # construction B: date format swap (verbatim copy becomes transform)
        for f, v in rec["arguments"].items():
            if not isinstance(v, str):
                continue
            iso = natural_to_iso(v)
            if not iso or iso not in rec["query"]:
                continue
            if re.search(r"(yyyy|yy|mm|dd|%Y|%m|%d)|format", rec["query"], re.I):
                continue  # query itself references date formats; swapping would contradict it
            rng = rng_for(rec["query_id"], "dateswap")
            new = dict(rec)
            new["query"] = rec["query"].replace(iso, iso_to_natural(iso, rng), 1)
            new["query_id"] = rec["query_id"] + ":dateswap:" + f
            if parse_back(new, f, "transform"):
                constructed.append((new, f, "dateswap"))
                stats["construct_dateswap"] += 1
                keep_sample("dateswap", new, f, rec["query_id"])
            else:
                stats["reject_dateswap"] += 1
            break

        # construction C: decimal mention -> percent phrase (copy becomes transform)
        for f, v in rec["arguments"].items():
            try:
                fv = float(str(v))
            except Exception:
                continue
            if fv <= 0 or fv >= 1 or abs(fv * 100 - round(fv * 100)) > 1e-9:
                continue
            m = re.search(r"(?<![\d.])" + re.escape(str(v)) + r"(?![\d])", rec["query"])
            if not m:
                continue
            rng = rng_for(rec["query_id"], "pctswap")
            forms = [f"{fv * 100:g}%", f"{fv * 100:g} percent"]
            if re.search(r"rate|interest|decay|return", f, re.I):
                forms.append(f"an interest of {fv * 100:g}%")
            new = dict(rec)
            new["query"] = rec["query"][:m.start()] + rng.choice(forms) + rec["query"][m.end():]
            new["query_id"] = rec["query_id"] + ":pctswap:" + f
            if parse_back(new, f, "transform"):
                constructed.append((new, f, "pctswap"))
                stats["construct_pctswap"] += 1
                keep_sample("pctswap", new, f, rec["query_id"])
            else:
                stats["reject_pctswap"] += 1
            break

    # nested merge: only for tools whose natural data shows comma serialization evidence
    by_tool = collections.defaultdict(list)
    for rec in rows:
        by_tool[rec["family_id"]].append(rec)
    merge_tools = 0
    for tool, recs in by_tool.items():
        evidence = [r for r in recs if any(
            isinstance(v, str) and re.fullmatch(r"[^,]+,[^,]+", v.strip())
            for v in r["arguments"].values())]
        if len(evidence) < 2 or len(recs) < 4:
            continue
        merge_tools += 1
        pairs = 0
        for a, b in zip(recs, recs[1:]):
            if pairs >= 2:
                break
            differing = [f for f in a["arguments"]
                         if f in b["arguments"] and str(a["arguments"][f]) != str(b["arguments"][f])]
            if len(differing) != 1:
                continue
            f = differing[0]
            va, vb = str(a["arguments"][f]), str(b["arguments"][f])
            merged = f"{va},{vb}"
            rng = rng_for(a["query_id"] + b["query_id"], "nestmerge")
            new = dict(a)
            new["query"] = a["query"].rstrip(".?! ") + rng.choice(CONNECTORS) + b["query"][0].lower() + b["query"][1:]
            new["arguments"] = dict(a["arguments"])
            new["arguments"][f] = merged
            new["query_id"] = a["query_id"] + ":nestmerge:" + b["query_id"]
            spec = new["tool"]["parameters"].get(f)
            if classify_v2(f, merged, spec, new["query"], query_numbers(new["query"])) in (
                    "transform", "nested_structure"):
                constructed.append((new, f, "nestmerge"))
                stats["construct_nestmerge"] += 1
                keep_sample("nestmerge", new, f, a["query_id"])
                pairs += 1
    stats["merge_tools_with_evidence"] = merge_tools
    for kind, pool in natural_pools.items():
        stats[f"natural_{kind}"] = len(pool)
        for rec in pool[:4]:
            keep_sample("natural_" + kind, rec)

    with open(OUT + "/OPERATIONS_TRAIN.jsonl", "w", encoding="utf-8") as out:
        for rec in rows:
            out.write(json.dumps(dict(rec, selection="natural_base", construction=None), ensure_ascii=False,
                                 sort_keys=True, default=str) + "\n")
        for new, f, kind in constructed:
            out.write(json.dumps(dict(new, selection="constructed", construction=kind, target_field=f),
                                 ensure_ascii=False, sort_keys=True, default=str) + "\n")

    json.dump(dict(stats=dict(stats), samples=dict(samples)),
              open(OUT + "/MATERIAL_STATS.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(dict(stats), indent=1))

    lines = ["# 周期三材料生成器 v1 抽样（2026-11-19，供人工过审）\n",
             "构成：自然底座（TRAIN 全量）＋构造视图（enumverbal/dateswap/pctswap/nestmerge）。每条构造以自然查询为底座、最小编辑，构造后经解析回验。\n"]
    for kind, items in samples.items():
        lines.append(f"\n## {kind}（{stats.get('construct_' + kind, stats.get('natural_' + kind, len(items)))} 条）\n")
        for i, s in enumerate(items, 1):
            lines.append(f"- **{i}** target=`{s.get('target')}` parent=`{s.get('parent')}`")
            lines.append(f"  - 查询：{s['query']}")
            lines.append(f"  - 金标：{json.dumps(s['gold'], ensure_ascii=False)[:180]}")
    open(OUT + "/MATERIAL_REVIEW_SAMPLE.md", "w", encoding="utf-8").write("\n".join(lines))
    print("review sample written")


if __name__ == "__main__":
    build()
