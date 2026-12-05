"""Field-level value-action annotation across xlam-60k / ToolACE / BFCL.

For every (query, called function schema, gold argument) field, classify how the
value relates to the request text. Purpose: measure the natural action
distribution before deciding expert categories. Pure CPU, no model output.
"""
import collections
import json
import math
import random
import re
import sys

BENCH = r"C:/Users/<USER>/.codex/tmp/zcode_takeover/bench"
BFCL = (r"C:/Users/<USER>/Documents/Codex-Restored-Projects/TokMem-experiment/repos/TokMem-main/"
        r"datasets/bfcl_official/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/"
        r"berkeley-function-call-leaderboard/bfcl_eval/data")

NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
RATIOS = [1000, 1 / 1000, 60, 1 / 60, 3600, 1 / 3600, 24, 1 / 24, 12, 1 / 12, 7, 1 / 7,
          100, 1 / 100, 1024, 1 / 1024, 0.621371, 1.60934, 2.20462, 0.453592, 3.28084,
          0.3048, 1.8, 1 / 1.8, 1e6, 1e-6, 10, 0.1, 16, 1 / 16]


def parse_date(v):
    if not isinstance(v, str):
        return None
    m = DATE_RE.fullmatch(v.strip())
    if m:
        return v.strip()
    m2 = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", v.strip())
    if m2:
        return "-".join(x.zfill(2) for x in (m2.group(3), m2.group(1), m2.group(2)))
    return None


def query_numbers(q):
    out = []
    for m in NUM_RE.finditer(q):
        try:
            out.append(float(m.group().replace(",", "")))
        except ValueError:
            pass
    return out


def classify(field, value, spec, q, qnums):
    if value is None or value == "" or value == "null":
        return "omit_null"
    if isinstance(value, bool):
        return "bool_choice"
    if isinstance(spec, dict) and isinstance(value, str) and spec.get("enum") and value in spec["enum"]:
        return "enum_choice"
    if not isinstance(value, (int, float)) and not (isinstance(value, str) and value.strip() != ""):
        return "type_other"
    sv = value if isinstance(value, str) else json.dumps(value)
    # verbatim string copy (word-ish boundary)
    if isinstance(value, str) and re.search(r"(?<![A-Za-z0-9_])" + re.escape(value) + r"(?![A-Za-z0-9_])", q):
        return "verbatim_copy"
    # numeric handling
    if isinstance(value, (int, float)) or NUM_RE.fullmatch(str(value).strip()):
        try:
            v = float(str(value).replace(",", ""))
        except ValueError:
            v = None
        if v is not None:
            if any(abs(v - x) <= 1e-9 * max(1, abs(v)) for x in qnums):
                return "numeric_copy"
            d = parse_date(str(value))
            if d and any(parse_date(m) == d for m in re.findall(r"[\d]{1,4}[-/][\d]{1,2}[-/][\d]{1,4}", q)):
                return "date_reformat"
            for x in qnums:
                if x != 0:
                    for r in RATIOS:
                        if abs(abs(v / x) - r) / r < 2e-3:
                            return "unit_convert"
            # pair arithmetic on query numbers
            for i, a in enumerate(qnums):
                for b in qnums[i:]:
                    for op in (lambda x, y: x + y, lambda x, y: x - y, lambda x, y: y - x,
                               lambda x, y: x * y if x and y else None,
                               lambda x, y: x / y if y else None):
                        t = op(a, b)
                        if t is not None and abs(t - v) <= 2e-3 * max(1.0, abs(v)):
                            return "computed_pair"
            return "numeric_other"
    if isinstance(value, str):
        low = value.lower()
        if re.search(r"(?<![A-Za-z0-9_])" + re.escape(low) + r"(?![A-Za-z0-9_])", q.lower()):
            return "case_variant_copy"
        if value.lower() in q.lower():
            return "partial_copy"
        return "string_absent"
    return "type_other"


def iterate_xlam():
    rows = json.load(open(BENCH + "/xlam60k.json", encoding="utf-8"))
    for row in rows:
        try:
            answers = json.loads(row["answers"])
            schemas = {t["name"]: t.get("parameters", {}) for t in json.loads(row["tools"])
                       if isinstance(t, dict)}
        except Exception:
            continue
        for call in answers:
            name = call.get("name")
            for f, v in (call.get("arguments") or {}).items():
                yield ("xlam", row["query"], f, v, schemas.get(name, {}).get(f, None))


PYCALL_RE = re.compile(r"\[(\w+)\((.*?)\)\]", re.S)
KWARG_RE = re.compile(r'(\w+)\s*=\s*("(?:[^"\\]|\\.)*"|-?\d[\d.,]*|true|false|null)')


def iterate_toolace():
    rows = json.load(open(BENCH + "/toolace.json", encoding="utf-8"))
    for row in rows:
        convs = row.get("conversations") or []
        query_parts = []
        for turn in convs:
            role = turn.get("from", turn.get("role"))
            content = turn.get("value", turn.get("content", ""))
            if role in ("human", "user"):
                query_parts.append(content)
            elif role in ("gpt", "assistant") and PYCALL_RE.search(content):
                q = "\n".join(query_parts)
                for m in PYCALL_RE.finditer(content):
                    for km in KWARG_RE.finditer(m.group(2)):
                        key, raw = km.group(1), km.group(2)
                        try:
                            value = json.loads(raw)
                        except Exception:
                            value = raw.strip('"')
                        yield ("toolace", q, key, value, None)


def iterate_bfcl():
    import os
    answer_dir = BFCL + "/possible_answer"
    for name in ("BFCL_v4_live_simple", "BFCL_v4_simple"):
        qpath = f"{BFCL}/{name}.json"
        apath = f"{answer_dir}/{name}.json"
        if not (os.path.exists(qpath) and os.path.exists(apath)):
            continue
        answers = [json.loads(l) for l in open(apath, encoding="utf-8") if l.strip()]
        for i, line in enumerate(open(qpath, encoding="utf-8")):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            try:
                q = " ".join(t["content"] for turn in row["question"] for t in turn
                             if isinstance(turn, list))
            except Exception:
                q = str(row.get("question", ""))
            schemas = {}
            for doc in row.get("function", []) or []:
                if isinstance(doc, dict):
                    props = (doc.get("parameters") or {}).get("properties", {})
                    schemas[doc.get("name", "")] = props
            gt = answers[i].get("ground_truth", []) if i < len(answers) else []
            for group in gt if isinstance(gt, list) else []:
                for name_call, params in (group or {}).items():
                    for f, vals in (params or {}).items():
                        value = vals[0] if isinstance(vals, list) and vals else vals
                        yield ("bfcl", q, f, value, schemas.get(name_call, {}).get(f))


def main():
    stats = collections.defaultdict(collections.Counter)
    exemplars = collections.defaultdict(list)
    n_fields = collections.Counter()
    rng = random.Random(20261118)
    for dataset, q, field, value, spec in list(iterate_xlam()) + list(iterate_toolace()) + list(iterate_bfcl()):
        action = classify(field, value, spec, q, query_numbers(q))
        stats[dataset][action] += 1
        n_fields[dataset] += 1
        key = (dataset, action)
        if len(exemplars[key]) < 4:
            exemplars[key].append(dict(field=field, value=str(value)[:60], query=q[:160]))
    report = {}
    for ds in stats:
        total = sum(stats[ds].values())
        report[ds] = dict(total_fields=total,
                          distribution={k: dict(n=v, pct=round(100 * v / total, 2))
                                        for k, v in stats[ds].most_common()})
    out = dict(distribution=report, exemplars={f"{ds}|{a}": v for (ds, a), v in exemplars.items()},
               scope="rule-based v1 action annotation; numeric_other/string_absent are the pools for empirical clustering")
    path = r"C:/Users/<USER>/.codex/worktrees/cd-scope-carrier/TokMem-experiment/side_research/cd_scope_carrier/runs/BENCH_ACTION_SURVEY_V1/READOUT.json"
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
