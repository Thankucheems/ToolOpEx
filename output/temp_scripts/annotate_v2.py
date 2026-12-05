"""V2 action annotation (xlam-60k only), mapped onto the frozen base-chain + four-expert taxonomy."""
import collections
import json
import re
import sys

sys.path.insert(0, r"C:/Users/<USER>/.codex/tmp/zcode_takeover/bench")
from annotate_actions import NUM_RE, RATIOS, classify as classify_v1, query_numbers

BENCH = r"C:/Users/<USER>/.codex/tmp/zcode_takeover/bench"
MONTHS = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"])}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})
DATE_PATTERNS = [
    re.compile(r"(\d{1,2})(?:st|nd|rd|th)?\s+(" + "|".join(MONTHS) + r")\.?\s+(\d{4})", re.I),
    re.compile(r"(" + "|".join(MONTHS) + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})", re.I),
    re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})"),
    re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})"),
]


def date_value(v):
    """Return (y,m,d) when v is a date literal, else None."""
    if not isinstance(v, str):
        return None
    s = v.strip()
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})(?:T00:00:00Z?)?", s)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = re.fullmatch(r"(\d{4})(\d{2})(\d{2})", s)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    return None


def query_dates(q):
    found = []
    for idx, pat in enumerate(DATE_PATTERNS):
        for m in pat.finditer(q):
            try:
                if idx == 0:      # D Month YYYY
                    d = int(m.group(1)); mon = MONTHS[m.group(2).lower()[:3]]; y = int(m.group(3))
                elif idx == 1:    # Month D, YYYY
                    mon = MONTHS[m.group(1).lower()[:3]]; d = int(m.group(2)); y = int(m.group(3))
                elif idx == 2:    # ISO
                    y, mon, d = (int(x) for x in m.groups())
                else:             # M/D/YYYY
                    mon, d, y = (int(x) for x in m.groups())
                if 1 <= mon <= 12 and 1 <= d <= 31:
                    found.append((y, mon, d))
            except Exception:
                continue
    return found


def classify_v2(field, value, spec, q, qnums):
    """Four-expert taxonomy: base / infer_symbol / infer_number / default_omit / nested / transform."""
    v1 = classify_v1(field, value, spec, q, qnums)
    if v1 in ("verbatim_copy", "numeric_copy", "partial_copy", "case_variant_copy"):
        return "base_copy"
    if v1 in ("unit_convert", "computed_pair"):
        return "transform"
    if v1 == "type_other":
        return "nested_structure"
    if v1 in ("omit_null",):
        return "default_omit"
    if v1 == "bool_choice":
        return "default_omit"  # flag defaults dominate; noted as mixed channel
    if v1 == "enum_choice":
        return "infer_symbol"
    if v1 in ("string_absent", "numeric_other"):
        # date reformats move to transform
        dv = date_value(value) if isinstance(value, str) else None
        if dv and any(dv == x for x in query_dates(q)):
            return "transform"
        if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()) is None:
            pass
        # percent conversion 2% -> 0.02
        try:
            v = float(str(value).replace(",", ""))
        except Exception:
            v = None
        if v is not None:
            for x in qnums:
                if abs(v * 100 - x) <= 1e-9 * max(1, abs(x)):
                    return "transform"
                if x != 0 and abs(v - x / 100.0) <= 1e-9 * max(1e-9, abs(v)):
                    return "transform"
            # serialization of multiple query numbers ("1,8")
            sv = str(value).strip()
            parts = [p.strip() for p in sv.split(",") if p.strip()]
            if len(parts) >= 2:
                try:
                    nums = [float(p.replace(",", "")) for p in parts]
                    if all(any(abs(n - x) <= 1e-9 * max(1, abs(x)) for x in qnums) for n in nums):
                        return "transform"
                except Exception:
                    pass
            # schema default or common defaults
            if isinstance(spec, dict) and spec.get("default") is not None:
                try:
                    if str(spec["default"]) == str(value):
                        return "default_omit"
                except Exception:
                    pass
            if str(value) in ("0", "1", "10", "20", "50", "100") and not qnums:
                return "default_omit"
            return "infer_number"
        return "infer_symbol"
    return "base_copy"


def main():
    rows = json.load(open(BENCH + "/xlam60k.json", encoding="utf-8"))
    stats = collections.Counter()
    samples = collections.defaultdict(list)
    total = 0
    for row in rows:
        try:
            answers = json.loads(row["answers"])
            schemas = {t["name"]: t.get("parameters", {}) for t in json.loads(row["tools"])
                       if isinstance(t, dict)}
        except Exception:
            continue
        for call in answers:
            props = schemas.get(call.get("name"), {})
            for f, v in (call.get("arguments") or {}).items():
                spec = props.get(f) if isinstance(props, dict) else None
                cls = classify_v2(f, v, spec, row["query"], query_numbers(row["query"]))
                stats[cls] += 1
                total += 1
                if len(samples[cls]) < 6:
                    samples[cls].append(dict(field=f, value=str(v)[:60], query=row["query"][:140]))
    out = dict(total_fields=total,
               distribution={k: dict(n=v, pct=round(100 * v / total, 2)) for k, v in stats.most_common()},
               exemplars={k: v for k, v in samples.items()},
               taxonomy=["base_copy", "infer_symbol", "infer_number", "default_omit", "nested_structure", "transform"],
               scope="v2 four-expert taxonomy on xlam-60k full")
    path = (r"C:/Users/<USER>/.codex/worktrees/cd-scope-carrier/TokMem-experiment/side_research/"
            r"cd_scope_carrier/runs/BENCH_ACTION_SURVEY_V1/READOUT_V2.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out["distribution"], indent=1))


if __name__ == "__main__":
    main()
