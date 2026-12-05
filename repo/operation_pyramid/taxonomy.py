
"""Frozen action-classifier vendored for self-contained deployment.

Verbatim logic from runs/BENCH_ACTION_SURVEY_V1/annotate_v2.py (post date-dispatch
fix, 2026-11-19) and its v1 dependency classify/query_numbers helpers. The
cycle-3 data, labels and panels were all produced with this classifier; any
change here invalidates the frozen cache.
"""
import re

MONTHS = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"])}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})
NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
RATIOS = [1000, 1 / 1000, 60, 1 / 60, 3600, 1 / 3600, 24, 1 / 24, 12, 1 / 12, 7, 1 / 7,
          100, 1 / 100, 1024, 1 / 1024, 0.621371, 1.60934, 2.20462, 0.453592, 3.28084,
          0.3048, 1.8, 1 / 1.8, 1e6, 1e-6, 10, 0.1, 16, 1 / 16]
DATE_PATTERNS = [
    re.compile(r"(\d{1,2})(?:st|nd|rd|th)?\s+(" + "|".join(MONTHS) + r")\.?\s+(\d{4})", re.I),
    re.compile(r"(" + "|".join(MONTHS) + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})", re.I),
    re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})"),
    re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})"),
]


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


def date_value(v):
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


def query_numbers(q):
    out = []
    for m in NUM_RE.finditer(q):
        try:
            out.append(float(m.group().replace(",", "")))
        except ValueError:
            pass
    return out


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


def classify(field, value, spec, q, qnums):
    """v1 rule classifier (verbatim from annotate_actions.py)."""
    if value is None or value == "" or value == "null":
        return "omit_null"
    if isinstance(value, bool):
        return "bool_choice"
    if isinstance(spec, dict) and isinstance(value, str) and spec.get("enum") and value in spec["enum"]:
        return "enum_choice"
    if not isinstance(value, (int, float)) and not (isinstance(value, str) and value.strip() != ""):
        return "type_other"
    if not isinstance(value, str) or NUM_RE.fullmatch(str(value).strip()):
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
        if re.search(r"(?<![A-Za-z0-9_])" + re.escape(value) + r"(?![A-Za-z0-9_])", q):
            return "verbatim_copy"
        return "string_absent"
    return "type_other"


def classify_v2(field, value, spec, q, qnums):
    """Four-expert taxonomy (verbatim from annotate_v2.py, post fix)."""
    v1 = classify(field, value, spec, q, qnums)
    if v1 in ("verbatim_copy", "numeric_copy", "partial_copy", "case_variant_copy"):
        return "base_copy"
    if v1 in ("unit_convert", "computed_pair"):
        return "transform"
    if v1 == "type_other":
        return "nested_structure"
    if v1 == "omit_null":
        return "default_omit"
    if v1 == "bool_choice":
        return "default_omit"
    if v1 == "enum_choice":
        return "infer_symbol"
    if v1 in ("string_absent", "numeric_other"):
        dv = date_value(value) if isinstance(value, str) else None
        if dv and any(dv == x for x in query_dates(q)):
            return "transform"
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
            sv = str(value).strip()
            parts = [p.strip() for p in sv.split(",") if p.strip()]
            if len(parts) >= 2:
                try:
                    nums = [float(p.replace(",", "")) for p in parts]
                    if all(any(abs(n - x) <= 1e-9 * max(1, abs(x)) for x in qnums) for n in nums):
                        return "transform"
                except Exception:
                    pass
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
