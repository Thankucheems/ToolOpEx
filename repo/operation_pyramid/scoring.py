
"""Official cycle-3 scoring: semantic equivalence (primary) + strict (sensitivity)
with the conservative program layer (P1) from the program-baseline ablation.
"""
import json
import re


def _norm(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, default=str).strip('"')


def _in_query(value, q):
    s = str(value)
    if s and re.search(r"(?<![A-Za-z0-9_])" + re.escape(s) + r"(?![A-Za-z0-9_])", q):
        return True
    try:
        f = float(s.replace(",", ""))
        for m in re.finditer(r"\d[\d,]*\.?\d*", q):
            if abs(float(m.group().replace(",", "")) - f) <= 1e-9 * max(1, abs(f)):
                return True
    except Exception:
        pass
    return False


def program_layer(gen, schema):
    """P1 conservative program: schema filter + strip explicit-default fills.

    Proven safe in runs/BENCH_ACTION_SURVEY_V1/PROGRAM_BASELINE.json (the enum
    lexical repair was dropped: it slightly hurt).
    """
    out = {}
    for f, v in (gen or {}).items():
        spec = schema.get(f)
        if spec is None:
            continue
        if isinstance(spec, dict) and "default" in spec and str(v) == str(spec["default"]):
            continue
        out[f] = v
    return out


def parse_output(text):
    """First balanced JSON object in the text (the program layer's job:
    the model may ramble after a correct call; we keep the first call)."""
    text = text or ""
    try:
        v = json.loads(text.strip())
        return v if isinstance(v, dict) else None
    except Exception:
        pass
    depth, start, in_str, escape = 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth:
                depth -= 1
                if depth == 0 and start is not None:
                    try:
                        v = json.loads(text[start:i + 1])
                        if isinstance(v, dict):
                            return v
                    except Exception:
                        start = None
    return None


def score_semantic(gen, gold, schema):
    """Primary metric: exact values; explicit default == omitted, both directions."""
    for f, v in gold.items():
        spec = schema.get(f, {})
        default = spec.get("default") if isinstance(spec, dict) else None
        if f in gen:
            if _norm(gen[f]) != _norm(v):
                return False
        elif default is not None and _norm(default) == _norm(v):
            continue
        else:
            return False
    for f, v in gen.items():
        if f in gold:
            continue
        spec = schema.get(f, {})
        default = spec.get("default") if isinstance(spec, dict) else None
        if default is None or _norm(default) != _norm(v):
            return False
    return True


def score_strict(gen, gold):
    if set(gen or {}) != set(gold):
        return False
    return all(_norm(gen[f]) == _norm(v) for f, v in gold.items())


def evaluate(text, gold, schema):
    """Full evaluation of one generated answer: program layer + dual scoring."""
    raw = parse_output(text)
    valid = raw is not None
    gen = raw or {}
    processed = program_layer(gen, schema)
    return dict(
        valid=valid,
        semantic=score_semantic(processed, gold, schema),
        strict=score_strict(processed, gold),
        semantic_raw=score_semantic(gen, gold, schema),
    )
