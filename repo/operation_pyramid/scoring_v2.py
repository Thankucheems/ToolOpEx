
"""Cycle-3 scoring v2 (adopted 2026-12-10; v1 `scoring.py` stays frozen, history not rewritten).

主判据 v2：JSON 值等价 + 显式默认值豁免（双向）。
  - JSON 值等价：**数值按值比较**（30 ≡ 30.0 ≡ 3e1，含数组/对象内部）——JSON 不区分整数/浮点，
    任何消费方得到的值相同；其余沿用 v1 规范化行为（数值形字符串 ≡ 数值，'true' ≡ True）。
  - 程序层判"显式默认值"与语义评分使用同一比较函数，修复 v1 的不可赢题——v1 的 program_layer 用
    str() 相等剥除默认值、score_semantic 却用 JSON 规范化比较，gold='True'(str) 遇 schema 默认值
    True(bool) 时任何输出都被判错（DEV 18 题）。
  - `semantic_strictnum`：数值按字面比较的变体（30 ≠ 30.0），仅作透明度对照。

敏感性附注 conv（逐级叠加，仅作附注，不作主判据）：
  level 1 金标表达式字符串求值（'4 * 60' ≡ 240）
  level 2 布尔型等价（'1'/'true'/'True'/1/True）
  level 3 大小写不敏感
  level 4 字符串空白与首尾引号不敏感（'a, b' ≡ 'a,b'）
"""
import re

from . import scoring as _v1

parse_output = _v1.parse_output
_norm = _v1._norm
_EXPR = re.compile(r"^[\d\s\.\*\+\-\/\(\)]{1,40}$")
_TRUE = {1: 0, True: 0, "1": 0, "true": 0, "True": 0}
_FALSE = {0: 0, False: 0, "0": 0, "false": 0, "False": 0}


def value_eq(a, b):
    """JSON 值等价：数值按值比较，其余按 v1 规范化相等（递归）。

    沿用 v1 的规范化行为：数值形字符串与数值等价（'30' ≡ 30）、布尔与 'true'/'false' 等价；
    布尔不与 1/0 相等。
    """
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(value_eq(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(value_eq(x, y) for x, y in zip(a, b))
    return _norm(a) == _norm(b)


def strictnum_eq(a, b):
    return _norm(a) == _norm(b)


norm_eq = value_eq


def program_layer(gen, schema, eq=value_eq):
    """Schema filter + strip explicit-default fills, using the scorer's own comparison."""
    out = {}
    for f, v in (gen or {}).items():
        spec = schema.get(f)
        if spec is None:
            continue
        if isinstance(spec, dict) and "default" in spec and eq(v, spec["default"]):
            continue
        out[f] = v
    return out


def _num(x):
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        s = x.strip()
        try:
            return float(s)
        except ValueError:
            return None
    return None


def _expr_num(x):
    """金标表达式字符串（仅数字与四则/括号）的数值。"""
    if isinstance(x, str) and re.search(r"[\*\+\/]", x) and _EXPR.match(x.strip()):
        try:
            return float(eval(x.strip()))
        except Exception:
            return None
    return None


def _bcls(x):
    if not isinstance(x, (bool, int, str)):
        return None
    if x in _TRUE:
        return 1
    if x in _FALSE:
        return 0
    return None


def _loose(s):
    return re.sub(r"\s+", "", s).strip("'\"").casefold()


def conv_eq(a, b, level=3):
    """Surface-convention equivalence (sensitivity note only), cumulative by level."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(conv_eq(a[k], b[k], level) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(conv_eq(x, y, level) for x, y in zip(a, b))
    if value_eq(a, b):
        return True
    if level >= 1:
        ea, eb = _expr_num(a), _expr_num(b)
        if ea is not None or eb is not None:
            na, nb = (ea if ea is not None else _num(a)), (eb if eb is not None else _num(b))
            if na is not None and nb is not None and abs(na - nb) <= 1e-9 * max(1.0, abs(na)):
                return True
    if level >= 2:
        ca = _bcls(a)
        if ca is not None and ca == _bcls(b):
            return True
    if level >= 3 and isinstance(a, str) and isinstance(b, str) and a.casefold() == b.casefold():
        return True
    if level >= 4 and isinstance(a, str) and isinstance(b, str) and _loose(a) == _loose(b):
        return True
    return False


def score_semantic(gen, gold, schema, eq=value_eq):
    """Exact values under `eq`; explicit default == omitted, both directions."""
    gen = gen or {}
    for f, v in gold.items():
        spec = schema.get(f, {})
        default = spec.get("default") if isinstance(spec, dict) else None
        if f in gen:
            if not eq(gen[f], v):
                return False
        elif not (default is not None and eq(default, v)):
            return False
    for f, v in gen.items():
        if f in gold:
            continue
        spec = schema.get(f, {})
        default = spec.get("default") if isinstance(spec, dict) else None
        if default is None or not eq(default, v):
            return False
    return True


def score_strict(gen, gold, eq=value_eq):
    if set(gen or {}) != set(gold):
        return False
    return all(eq(gen[f], v) for f, v in gold.items())


def evaluate(text, gold, schema):
    """v2 full evaluation: primary (P1-consistent, JSON value equality) + convention ladder."""
    raw = parse_output(text)
    valid = raw is not None
    gen = raw or {}
    processed = program_layer(gen, schema)
    return dict(
        valid=valid,
        semantic=score_semantic(processed, gold, schema),
        strict=score_strict(processed, gold),
        semantic_strictnum=score_semantic(program_layer(gen, schema, strictnum_eq), gold, schema, strictnum_eq),
        semantic_raw=score_semantic(gen, gold, schema),
        semantic_conv_l1=score_semantic(gen, gold, schema, lambda a, b: conv_eq(a, b, 1)),
        semantic_conv_l2=score_semantic(gen, gold, schema, lambda a, b: conv_eq(a, b, 2)),
        semantic_conv=score_semantic(gen, gold, schema, lambda a, b: conv_eq(a, b, 3)),
        semantic_conv_l4=score_semantic(gen, gold, schema, lambda a, b: conv_eq(a, b, 4)),
    )
