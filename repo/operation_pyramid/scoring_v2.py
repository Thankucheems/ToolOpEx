
"""Cycle-3 scoring v2（2026-12-10 采用；v1 `scoring.py` 原样冻结，历史分数不回写）。

主判据 v2：JSON 值等价 + 显式默认值豁免（双向）。
  - JSON 值等价：**数值按值比较**（30 ≡ 30.0 ≡ 3e1，含数组/对象内部）——JSON 不区分整数/浮点，
    任何消费方得到的值相同；其余沿用 v1 规范化行为（数值形字符串 ≡ 数值，'true' ≡ True）。
  - 程序层判"显式默认值"与语义评分使用同一比较函数，修复 v1 的不可赢题——v1 的 program_layer 用
    str() 相等剥除默认值、score_semantic 却用 JSON 规范化比较，gold='True'(str) 遇 schema 默认值
    True(bool) 时任何输出都被判错（DEV 18 题）。
  - `semantic_strictnum`：数值按字面比较的变体（30 ≠ 30.0），仅作透明度对照。

v2.1（2026-12-12）："声明的默认值"扩到 description 文本：schema 没有 default 键、但 description 写了
"Defaults to 0.05" / "default is 8.854e-12" / 'Defaults to "static"' / '"copper" (default)' 的字段，
其显式填充同样 ≡ 省略（双向）。evaluate / program_layer / score_semantic 的 desc_defaults=True 为 v2.1，
False 逐题复现 v2。与 default 键规则一样，不看请求文本。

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


VERSION = "v2.1"

# description 文本里声明的默认值（schema 可以没有 default 键）。识别两种写法：
#   default(s) [value] (is|to|of|=|:|set to) <数值 | true/false | 引号字符串>
#   "<值>" (default)
# 不识别：defaults to none（无显式值）、不带引号的裸词。DEV+TRAIN 的 17 个缺口字段里 15 个属第一种、2 个属第二种。
_DESC_DEFAULT = re.compile(
    r"\bdefault(?:s)?\b(?:\s+value)?\s*(?:is|to|of|=|:|set\s+to)\s*"
    r"(?P<v>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?|true|false|\"[^\"\n]{1,80}\"|'[^'\n]{1,80}'|`[^`\n]{1,80}`)"
    r"|(?P<w>[\"'`])(?P<s>[^\"'`\n]{1,80})(?P=w)\s*\(\s*default\s*\)", re.I)


def desc_defaults(spec):
    """description 里声明的默认值列表（数值→float，true/false→bool，引号内→str）。"""
    d = spec.get("description") if isinstance(spec, dict) else None
    if not isinstance(d, str) or "default" not in d.lower():
        return []
    out = []
    for m in _DESC_DEFAULT.finditer(d):
        if m.group("w"):
            out.append(m.group("s"))
            continue
        v = m.group("v")
        if v[0] in "\"'`":
            out.append(v[1:-1])
        elif v.lower() == "true":
            out.append(True)
        elif v.lower() == "false":
            out.append(False)
        else:
            out.append(float(v))
    return out


def declared_defaults(spec, desc=True):
    """字段声明的全部默认值：schema 的 default 键（沿用 v2：null 不算）+ description 声明（v2.1）。"""
    if not isinstance(spec, dict):
        return []
    out = [spec["default"]] if "default" in spec and spec["default"] is not None else []
    return (out + desc_defaults(spec)) if desc else out


def _is_default(value, spec, eq, desc):
    return any(eq(value, d) for d in declared_defaults(spec, desc))


def program_layer(gen, schema, eq=value_eq, desc_defaults=True):
    """Schema filter + strip explicit-default fills, using the scorer's own comparison.

    desc_defaults=True（v2.1）时，等于 description 声明的默认值的显式填充同样剥除；False 复现 v2。"""
    out = {}
    for f, v in (gen or {}).items():
        spec = schema.get(f)
        if spec is None:
            continue
        if _is_default(v, spec, eq, desc_defaults):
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


def score_semantic(gen, gold, schema, eq=value_eq, desc_defaults=True):
    """Exact values under `eq`; explicit default == omitted, both directions."""
    gen = gen or {}
    for f, v in gold.items():
        spec = schema.get(f, {})
        if f in gen:
            if not eq(gen[f], v):
                return False
        elif not _is_default(v, spec, eq, desc_defaults):
            return False
    for f, v in gen.items():
        if f in gold:
            continue
        if not _is_default(v, schema.get(f, {}), eq, desc_defaults):
            return False
    return True


def score_strict(gen, gold, eq=value_eq):
    if set(gen or {}) != set(gold):
        return False
    return all(eq(gen[f], v) for f, v in gold.items())


def evaluate(text, gold, schema, desc_defaults=True):
    """Full evaluation: primary (P1-consistent, JSON value equality, declared-default exemption) + convention ladder.

    desc_defaults=True 为 v2.1 主判据（2026-12-12 起）；False 逐题复现 v2（2026-12-10）。"""
    raw = parse_output(text)
    valid = raw is not None
    gen = raw or {}
    processed = program_layer(gen, schema, desc_defaults=desc_defaults)
    return dict(
        valid=valid,
        semantic=score_semantic(processed, gold, schema, desc_defaults=desc_defaults),
        strict=score_strict(processed, gold),
        semantic_strictnum=score_semantic(program_layer(gen, schema, strictnum_eq, desc_defaults), gold, schema,
                                          strictnum_eq, desc_defaults),
        semantic_raw=score_semantic(gen, gold, schema, desc_defaults=desc_defaults),
        semantic_conv_l1=score_semantic(gen, gold, schema, lambda a, b: conv_eq(a, b, 1), desc_defaults),
        semantic_conv_l2=score_semantic(gen, gold, schema, lambda a, b: conv_eq(a, b, 2), desc_defaults),
        semantic_conv=score_semantic(gen, gold, schema, lambda a, b: conv_eq(a, b, 3), desc_defaults),
        semantic_conv_l4=score_semantic(gen, gold, schema, lambda a, b: conv_eq(a, b, 4), desc_defaults),
    )
