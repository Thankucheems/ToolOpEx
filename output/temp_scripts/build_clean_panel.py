"""D2：干净评估面板构建器（通用规则，只读 请求/schema/金标，不读任何模型输出）。

"干净"的操作定义：金标的每个叶值都可由 请求+schema 得到，或按 schema 已声明（或数据内一致）的规则推出，
且不需要抽签式的未声明惯例（大小写、连接符、日期格式、布尔编码、外部文档里的 ID、族内自相矛盾的单位等）。

保留标签：
  copy              请求中原样出现（数值按值相等，容忍序数词/千分位/列表空白）
  schema_declared   等于 schema 默认值，或作为取值出现在描述里（引号内 / 独立词 / 参数名）
  numeric_derived   数值变换（单位换算、百分比、双数运算、序数转下标）
  date_derived      日期分量或重排，且输出格式在 schema 中声明（描述或默认值示例）
  serialization     已声明分隔符的拼接，或按已声明规则（URL 模式 / 编码 / 子串）的填入
  knowledge_declared 字段描述（或示例）声明了标准词表/取值格式，映射需世界知识——保留但打标
  bool_json         JSON 布尔 / None，或描述中已声明编码的布尔串（类型由 schema 声明）
排除标签（任一叶值命中即整题排除）：
  reference         字段描述指向外部来源（其他端点返回值 / README / 文档）
  expression        金标是算术表达式或代码串（如 '4 * 60'）
  case_convention   仅大小写不同且未声明大小写惯例
  format_convention 日期值可由请求得到，但输出格式未声明
  join_convention   各片段都在请求里，但连接符（_ - , |）未声明
  non_inferable     请求与 schema 中均无、也无声明规则可推（API 私有 ID、未声明的编码、任意缺省值、
                    与请求日期不符的时间戳、方向符号惯例、族内时而原样抄时而换算的单位等）

单位规则：请求数值带单位（'3 hours' / '5%'）时，若字段描述未声明单位——
  族内同一字段既有"原样抄"又有"换算"（如 bacterial_growth.time）→ 判为抽签，整字段排除；
  族内一致 → 可学习的先验，保留并打 unit_undeclared 标；声明了同单位却换算 → 金标与声明矛盾，排除。

用法：python build_clean_panel.py [--audit] [--panel=DEV|TEST]   （--audit 打印逐标签抽样，不写文件）
"""
import collections
import datetime
import hashlib
import json
import random
import re
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
from operation_pyramid import items as ITEMS
from operation_pyramid.taxonomy import query_numbers, query_dates, MONTHS, RATIOS, date_value

DATA = ROOT + "/data/CYCLE3_DATA"
EXCLUDE = {"reference", "expression", "case_convention", "format_convention", "join_convention",
           "non_inferable"}

REFERENCE = re.compile(r"refer to|returned by|obtained from|from the endpoint|see the|readme|documentation|"
                       r"\bdocs\b|previous (call|response|step)|as returned|auto-complete|/api/|/v\d", re.I)
EXPRESSION = re.compile(r"\d\s*[\*\/\+]\s*\d|\w+\(|^\[.*\]$|\]\s*\*")
CASE_DECLARED = re.compile(r"lower|upper|case[- ]insensitiv|capitali[sz]e", re.I)
KNOWLEDGE = re.compile(r"\bISO\b|IANA|IATA|ICAO|SWIFT|BCP|\bRFC\b|country code|language code|currency code|"
                       r"locale|ticker|abbreviat|\bcode\b|two-letter|three-letter|alpha-2|alpha-3|"
                       r"stock symbol|\bticker\b", re.I)
SEP_WORDS = {",": "comma", "|": "pipe", "_": "underscore", "-": "hyphen", ";": "semicolon", "/": "slash"}
SEPARATOR_ONLY = re.compile(r"^(?=.*[%&=+;:@\-./_|,~\s])[%&=+;:@\-./_|,~\s0-9A-Fa-f]{1,8}$")
URL_ENCODED = re.compile(r"url.encoded|percent.encoded", re.I)
BOOL_DESC = re.compile(r"include|whether|enable|if true|set to|flag|indicator|switch|turn on|turn off", re.I)
BOOLISH = {"true", "false", "1", "0", "yes", "no"}
_TRUE, _FALSE = {"true", "1", "yes"}, {"false", "0", "no"}
_SUFFIX = {"s", "es", "ed", "ing", "er", "ers"}
AFFIRM = re.compile(r"\b(include|including|with|yes|enable|enabled|true|add|show|full|detailed|complete|verbose|"
                    r"extended|also|display|return|provide|json|svg|fragment|formatted|only)\b", re.I)
NEGATE = re.compile(r"\b(without|no|not|exclude|excluding|omit|omitting|skip|disable|disabled|false|off|hide|"
                    r"never|unformatted|plain|neither|nor|non|only|simple|basic)\b|n't", re.I)
SUBSTRING_RULE = re.compile(r"(first|last|initial|prefix|suffix)\s+(\w+\s+)?(characters|chars|letters|digits)", re.I)
TRIVIAL = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30, 50, 60, 100, 200, 500, 1000}
UNIT_OF = {60: r"minute|min\b", 3600: r"second|sec\b", 86400: r"day", 24: r"hour|day", 7: r"week|day",
           12: r"month|year|dozen", 100: r"percent|%|century", 1000: r"thousand|\bk\b|gram|met|lit|byte|mile"}
_UNIT_FAM = [   # (族名, 请求中紧跟数值的单位词, 字段描述中的声明词)
    ("minute", r"minutes?|mins?\b", r"minutes?|\bmins?\b"),
    ("hour", r"hours?|hrs?\b", r"hours?|\bhrs?\b"),
    ("day", r"days?\b", r"days?\b"),
    ("week", r"weeks?\b", r"weeks?\b"),
    ("month", r"months?\b", r"months?\b"),
    ("year", r"years?|yrs?\b", r"years?|\byrs?\b"),
    ("second", r"seconds?|secs?\b", r"seconds?|\bsecs?\b"),
    ("km", r"km\b|kilomet\w*", r"\bkm\b|kilomet\w*"),
    ("mile", r"miles?\b", r"miles?\b"),
    ("meter", r"meters?|metres?\b", r"meters?|metres?\b"),
    ("kg", r"kgs?\b|kilograms?", r"\bkgs?\b|kilograms?"),
    ("pound", r"pounds?|lbs?\b", r"pounds?|\blbs?\b"),
    ("gram", r"grams?\b", r"grams?\b"),
    ("liter", r"lit[re]s?\b", r"lit[re]s?\b"),
    ("coulomb", r"coulombs?\b", r"coulombs?\b"),
    ("temp", r"celsius|fahrenheit|°\s*[cf]\b", r"celsius|fahrenheit|°\s*[cf]\b"),
    ("percent", r"%|percent\w*", r"percent\w*|%|decimal|fraction|ratio"),
]
_DECL_RE = {f: d for f, _, d in _UNIT_FAM}
_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
          "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
         "ninety": 90}
_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
        "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12}
_WORD_RE = re.compile(r"\b((?:%s)(?:[-\s](?:%s))?|(?:%s))\b" % ("|".join(_TENS), "|".join(_UNITS), "|".join(_UNITS)),
                      re.I)
_HUND_RE = re.compile(r"\b(%s)[-\s]hundred(?:[-\s](?:and[-\s])?((?:%s)(?:[-\s](?:%s))?))?\b"
                      % ("|".join(_UNITS), "|".join(_TENS), "|".join(_UNITS)), re.I)
_NUMSEQ = re.compile(r"[\[(]\s*-?\d[\d,\.]*\s*(?:,\s*-?\d[\d,\.]*\s*)*[\])]")
_SCI = re.compile(r"-?\d+(?:\.\d+)?[eE][+-]?\d+")
_QUOTED = (re.compile(r"(?<!\w)'([^'\n]{1,80})'(?!\w)"), re.compile(r'"([^"\n]{1,80})"'),
           re.compile(r"`([^`\n]{1,80})`"), re.compile(r"[“‘]([^”’\n]{1,80})[”’]"))
UNIT_MODE = {}        # (family_id, field) -> Counter{raw / converted}，由 scan_unit_modes 预扫填充


def word_numbers(q):
    out = []
    for m in _WORD_RE.finditer(q):
        parts = re.split(r"[-\s]", m.group(1).lower())
        out.append(float(_TENS[parts[0]] + _UNITS[parts[1]] if len(parts) == 2
                         else (_TENS if parts[0] in _TENS else _UNITS)[parts[0]]))
    for m in _HUND_RE.finditer(q):
        v = _UNITS[m.group(1).lower()] * 100
        if m.group(2):
            parts = re.split(r"[-\s]", m.group(2).lower())
            v += (_TENS[parts[0]] + _UNITS[parts[1]] if len(parts) == 2
                  else (_TENS if parts[0] in _TENS else _UNITS)[parts[0]])
        out.append(float(v))
    for w, v in _ORD.items():
        if re.search(r"\b" + w + r"\b", q, re.I):
            out.append(float(v))
    for w, v in (("dozen", 12.0), ("half", 0.5), ("quarter", 0.25), ("twice", 2.0), ("double", 2.0)):
        if re.search(r"\b" + w + r"\b", q, re.I):
            out.append(v)
    return out


def month_numbers(q):
    out = set()
    for name, num in MONTHS.items():
        if name == "may":
            if re.search(r"\b\d{1,2}(?:st|nd|rd|th)?\s+may\b|\bmay\s+\d{1,2}\b|\bof may\b|\bmay,?\s+\d{4}\b", q, re.I):
                out.add(float(num))
        elif re.search(r"\b" + name + r"\b", q, re.I):
            out.add(float(num))
    return out


def unit_numbers(q):
    """请求数 → {族名: 匹配到的单位原文}（'3 hours' / '5%' / 'two weeks' / '1-hour'）。"""
    out = {}
    for fam, ure, _ in _UNIT_FAM:
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*[-\s]\s*(%s)" % ure, q, re.I):
            out.setdefault(float(m.group(1)), {})[fam] = m.group(2).lower()
    words = "|".join(_UNITS)
    for m in re.finditer(r"\b(%s)[-\s]+(hours?|days?|weeks?|months?|years?|minutes?)\b" % words, q, re.I):
        fam = m.group(2).lower().rstrip("s")
        out.setdefault(float(_UNITS[m.group(1).lower()]), {})[fam] = m.group(2).lower()
    return out


def closure(qnums):
    """可由请求数值经双数运算得到的数（与冻结 taxonomy 的 computed_pair 同族，略补全百分比）。"""
    pair = []
    for i, a in enumerate(qnums):
        for b in qnums[i:]:
            pair += [a + b, a - b, b - a, a * b, a * b / 100]
            if b:
                pair.append(a / b)
    return pair


def single_sources(v, ctx):
    """能经单数变换（单位换算 / 百分比）得到 v 的请求数。"""
    out = []
    for x in ctx.qnums:
        if x == 0:
            continue
        if any(near(v, x * r) or near(v, x / r) for r in RATIOS) or near(v, x * 100) or near(v, x / 100):
            out.append(x)
    return out


def near(a, b):
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def collapse(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def whole_in(s, text):
    if not s:
        return False
    return re.search(r"(?<![A-Za-z0-9_])" + re.escape(s) + r"(?![A-Za-z0-9_])", text) is not None


def literal_in(s, text):
    """忽略空白的整段包含（列表字面量、电话号等）。"""
    if len(s) < 3:
        return False
    s2, t2 = re.sub(r"\s+", "", s), re.sub(r"\s+", "", text)
    return re.search(r"(?<![A-Za-z0-9_])" + re.escape(s2) + r"(?![A-Za-z0-9_])", t2) is not None


def to_num(s):
    try:
        return float(str(s).strip().replace(",", "").replace("$", ""))
    except ValueError:
        return None


class Decl(list):
    """描述引号内的取值 + 默认值；.dflt 为默认值字符串（无则为 None）。"""
    dflt = None


def declared_strings(spec):
    out = Decl()
    d = collapse(spec.get("description", "")) if isinstance(spec, dict) else ""
    for pat in _QUOTED:
        out += [m.group(1).strip() for m in pat.finditer(d)]
    if isinstance(spec, dict) and "default" in spec and spec["default"] not in ("", None):
        out.dflt = collapse(spec["default"])
        out.append(out.dflt)
    out[:] = [x for x in out if x]
    return out


def desc_tokens(spec):
    d = str(spec.get("description", "")) if isinstance(spec, dict) else ""
    return set(re.findall(r"(?<![A-Za-z0-9_\-])[A-Za-z0-9_\-\./]{3,}(?![A-Za-z0-9_\-])", d))


def date_any(s):
    """日期串 -> (y, m, d)；支持 ISO、紧排、M/D/YYYY、D-M-YYYY、带时间的 ISO。"""
    dv = date_value(s)
    if dv:
        return dv
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})[T ]00:00:00Z?", s.strip(), re.I)
    if m:
        return tuple(int(x) for x in m.groups())
    m = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", s.strip())
    if m:
        return (int(m.group(3)), int(m.group(1)), int(m.group(2)))
    return None


def fmt_sig(s):
    return re.sub(r"\d", "9", s)


def shape(s):
    return re.sub(r"[A-Z]+", "A", re.sub(r"[a-z]+", "a", re.sub(r"\d+", "9", s)))


def epoch_matches(sx, qdates):
    """UNIX 时间戳是否落在请求中某个日期的 ±1.5 天内（容忍时区偏移）。"""
    try:
        t = int(sx)
    except ValueError:
        return False
    utc = datetime.timezone.utc
    for (y, m, d) in qdates:
        try:
            base = datetime.datetime(y, m, d, tzinfo=utc).timestamp()
        except ValueError:
            continue
        if -90000 <= t - base <= 176400:
            return True
    return False


class Ctx:
    def __init__(self, row):
        self.q = collapse(row["query"])
        sci = [float(m.group()) for m in _SCI.finditer(self.q)]
        q_plain = _SCI.sub(" ", self.q)
        self.qnums = query_numbers(q_plain) + word_numbers(q_plain) + sci
        self.qords = [float(m.group(1)) for m in re.finditer(r"(\d{1,4})\s*(?:st|nd|rd|th)\b", q_plain, re.I)]
        self.qords += [float(v) for w, v in _ORD.items() if re.search(r"\b" + w + r"\b", q_plain, re.I)]
        self.qdates = query_dates(self.q)
        self.months = month_numbers(self.q)
        self.numseqs = [[float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", m.group())]
                        for m in _NUMSEQ.finditer(self.q)]
        self.pair = closure(self.qnums)
        self.ws_dirs = [float(m.group(1)) for m in re.finditer(r"(\d+(?:\.\d+)?)\s*°?\s*[WS]\b", self.q)]
        self.units = unit_numbers(self.q)
        self.param_names = set(row["tool"]["parameters"].keys())


def unit_mode(v, ctx):
    """数值相对带单位请求数的形态：原样抄 / 单数换算 / 无关（等于某个无单位请求数时视为无关）。"""
    if any(near(v, x) for x in ctx.qnums):
        return "raw" if any(near(v, x) and ctx.units.get(x) for x in ctx.qnums) else None
    if any(ctx.units.get(x) for x in single_sources(v, ctx)):
        return "converted"
    return None


def scan_unit_modes(rows):
    UNIT_MODE.clear()
    for r in rows:
        ctx = Ctx(r)
        for f, v in r["arguments"].items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                m = unit_mode(float(v), ctx)
                if m:
                    UNIT_MODE.setdefault((r["family_id"], f), collections.Counter())[m] += 1


def unit_declared(desc, fams, texts, decl):
    """字段是否声明了单位/表示形式：单位词表、请求里的同一单位原文、或数值型默认值（示出了表示形式）。"""
    if re.search(r"\bunits?\b", desc, re.I) or any(re.search(_DECL_RE[u], desc, re.I) for u in fams):
        return True
    if any(len(t) >= 3 and t.rstrip("s") in desc.lower() for t in texts):
        return True
    return decl.dflt is not None and to_num(decl.dflt) is not None


def unit_inconsistent(key):
    c = UNIT_MODE.get(key)
    if not c:
        return False
    lo, hi = sorted((c.get("raw", 0), c.get("converted", 0)))
    return lo >= 1 and (hi <= 3 or lo >= 2)


def label_number(v, decl, ctx, desc="", key=None):
    if any(near(abs(v), x) for x in ctx.ws_dirs):     # 请求用 W/S 表示方向：符号惯例未声明，金标可能不一致
        return "non_inferable", "direction_sign"
    if v == int(v) and re.fullmatch(r"\d{9,11}", str(int(v))) and re.search(r"unix|timestamp|epoch", desc, re.I):
        return ("date_derived", "unix_declared") if epoch_matches(str(int(v)), ctx.qdates) \
            else ("non_inferable", "epoch_mismatch")
    for d in decl:
        dn = to_num(d)
        if dn is not None and near(v, dn):
            return "schema_declared", "default"
    srcs = [x for x in ctx.qnums if near(v, x)]
    if srcs or any(near(v, u) for seq in ctx.numseqs for u in seq):
        us = [ctx.units.get(x, {}) for x in srcs if ctx.units.get(x)]
        if us:
            fams = {f for u in us for f in u}
            texts = {t for u in us for t in u.values()}
            if not unit_declared(desc, fams, texts, decl):
                if unit_inconsistent(key):
                    return "non_inferable", "unit_inconsistent"
                return "copy", "unit_undeclared"
        return "copy", ""
    lit = str(int(v)) if v == int(v) else str(v)
    if re.search(r"(maximum|max|minimum|min|default[s]?(?: to| is)?|up to|at least|limit of)\s*:?\s*" + re.escape(lit)
                 + r"(?![\d.])", desc, re.I):
        return "schema_declared", "desc_number"
    if v in ctx.months:
        return "date_derived", "month_name"
    if any(near(v, o - 1) for o in ctx.qords):                   # 1-based 序数 → 0-based 下标
        return "numeric_derived", "index"
    singles = single_sources(v, ctx)
    if singles:
        us = [ctx.units.get(x, {}) for x in singles if ctx.units.get(x)]
        sub = ""
        if us:
            fams = {f for u in us for f in u}
            texts = {t for u in us for t in u.values()}
            if not unit_declared(desc, fams, texts, decl):
                if unit_inconsistent(key):
                    return "non_inferable", "unit_inconsistent"
                sub = "unit_undeclared"
            else:
                for u in fams:                                   # 声明了同单位却做了换算：金标与声明矛盾
                    if u == "percent":
                        if re.search(r"percent|%", desc) and not re.search(r"decimal|fraction", desc):
                            return "non_inferable", "unit_mismatch"
                    elif re.search(_DECL_RE[u], desc, re.I):
                        return "non_inferable", "unit_mismatch"
        if v not in TRIVIAL:
            return "numeric_derived", sub
        for x in singles:                                         # 常见缺省值：只认带单位词的换算
            if near(v, x / 100) and "%" in ctx.q:
                return "numeric_derived", sub or "unit"
            if x != v and any(re.search(UNIT_OF[r], ctx.q, re.I) for r in UNIT_OF
                              if near(v, x * r) or near(v, x / r)):
                return "numeric_derived", sub or "unit"
    if v in TRIVIAL:
        return "non_inferable", "common_default"
    if any(near(v, x) for x in ctx.pair):
        return "numeric_derived", ""
    return "non_inferable", "number_absent"


def date_format_declared(sx, desc, decl):
    """输出日期格式是否在 schema 中声明：同格式的示例值，或描述中与金标格式一致的格式说明。"""
    sig = fmt_sig(sx)
    if any(fmt_sig(d) == sig for d in decl if date_any(d) and re.search(r"\d", d)):
        return True
    low = desc.lower()
    if sig == "9999-99-99" and re.search(r"yyyy[-_ ]?mm[-_ ]?dd|iso.?8601|date time", low):
        return True
    if sig == "99/99/9999" and re.search(r"mm/dd|dd/mm", low):
        return True
    if sig == "99999999" and re.search(r"yyyymmdd", low):
        return True
    if re.fullmatch(r"\d{9,11}", sx) and re.search(r"unix|timestamp|epoch", low):
        return True
    if sig == "9999" and re.search(r"\byear\b", low):
        return True
    return False


def label_boolish(truthy, sx, decl, ctx):
    if any(sx == d for d in decl):
        return "schema_declared", "default" if sx == decl.dflt else "quoted"
    if any(d.casefold() in BOOLISH for d in decl):     # 描述/默认值声明了编码（如 'True'）
        return cue_check(truthy, "string_declared_encoding", ctx)
    return "non_inferable", "bool_encoding"


def label_bool(x, decl, ctx):
    for d in decl:
        if d.casefold() in BOOLISH and (d.casefold() in _TRUE) == x:
            return "schema_declared", "default" if d == decl.dflt else "quoted"
    return cue_check(x, "", ctx)


def label_string(sx, desc, decl, ctx, key=None):
    q = ctx.q
    if decl.dflt is not None and sx == decl.dflt:
        return "schema_declared", "default"
    if REFERENCE.search(desc):                        # 合法取值来自外部文档：即使恰好是请求原词也不算可推
        return "reference", ""
    if whole_in(sx, q):
        return "copy", ""
    if literal_in(sx, q):
        return "copy", "literal"
    for d in decl:
        if sx == d:
            return "schema_declared", "quoted"
    dv = date_any(sx)
    if dv and dv in ctx.qdates:
        return ("date_derived" if date_format_declared(sx, desc, decl) else "format_convention"), ""
    if re.fullmatch(r"\d{9,11}", sx) and re.search(r"unix|timestamp|epoch", desc, re.I):
        return ("date_derived", "unix_declared") if epoch_matches(sx, ctx.qdates) \
            else ("non_inferable", "epoch_mismatch")
    n = to_num(sx) if re.fullmatch(r"[\d,\.\$ ]+", sx) else None   # 数值串
    if n is not None:
        if sx.casefold() not in ("1", "0") or not BOOL_DESC.search(desc):
            return label_number(n, decl, ctx, desc, key)
    if sx.casefold() in BOOLISH:                       # 布尔编码串
        return label_boolish(sx.casefold() in _TRUE, sx, decl, ctx)
    for t in desc_tokens({"description": desc}):
        if sx == t:
            return "schema_declared", "token"
    if sx in ctx.param_names:
        return "schema_declared", "param_name"
    if SUBSTRING_RULE.search(desc) and len(sx) >= 3:   # 描述声明的子串规则（如 "first three characters"）
        for tok in re.findall(r"[A-Za-z0-9_]+", q):
            if len(tok) > len(sx) and (tok.startswith(sx) or tok.endswith(sx)):
                return "serialization", "substring"
    if EXPRESSION.search(sx):
        return "expression", ""
    for d in decl:                                     # 已声明前缀模式（URL / 路径）
        pref = 0
        while pref < min(len(sx), len(d)) and sx[pref] == d[pref]:
            pref += 1
        if pref >= 8 and re.search(r"[/\.=:]", sx[:pref]) and len(sx) > pref:
            rest, rest_d = sx[pref:], d[pref:]
            parts = [p for p in re.split(r"[_\-]+", rest) if p]
            if all(whole_in(p, q) for p in parts) and (len(parts) == 1 or re.search(r"[_\-]", rest_d)):
                return "serialization", "url_pattern"
    if URL_ENCODED.search(desc):                       # 声明的 URL 编码规则（空格 → %20 / +）
        for m in re.finditer(r"['\"“]([^'\"”]{3,80})['\"”]", q):
            phrase = m.group(1).strip()
            if sx in (phrase.replace(" ", "%20"), phrase.replace(" ", "+"), phrase.replace(" ", "%20").lower()):
                return "serialization", "url_encoded"
    seps = dict(SEP_WORDS)
    custom = {d for d in decl if SEPARATOR_ONLY.match(d)}   # 描述里作为取值声明的分隔符（如 '%20'）
    seps.update({d: "custom" for d in custom})
    for sep, word in seps.items():                     # 片段拼接
        parts = [p for p in sx.split(sep) if p]
        if len(parts) >= 2 and all(whole_in(p, q) for p in parts):
            declared = sep in custom or any(re.search(r"\w" + re.escape(sep) + r"\w", d) for d in decl) \
                or re.search(word + r"[ -]separated|separated by (a )?" + word + r"\b|use (a )?(an )?" + word
                             + r" to separate", desc, re.I)
            return ("serialization" if declared else "join_convention"), "sep_" + word
    ex_code = any(re.search(r"[A-Z\d]", d) and shape(d) == shape(sx) for d in decl) \
        or (re.fullmatch(r"[a-z]{2}", sx) is not None and any(re.fullmatch(r"[a-z]{2}", d) for d in decl))
    if KNOWLEDGE.search(desc) or ex_code:
        return "knowledge_declared", ""
    if any(re.fullmatch(r"[a-z][a-z ]{2,}", d) for d in decl) and re.fullmatch(r"[a-z][a-z ]{1,}", sx):
        toks = re.findall(r"[A-Za-z]+", q)              # 描述示例为小写普通词：仅差词形（如复数）的取值
        if all(any(t == p or (len(p) >= 3 and t.startswith(p) and t[len(p):] in _SUFFIX) for t in toks)
               for p in sx.split()):
            return "knowledge_declared", "word_form"
    if whole_in(sx.casefold(), q.casefold()):
        return ("copy", "case_declared") if CASE_DECLARED.search(desc) else ("case_convention", "")
    if sx.casefold() in {d.casefold() for d in decl}:
        return "case_convention", "declared_other_case"
    return "non_inferable", "string_absent"


def cue_check(truthy, sub, ctx):
    """请求是否含与取值方向一致的线索（开关类字段的取值须由请求决定）。"""
    ok = (AFFIRM if truthy else NEGATE).search(ctx.q)
    return ("bool_json", sub) if ok else ("non_inferable", "toggle_unmentioned")


def label_leaf(x, spec, ctx, key=None):
    decl = declared_strings(spec)
    if isinstance(x, bool):
        return label_bool(x, decl, ctx)
    if x is None:
        return ("bool_json", "") if re.search(r"\bnull\b|\bnone\b", ctx.q, re.I) \
            else ("non_inferable", "null_value")
    desc = collapse(spec.get("description", "")) if isinstance(spec, dict) else ""
    if isinstance(x, (int, float)):
        return label_number(float(x), decl, ctx, desc, key)
    return label_string(collapse(x), desc, decl, ctx, key)


def leaves(v):
    if isinstance(v, dict):
        return [x for vv in v.values() for x in leaves(vv)]
    if isinstance(v, list):
        return [x for vv in v for x in leaves(vv)]
    return [v]


def judge(row):
    params = row["tool"]["parameters"]
    ctx = Ctx(row)
    labels = collections.Counter()
    subs = collections.Counter()
    per_field = {}
    for f, v in row["arguments"].items():
        spec = params.get(f, {})
        if not isinstance(spec, dict):
            continue
        fl = []
        for x in leaves(v):
            lab, sub = label_leaf(x, spec, ctx, (row["family_id"], f))
            labels[lab] += 1
            if sub:
                subs[lab + "|" + sub] += 1
            fl.append(lab + ("|" + sub if sub else ""))
        per_field[f] = fl
    bad = sorted(labels.keys() & EXCLUDE)
    return dict(keep=not bad, reasons=bad, leaf_labels=dict(labels), subs=dict(subs),
                knowledge=bool(labels.get("knowledge_declared")),
                unit_undeclared=bool(subs.get("copy|unit_undeclared"))
                or bool(subs.get("numeric_derived|unit_undeclared")), fields=per_field)


def build(name, rows, out_rows_path, audit=False):
    scan_unit_modes(rows)
    manifest = collections.Counter()
    per_item = {}
    kept = []
    leafc = collections.Counter()
    subc = collections.Counter()
    for r in rows:
        j = judge(r)
        per_item[r["query_id"]] = j
        for k, n in j["leaf_labels"].items():
            leafc[k] += n
        for k, n in j["subs"].items():
            subc[k] += n
        if j["keep"]:
            kept.append(r)
            manifest["kept"] += 1
            manifest["kept_knowledge"] += int(j["knowledge"])
            manifest["kept_unit_undeclared"] += int(j["unit_undeclared"])
        else:
            manifest["excluded"] += 1
            if len(j["reasons"]) == 1:
                manifest["only_" + j["reasons"][0]] += 1
            else:
                manifest["excl_multi"] += 1
            for reason in j["reasons"]:                 # 非互斥：该题可能同时命中多个排除标签
                manifest["excl_" + reason] += 1
    if not audit:
        with open(out_rows_path, "w", encoding="utf-8") as out:
            for r in kept:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
    inconsistent = ["%s.%s" % k for k in UNIT_MODE if unit_inconsistent(k)]
    info = dict(panel=name, n_total=len(rows), n_kept=len(kept),
                families_total=len({r["family_id"] for r in rows}),
                families_kept=len({r["family_id"] for r in kept}), **dict(sorted(manifest.items())),
                leaf_labels=dict(leafc.most_common()), sub_reasons=dict(subc.most_common()),
                unit_inconsistent_fields=inconsistent)
    if not audit:
        info["sha256_rows"] = hashlib.sha256(open(out_rows_path, "rb").read()).hexdigest()
        info["builder_sha256"] = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
        info["rules"] = dict(exclude=sorted(EXCLUDE), reference=REFERENCE.pattern, expression=EXPRESSION.pattern,
                             knowledge=KNOWLEDGE.pattern, case_declared=CASE_DECLARED.pattern)
    return info, per_item, kept


def audit_samples(rows, per_item, k=8):
    rng = random.Random(20261210)
    buckets = collections.defaultdict(list)
    byid = {r["query_id"]: r for r in rows}
    for qid, j in per_item.items():
        r = byid[qid]
        for f, fl in j["fields"].items():
            for lab in fl:
                if len(buckets[lab]) < 400:
                    v = r["arguments"][f]
                    buckets[lab].append((r["family_id"][:20], f[:16], json.dumps(v, ensure_ascii=False)[:48],
                                         collapse(r["tool"]["parameters"][f].get("description", ""))[:86],
                                         r["query"][:104]))
    for key in sorted(buckets):
        print(f"\n[{key}] n={len(buckets[key])}")
        for fam, f, v, desc, q in rng.sample(buckets[key], min(k, len(buckets[key]))):
            print(f"   {fam:20s} {f:16s} {v:48s} | {desc}")
            print(f"   {'':20s} {'':16s} Q: {q}")


def main():
    audit = "--audit" in sys.argv
    only = [a.split("=")[1] for a in sys.argv if a.startswith("--panel=")]
    for name in only or ("DEV", "TEST"):
        rows = [json.loads(l) for l in open(f"{DATA}/{name}.jsonl", encoding="utf-8")]
        suffix = "_CLEAN" if name == "DEV" else "_CLEAN_SEALED"
        info, per_item, kept = build(name, rows, f"{DATA}/{name}{suffix}.jsonl", audit)
        print(name, json.dumps({k: v for k, v in info.items() if k != "sub_reasons"}, ensure_ascii=False))
        print("   sub_reasons:", json.dumps(info["sub_reasons"], ensure_ascii=False))
        if audit:
            audit_samples(rows, per_item)
            continue
        json.dump(info, open(f"{DATA}/{name}{suffix}_MANIFEST.json", "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        json.dump(per_item, open(f"{DATA}/{name}_JUDGMENT.json", "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
