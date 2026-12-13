"""操作类别的判定（D5 用来选靶子、给路由器打标签、给端到端读数分字段）。

细类规则与 output/temp_scripts/op_profile.py 相同：先取冻结标注器 taxonomy 的 v1 判定，v2 判成 transform /
infer_number / infer_symbol 的再按原规则的先后细分。只看金标值、字段说明和请求文本，是"标准答案属于哪种操作"，
所以只能用于训练标签、金标路由（诊断）和事后分字段统计，不能用于自主路由的输入。
构造数据（zztrain_ / zzprobe_ 工具）带 _op 与 _targets，按构造记录判定。
"视角"既可以是原始数据行（tool / arguments / query），也可以是冻结栈分词后的 item（schema_params / answer / request）。
"""
import json
import re

try:                                   # 服务器：包位于 TokMem_OP8_composable_20261110 之下
    from ..operation_pyramid import taxonomy as TX
except ImportError:                    # 本地：repo/ 直接在 sys.path 上
    from operation_pyramid import taxonomy as TX


def subtype(value, spec, query):
    qnums = TX.query_numbers(query)
    v1 = TX.classify(None, value, spec, query, qnums)
    v2 = TX.classify_v2(None, value, spec, query, qnums)
    if v1 in ("unit_convert", "computed_pair"):
        return v1
    if v2 == "transform":
        if isinstance(value, str):
            dv = TX.date_value(value)
            if dv and any(dv == x for x in TX.query_dates(query)):
                return "date_reformat"
        try:
            v = float(str(value).replace(",", ""))
        except Exception:
            return "transform_other"
        for x in qnums:
            if abs(v * 100 - x) <= 1e-9 * max(1, abs(x)):
                return "percent_to_decimal"            # 2% → 0.02
            if x != 0 and abs(v - x / 100.0) <= 1e-9 * max(1e-9, abs(v)):
                return "decimal_to_percent"            # 0.02 → 2
        parts = [p.strip() for p in str(value).strip().split(",") if p.strip()]
        if len(parts) >= 2:
            try:
                nums = [float(p.replace(",", "")) for p in parts]
                if all(any(abs(n - x) <= 1e-9 * max(1, abs(x)) for x in qnums) for n in nums):
                    return "num_list"
            except Exception:
                pass
        return "transform_other"
    if v2 == "infer_number":
        return "number_absent"
    if v2 == "infer_symbol":
        return "enum_choice" if v1 == "enum_choice" else "string_absent"
    return v1


def percent_unit(value, query):
    """unit_convert 命中的是不是 ×100 / ÷100 的百分数比例。"""
    try:
        x = float(str(value).replace(",", ""))
    except Exception:
        return False
    return any(q and any(abs(abs(x / q) - r) / r < 2e-3 for r in (100, 1 / 100)) for q in TX.query_numbers(query))


def _parts(view, field):
    """(金标值, 字段说明, 请求文本)，与 subtype 的参数顺序相同。view 是原始数据行或冻结栈的 item。"""
    params = view["tool"]["parameters"] if "tool" in view else view["schema_params"]
    value = view["arguments"][field] if "arguments" in view else json.loads(view["answer"])[field]
    return value, params[field], view.get("query", view.get("request"))


def gold_fields(view):
    """金标里在 schema 中的字段名，按金标答案里的出现顺序。"""
    names = list(view["arguments"]) if "arguments" in view else list(json.loads(view["answer"]))
    params = view["tool"]["parameters"] if "tool" in view else view["schema_params"]
    return [f for f in names if f in params]


def scalar_fields(view):
    """gold_fields 里取值为标量（数字 / 字符串 / 布尔 / null）的那些。"""
    out = []
    for f in gold_fields(view):
        value = _parts(view, f)[0]
        if value is None or isinstance(value, (int, float, str)):
            out.append(f)
    return out


def natural(view, field):
    """自然数据：该金标字段的操作细类。"""
    return subtype(*_parts(view, field))


def op_of(view, field):
    """该字段属于哪个候选操作；不属于任何候选返回 None。构造数据按 _op / _targets。"""
    if view.get("_op"):
        return view["_op"] if field in (view.get("_targets") or []) else None
    sub = natural(view, field)
    for op, rule in CANDIDATES.items():
        if rule(view, field, sub):
            return op
    return None


def _is_percent(view, field):
    value, _, query = _parts(view, field)
    return percent_unit(value, query) and ("%" in query or "percent" in query.lower())


def _as_written(view, field):
    """金标字符串是否原样（区分大小写、整词）出现在请求里。"""
    value, _, query = _parts(view, field)
    return isinstance(value, str) and re.search(r"(?<![A-Za-z0-9_])" + re.escape(value) + r"(?![A-Za-z0-9_])", query) is not None


# 候选操作 → 判定规则（看自然细类；百分数比例单独从 unit_convert 里拆出来）。
# 冻结标注器把"原样抄写的字符串"也叫 case_variant_copy，所以标识符规范化要再排除原样出现的那些。
# 前五个是设计稿 §五的候选；后三个只作统计，不参与选靶。
CANDIDATES = {
    "case_norm": lambda view, field, sub: sub == "case_variant_copy" and not _as_written(view, field),
    "pct_convert": lambda view, field, sub: sub in ("percent_to_decimal", "decimal_to_percent")
                                         or (sub == "unit_convert" and _is_percent(view, field)),
    "unit_convert": lambda view, field, sub: sub == "unit_convert" and not _is_percent(view, field),
    "arith_pair": lambda view, field, sub: sub == "computed_pair",
    "date_reformat": lambda view, field, sub: sub == "date_reformat",
    "partial_copy": lambda view, field, sub: sub == "partial_copy",
    "number_absent": lambda view, field, sub: sub == "number_absent",
    "string_absent": lambda view, field, sub: sub == "string_absent",
}


SELECTABLE = ("case_norm", "pct_convert", "unit_convert", "arith_pair", "date_reformat")   # 设计稿 §五的五个候选


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]
