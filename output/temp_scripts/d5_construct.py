"""D5 构造数据：五个候选操作上的合成工具（本地生成，无 GPU，带自检）。

候选操作 = 设计稿 §五列出的五个：标识符规范化（大小写、连字符）、百分数与小数互转、单位换算、两数四则与取百分比、日期重排。
每个操作一套题材表（stem：工具说明、字段名、量名词），题材在四个划分之间不重叠；请求句式也按划分分开
（训练 / 验证 / 选靶 / 测试各用一套写法；选靶与测试用同一套写法、不同的题材），所以测试考的是把操作迁移到
没见过的工具和写法上，不是背模板。

四格对照（来自早期协议 §3）：每道题除了要执行操作的目标字段，还带一个"形状相同的诱饵字段"——同类型的量、
同样出现在请求里，但要原样抄写（例如两个字段一个要小数、一个要百分数数值；一个日期要重排、另一个原样抄）。
外加普通对照字段（原样抄写的数字 / 字符串）和一个应省略的可选字段 note（请求没提）。

行格式与 DEV.jsonl 同构（现有 build_item / tokenize_item / scoring_v2 直接可用），另带：
  _op        操作 id（pct_convert / unit_convert / arith_pair / date_reformat / case_norm）
  _variant   细类（换算方向 / 因子、四则种类、日期格式、规范化种类）
  _targets   需要执行操作的字段（金标值不曾在请求里以原样出现）
  _controls  应原样抄写的字段（诱饵 + 普通对照；金标值都在请求里）
工具名前缀：训练 zztrain_、验证 zzval_、选靶 zzsel_、测试 zzprobe_；互不重叠，也不与任何真实家族相撞。
同一题材有若干"工具变体"（名字不同、字段顺序不同，说明相同）：变体不是新的工具类型，统计时按字段数算。

输出 data/OP17_MINIMAL/CONSTRUCT_{train,val,sel,test}.jsonl 与 CONSTRUCT_META.json。
自检（有问题即退出码 1）：金标文本按 v2.1 评分全对；目标字段的金标不曾在请求里原样出现；对照字段的金标都在请求里；
note 不在金标里；带四舍五入的金标不落在进位的歧义点上；百分数题里两个率"谁的数归谁"（只看请求原文与金标）。
用法：python output/temp_scripts/d5_construct.py [--show N]
"""
import collections
import datetime
import json
import os
import random
import re
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
from operation_pyramid import scoring_v2 as S2

OUT = ROOT + "/data/OP17_MINIMAL"
PREFIX = dict(train="zztrain", val="zzval", sel="zzsel", test="zzprobe")
SHORT = dict(pct_convert="pct", unit_convert="unit", arith_pair="arith", date_reformat="date", case_norm="case")
NOTE = ("note", "str", "Free-text note to attach to the record; include only if the user asks to add a note.")
SIZES = dict(train=(6, 8), val=(4, 3), sel=(8, 4), test=(6, 8))     # (每个工具变体的题数, 每个题材的工具变体数)
OPS = ("pct_convert", "unit_convert", "arith_pair", "date_reformat", "case_norm")
_NUM = re.compile(r"-?\d[\d,]*\.?\d*")
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December"]
MDAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def num(x, dec=2):
    """请求里数字的写法：保留 dec 位小数并去掉末尾的 0（2500.0 → 2500，12.50 → 12.5，1.275 → 1.275）。"""
    text = f"{float(x):.{dec}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def same(a, b):
    return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)), abs(float(b)))


def cap(s):
    return s[0].upper() + s[1:]


class Maker:
    """按划分收集题目。同 (操作, 题材, 变体号) 是一个工具：工具内字段顺序固定，变体之间顺序不同。"""

    def __init__(self, split, seed):
        self.split, self.rows, self.count = split, [], collections.Counter()
        self.rng, self.order = random.Random(seed), {}

    def add(self, op, stem, description, fields, query, gold, variant, targets, controls):
        per = SIZES[self.split][0]
        index = self.count[(op, stem)] // per + 1
        key = (op, stem, index)
        if key not in self.order:
            self.order[key] = self.rng.sample(fields, len(fields))
        self.count[(op, stem)] += 1
        name = f"{PREFIX[self.split]}_{SHORT[op]}_{stem}_{index}"
        fields = list(self.order[key]) + [NOTE]
        self.rows.append(dict(
            query_id=f"{PREFIX[self.split]}:{op}:{len(self.rows) + 1:04d}", family_id=name, query=query,
            tool=dict(name=name, description=description,
                      parameters={n: dict(type=t, description=d) for n, t, d in fields}),
            arguments={n: gold[n] for n, _, _ in fields if n in gold}, source="synthetic",
            split=f"CONSTRUCT_{self.split}", generator="d5_construct", _op=op, _variant=variant,
            _targets=targets, _controls=controls))


def ctx_value(rng, spec, avoid):
    """上下文字段（原样抄写的对照）的取值与它在请求里的说法。spec = (字段名, 类型, 说明, 说法模板, 下限, 上限, 小数位)。"""
    _, _, _, phrase, lo, hi, dec = spec
    v = None
    for _ in range(500):
        v = rng.randint(lo, hi) if dec == 0 else round(rng.uniform(lo, hi), dec)
        if not any(same(v, a) for a in avoid):
            break
    return v, phrase.format(num(v, dec))


# ---------------------------------------------------------------- 百分数 ↔ 小数
DEC_DESC = ["as a decimal between 0 and 1 (0.05 means 5%).", "as a decimal fraction (5% is 0.05).",
            "as a fraction of 1; enter 0.05 for 5%."]
PCT_DESC = ["expressed in percent (a rate of 0.05 should be entered as 5).", "as a percentage (5% is 5).",
            "in percent, not as a fraction (0.05 → 5)."]
# 题材, 工具说明, 量 1, 量 2, 小数字段, 百分数字段, 两个上下文字段
PCT_STEMS = {
    "train": [
        ("loan", "Estimates the monthly repayment of a fixed-rate loan.", "annual interest rate", "late payment rate",
         "interest_rate", "late_rate_percent",
         (("principal", "int", "Loan amount in US dollars.", "a loan of {} dollars", 1500, 90000, 0),
          ("term_years", "int", "Loan term in years.", "a term of {} years", 1, 30, 0))),
        ("growth", "Projects the future value of a deposit.", "expected yearly growth rate", "assumed inflation rate",
         "growth_rate", "inflation_percent",
         (("start_amount", "float", "Starting amount in dollars.", "a starting amount of {} dollars", 200, 20000, 2),
          ("years", "int", "Number of years to project.", "{} years ahead", 2, 25, 0))),
        ("tax", "Computes the income tax due on an income.", "income tax rate", "penalty rate",
         "tax_rate", "penalty_percent",
         (("income", "float", "Taxable income in dollars.", "an income of {} dollars", 8000, 200000, 2),
          ("dependants", "int", "Number of dependants.", "{} dependants", 0, 6, 0))),
        ("shop", "Applies two pricing adjustments to an order.", "discount rate", "handling fee rate",
         "discount_rate", "handling_percent",
         (("order_total", "float", "Order total in dollars.", "an order totalling {} dollars", 40, 5000, 2),
          ("items", "int", "Number of items in the order.", "{} items", 1, 40, 0))),
        ("invest", "Simulates the return of a portfolio.", "expected return rate", "management fee rate",
         "return_rate", "fee_percent",
         (("capital", "float", "Amount invested in dollars.", "a capital of {} dollars", 500, 80000, 0),
          ("horizon_years", "int", "Investment horizon in years.", "a horizon of {} years", 1, 20, 0))),
        ("invoice", "Settles an invoice with two adjustments.", "VAT rate", "early settlement rate",
         "vat_rate", "settlement_percent",
         (("invoice_amount", "float", "Invoice amount in dollars.", "an invoice of {} dollars", 120, 40000, 2),
          ("due_days", "int", "Days until the invoice is due.", "{} days until due", 3, 90, 0))),
        ("rent", "Reviews a rented unit under two rate rules.", "annual rent increase rate", "service charge rate",
         "increase_rate", "service_percent",
         (("monthly_rent", "float", "Monthly rent in dollars.", "a monthly rent of {} dollars", 300, 6000, 0),
          ("lease_years", "int", "Length of the lease in years.", "a lease of {} years", 1, 15, 0))),
        ("insurance", "Prices an insurance policy.", "annual premium rate", "claims loading rate",
         "premium_rate", "loading_percent",
         (("cover_amount", "int", "Amount covered in dollars.", "cover of {} dollars", 10000, 900000, 0),
          ("policy_years", "int", "Policy length in years.", "a policy of {} years", 1, 25, 0))),
    ],
    "val": [
        ("donation", "Records a donation with two rate rules.", "matching uplift rate", "processing fee rate",
         "uplift_rate", "processing_percent",
         (("donation_amount", "float", "Donation amount in dollars.", "a donation of {} dollars", 20, 9000, 2),
          ("donors", "int", "Number of donors.", "{} donors", 1, 60, 0))),
        ("import", "Calculates the charges on an import.", "customs duty rate", "inspection fee rate",
         "duty_rate", "inspection_percent",
         (("cargo_value", "float", "Value of the cargo in dollars.", "cargo worth {} dollars", 400, 120000, 0),
          ("crates", "int", "Number of crates.", "{} crates", 1, 80, 0))),
        ("membership", "Renews a membership under two rates.", "renewal increase rate", "cancellation fee rate",
         "renewal_rate", "cancellation_percent",
         (("annual_fee", "float", "Current annual fee in dollars.", "an annual fee of {} dollars", 50, 4000, 0),
          ("months", "int", "Remaining months of the membership.", "{} months remaining", 1, 24, 0))),
    ],
    "sel": [
        ("savings", "Forecasts a savings account.", "yearly interest rate", "withdrawal fee rate",
         "interest_rate", "withdrawal_percent",
         (("balance", "float", "Account balance in dollars.", "a balance of {} dollars", 100, 60000, 2),
          ("months", "int", "Number of months to forecast.", "{} months", 1, 60, 0))),
        ("ad", "Plans an advertising budget.", "click growth rate", "agency fee rate",
         "growth_rate", "agency_percent",
         (("monthly_budget", "float", "Monthly budget in dollars.", "a monthly budget of {} dollars", 200, 50000, 0),
          ("campaigns", "int", "Number of campaigns.", "{} campaigns", 1, 30, 0))),
        ("bond", "Values a bond under two rates.", "coupon rate", "early redemption rate",
         "coupon_rate", "redemption_percent",
         (("face_value", "int", "Face value in dollars.", "a face value of {} dollars", 1000, 500000, 0),
          ("maturity_years", "int", "Years to maturity.", "{} years to maturity", 1, 30, 0))),
    ],
    "test": [
        ("rebate", "Applies a rebate to a purchase.", "cashback rate", "restocking fee rate",
         "cashback_rate", "restocking_percent",
         (("purchase_amount", "float", "Purchase amount in dollars.", "a purchase of {} dollars", 30, 15000, 2),
          ("items", "int", "Number of items purchased.", "{} items", 1, 25, 0))),
        ("lease", "Quotes a vehicle lease.", "interest rate", "documentation fee rate",
         "lease_rate", "documentation_percent",
         (("vehicle_price", "int", "Price of the vehicle in dollars.", "a vehicle priced at {} dollars", 8000, 120000, 0),
          ("lease_months", "int", "Length of the lease in months.", "{} months", 6, 60, 0))),
        ("subscription", "Prices a subscription contract.", "annual price increase rate", "activation fee rate",
         "increase_rate", "activation_percent",
         (("seats", "int", "Number of seats.", "{} seats", 5, 500, 0),
          ("contract_years", "int", "Contract length in years.", "a contract of {} years", 1, 10, 0))),
        ("royalty", "Calculates royalties on sales.", "royalty rate", "withholding rate",
         "royalty_rate", "withholding_percent",
         (("gross_sales", "float", "Gross sales in dollars.", "gross sales of {} dollars", 300, 900000, 0),
          ("works", "int", "Number of works sold.", "{} works", 1, 50, 0))),
        ("payroll", "Runs a payroll adjustment.", "bonus rate", "employer contribution rate",
         "bonus_rate", "contribution_percent",
         (("base_salary", "float", "Base salary in dollars.", "a base salary of {} dollars", 1500, 30000, 0),
          ("employees", "int", "Number of employees.", "{} employees", 2, 400, 0))),
        ("penalty", "Charges an overdue account.", "overdue penalty rate", "administration fee rate",
         "penalty_rate", "admin_percent",
         (("outstanding_amount", "float", "Outstanding amount in dollars.", "{} dollars outstanding", 60, 70000, 2),
          ("days_late", "int", "Days the payment is late.", "{} days late", 1, 120, 0))),
    ],
}
P_PCT = [2, 5, 7, 8, 9, 12, 14, 15, 18, 23, 25, 32, 35, 45, 60, 75, 85, 0.5, 1.5, 2.5, 3.5, 4.2, 6.8, 9.9, 12.5, 0.25, 0.75,
         15.8, 22.4]
PCT_SAY = {
    ("train", "p2d"): ["The {q1} is {a}% and the {q2} is {b}%. I need {c1} with {c2}.",
                       "Please apply a {q1} of {a} percent and a {q2} of {b} percent. Details: {c1}, {c2}.",
                       "Use {a}% as the {q1} and {b}% as the {q2}. {C1} {c2}.",
                       "For {c1} and {c2}, set the {q1} to {a}% and the {q2} to {b}%.",
                       "{a}% {q1}, {b}% {q2}, {c1}, {c2}.",
                       "Take {c1} and {c2}; the {q1} comes to {a}% and the {q2} to {b}%."],
    ("train", "d2p"): ["The {q1} is stored as {a} and the {q2} as {b}, both as decimals. I need {c1} with {c2}.",
                       "Please use {a} for the {q1} and {b} for the {q2} (decimal fractions). Details: {c1}, {c2}.",
                       "Use {a} as the {q1} and {b} as the {q2}. {C1} {c2}.",
                       "For {c1} and {c2}, set the {q1} to {a} and the {q2} to {b}.",
                       "{q1} {a}, {q2} {b} (fractions of 1), {c1}, {c2}.",
                       "Take {c1} and {c2}; the {q1} is {a} and the {q2} is {b}."],
    ("val", "p2d"): ["The {q2} is {b}% and the {q1} is {a}%. {C1} {c2}.", "{a}% {q1} with {b}% {q2}; {c1} and {c2}.",
                     "Set the {q1} to {a} percent and the {q2} to {b} percent for {c1} with {c2}."],
    ("val", "d2p"): ["The {q2} is {b} and the {q1} is {a} (decimals). {C1} {c2}.", "{q1} {a} with {q2} {b}; {c1} and {c2}.",
                     "Set the {q1} to {a} and the {q2} to {b} for {c1} with {c2}."],
    ("test", "p2d"): ["I need this for {c1} with {c2} — the {q1} should be {a}% while the {q2} stays at {b}%.",
                      "Assuming a {q2} of {b}% and a {q1} of {a}%, process {c1} ({c2}).",
                      "{a}% for the {q1} and {b}% for the {q2}, please. {C1} {c2}.",
                      "Could you run it with {q1} {a}% and {q2} {b}%? {C1} {c2}.",
                      "On {c1} ({c2}) the {q1} is {a}% and the {q2} is {b}%.",
                      "Go with {c1} and {c2}; {q1} = {a}%, {q2} = {b}%."],
    ("test", "d2p"): ["I need this for {c1} with {c2} — the {q1} is {a} while the {q2} is {b} (both decimals).",
                      "Assuming a {q2} of {b} and a {q1} of {a} (fractions of 1), process {c1} ({c2}).",
                      "{a} for the {q1} and {b} for the {q2}, please, as written in the ledger. {C1} {c2}.",
                      "Could you run it with {q1} {a} and {q2} {b}? {C1} {c2}.",
                      "On {c1} ({c2}) the {q1} reads {a} and the {q2} reads {b}.",
                      "Go with {c1} and {c2}; {q1} = {a}, {q2} = {b}."],
}
PCT_SAY[("sel", "p2d")], PCT_SAY[("sel", "d2p")] = PCT_SAY[("test", "p2d")], PCT_SAY[("test", "d2p")]


def gen_pct(m):
    """两个同类型的率同时出现在请求里：一个字段要换算（目标），另一个字段要原样抄（诱饵）。"""
    rng = m.rng
    for stem, desc, q1, q2, f_dec, f_pct, ctx in PCT_STEMS[m.split]:
        for _ in range(SIZES[m.split][1]):
            for _ in range(SIZES[m.split][0]):
                kind = rng.choice(("p2d", "d2p"))
                while True:                              # 两个率不能互为百分数 / 小数（如 75% 与 0.75%），否则金标会出现在请求里
                    p1, p2 = rng.sample(P_PCT, 2)
                    if not (same(p1 / 100.0, p2) or same(p2 / 100.0, p1)):
                        break
                if kind == "p2d":                      # 请求写百分数：小数字段要换算，百分数字段抄数字
                    a, b, dec, pct = str(p1), str(p2), p1 / 100.0, p2
                    targets, lures = [f_dec], [f_pct]
                else:                                  # 请求写小数：百分数字段要换算，小数字段原样抄
                    a, b, dec, pct = num(p1 / 100.0, 6), num(p2 / 100.0, 6), p1 / 100.0, p2
                    targets, lures = [f_pct], [f_dec]
                # 量 1（q1）说的是小数字段（f_dec），量 2（q2）说的是百分数字段（f_pct）：谁的数归谁。
                # 2026-12-13 22:10 更正：d2p 一支原来写的是 dec, pct = p2 / 100, p1——两个数的归属互换了，
                # 请求说"手续费 0.099、返现 0.12"，金标却把 9.9 记到返现、把 0.12 记给手续费。
                own = (same(dec, float(a)) and same(pct, 100 * float(b))) if kind == "d2p" \
                    else (same(100 * dec, float(a)) and same(pct, float(b)))
                assert own, (kind, a, b, dec, pct)
                cs = [ctx_value(rng, spec, [dec, pct]) for spec in ctx]
                query = rng.choice(PCT_SAY[(m.split, kind)]).format(
                    q1=q1, q2=q2, a=a, b=b, c1=cs[0][1], c2=cs[1][1], C1=cap(cs[0][1]))
                fields = [(f_dec, "float", f"{cap(q1)} {rng.choice(DEC_DESC)}"),
                          (f_pct, "float", f"{cap(q2)} {rng.choice(PCT_DESC)}")] + [s[:3] for s in ctx]
                gold = {f_dec: dec, f_pct: pct, **{s[0]: v for s, (v, _) in zip(ctx, cs)}}
                m.add("pct_convert", stem, desc, fields, query, gold, kind, targets, lures + [s[0] for s in ctx])
                m.rows[-1].update(_q1=q1, _q2=q2)      # 自检用：请求里两个量名各自带着哪个数


# ---------------------------------------------------------------- 单位换算
UC_RAW = dict(x1000=lambda x: x * 1000.0, d1000=lambda x: x / 1000.0, x100=lambda x: x * 100.0, x60=lambda x: x * 60.0,
              d60=lambda x: x / 60.0, x3600=lambda x: x * 3600.0, x24=lambda x: x * 24.0, x7=lambda x: x * 7.0,
              mile_to_km=lambda x: x * 1.60934, kg_to_lb=lambda x: x * 2.20462, ft_to_m=lambda x: x * 0.3048,
              kmh_to_ms=lambda x: x / 3.6, cm_to_in=lambda x: x / 2.54, lb_to_kg=lambda x: x * 0.453592,
              c_to_f=lambda x: x * 1.8 + 32, f_to_c=lambda x: (x - 32) / 1.8)
UC_DIGITS = dict(mile_to_km=2, kg_to_lb=2, ft_to_m=2, kmh_to_ms=2, cm_to_in=2, lb_to_kg=2, c_to_f=1, f_to_c=1)   # 要四舍五入的
UC_VALUES = dict(
    x1000=[2.5, 0.3, 12, 1.275, 0.08, 7, 0.45, 3.125, 0.6, 15], d1000=[2500, 750, 12000, 450, 1250, 80, 3000, 9, 1750, 600],
    x100=[12.5, 3.2, 48, 0.75, 105, 7.4, 0.6, 26], x60=[1.5, 2, 0.5, 7.25, 20, 3, 0.25, 11],
    d60=[90, 120, 30, 435, 1200, 270, 45, 600], x3600=[1.5, 0.25, 2.5, 7.75, 3, 12, 0.5],
    x24=[1, 2, 7, 10, 14, 30, 3], x7=[1, 2, 3, 4, 6, 8, 12],
    mile_to_km=[5, 10, 3.2, 42, 0.6, 26.2, 13.7, 8.4], kg_to_lb=[10, 2.5, 72, 0.4, 500, 33.3, 18.6],
    ft_to_m=[300, 1000, 5280, 164, 2500, 985, 42], kmh_to_ms=[36, 72, 90, 18, 54, 12.6, 100],
    cm_to_in=[32, 55, 80, 27.9, 140, 101.6, 46], lb_to_kg=[150, 200, 25, 80.5, 1000, 330, 44],
    c_to_f=[25, 37, 0, -10, 18.5, 100, -5, 64, 21], f_to_c=[212, 98.6, 32, 451, 75.2, -4, 60, 20])
# 题材, 工具说明, 换算种类, 目标字段, 目标说明, 请求里源量的说法（{} 处填数字）, 诱饵字段或 None, 上下文字段或 None
UC_STEMS = {
    "train": [
        ("route", "Plans a route for a given distance.", "x1000", "distance_m", "Route length in meters.",
         "a distance of {} kilometers",
         ("elevation_ft", "int", "Total elevation gain in feet.", "an elevation gain of {} feet", 100, 6000, 0),
         ("waypoints", "int", "Number of waypoints along the route.", "{} waypoints", 1, 20, 0)),
        ("recipe", "Rescales a recipe to a different batch size.", "d1000", "total_kg", "Total weight of the batch in kilograms.",
         "a batch weighing {} grams", ("servings", "int", "Number of servings to produce.", "{} servings", 1, 24, 0), None),
        ("timer", "Starts a countdown for a meeting.", "x60", "duration_seconds", "Meeting length in seconds.",
         "a timer of {} minutes", ("attendees", "int", "Number of attendees.", "{} attendees", 2, 40, 0), None),
        ("shift", "Records a work shift.", "x60", "duration_minutes", "Shift length in minutes.", "a shift of {} hours",
         ("worker_id", "int", "Employee ID.", "employee {}", 1000, 9999, 0), None),
        ("fuel", "Logs a refuelling.", "d1000", "volume_l", "Fuel volume in liters.", "{} milliliters of fuel",
         ("pump", "int", "Pump number.", "pump {}", 1, 12, 0), None),
        ("stay", "Checks in a guest.", "x24", "stay_hours", "Length of stay in hours.", "a stay of {} days",
         ("guests", "int", "Number of guests.", "{} guests", 1, 8, 0),
         ("room", "int", "Room number.", "room {}", 100, 500, 0)),
        ("sprint", "Opens a sprint.", "x7", "sprint_days", "Sprint length in days.", "a sprint of {} weeks",
         ("team_size", "int", "Number of people on the team.", "a team of {}", 3, 15, 0), None),
        ("weight", "Weighs a delivered parcel.", "kg_to_lb", "weight_lb",
         "Parcel weight in pounds, rounded to two decimal places (1 kg = 2.20462 lb).", "a {} kilogram parcel",
         ("length_cm", "int", "Longest side in centimeters.", "a longest side of {} centimeters", 10, 200, 0), None),
        ("storage", "Allocates storage for a dataset.", "x1000", "size_mb", "File size in megabytes (1 GB = 1000 MB).",
         "a dataset of {} gigabytes", ("copies", "int", "Number of copies to keep.", "{} copies", 1, 5, 0), None),
    ],
    "val": [
        ("pace", "Records a running pace.", "kmh_to_ms", "speed_mps",
         "Speed in meters per second, rounded to two decimal places.", "a speed of {} kilometers per hour",
         ("distance_m", "int", "Distance covered in meters.", "{} meters covered", 400, 10000, 0), None),
        ("screen", "Compares display sizes.", "cm_to_in", "diagonal_in",
         "Screen diagonal in inches, rounded to two decimal places (1 inch = 2.54 cm).", "a diagonal of {} centimeters",
         ("refresh_hz", "int", "Refresh rate in hertz.", "{} hertz", 60, 240, 0), None),
        ("cook", "Stores a cooking program.", "x60", "duration_seconds", "Cooking time in seconds.", "{} minutes of cooking time",
         ("power_w", "int", "Microwave power in watts.", "at {} watts", 300, 1200, 0), None),
    ],
    "sel": [
        ("trip", "Logs a trip in a travel diary.", "mile_to_km", "distance_km",
         "Trip distance in kilometers, rounded to two decimal places (1 mile = 1.60934 km).", "a drive of {} miles",
         ("elevation_ft", "int", "Total elevation gain in feet.", "an elevation gain of {} feet", 100, 6000, 0), None),
        ("thermostat", "Sets a thermostat target.", "c_to_f", "temp_f",
         "Target temperature in degrees Fahrenheit (F = C * 1.8 + 32).", "{} degrees Celsius",
         ("hold_min", "int", "Minutes to hold the target.", "held for {} minutes", 5, 240, 0), None),
        ("charge", "Bills a charging session.", "x100", "amount_cents", "Amount to charge in cents.", "{} dollars",
         ("port", "int", "Charging port number.", "port {}", 1, 30, 0), None),
    ],
    "test": [
        ("hike", "Records a hike.", "ft_to_m", "gain_m",
         "Elevation gain in meters, rounded to two decimal places (1 foot = 0.3048 m).", "an elevation gain of {} feet",
         ("hikers", "int", "Number of hikers.", "{} hikers", 2, 30, 0), None),
        ("luggage", "Checks in a bag.", "lb_to_kg", "weight_kg",
         "Bag weight in kilograms, rounded to two decimal places (1 lb = 0.453592 kg).", "a bag weighing {} pounds",
         ("stops", "int", "Number of stopovers.", "{} stopovers", 0, 3, 0), None),
        ("broadcast", "Schedules a broadcast.", "x3600", "duration_seconds", "Broadcast length in seconds.",
         "{} hours of airtime", ("channel_id", "int", "Channel identifier.", "channel {}", 100, 999, 0), None),
        ("rental", "Books a car rental.", "d60", "duration_minutes", "Rental duration in minutes.", "{} seconds",
         ("car_id", "int", "Car identifier.", "car {}", 2000, 9999, 0), None),
        ("oven", "Preheats an oven.", "f_to_c", "temp_c",
         "Temperature in degrees Celsius, rounded to one decimal place (C = (F - 32) / 1.8).", "{} degrees Fahrenheit",
         ("rack", "int", "Rack position.", "rack {}", 1, 6, 0), None),
        ("meter", "Reads a utility meter.", "d1000", "reading_kwh", "Meter reading in kilowatt-hours.",
         "a reading of {} watt-hours", ("meter_id", "int", "Meter identifier.", "meter {}", 50000, 99999, 0), None),
    ],
}
UC_SAY = {
    "train": ["Plan with {src} and {lure}. {C1}.", "Please record {src}; {lure}. {C1}.",
              "Use {src} together with {lure}. {C1}.", "For {lure} and {src}, {c1}.", "{src}, {lure}, {c1}.",
              "Take {lure}; the request is {src}. {C1}."],
    "val": ["{src} and {lure}. {C1}.", "{src}; {lure}; {c1}.", "Record {src} with {lure}. {C1}."],
    "test": ["I need this set up with {src} — and {lure}. {C1}.", "Assuming {lure}, go for {src} ({c1}).",
             "{src} please, along with {lure}. {C1}.", "Could you use {src} and {lure}? {C1}",
             "On {lure} ({c1}) the value is {src}.", "Go with {lure} and {c1}; {src}."],
}
UC_SAY["sel"] = UC_SAY["test"]


def gen_unit(m):
    rng = m.rng
    for stem, desc, kind, field, fdesc, src, lure, ctx in UC_STEMS[m.split]:
        for _ in range(SIZES[m.split][1]):
            for _ in range(SIZES[m.split][0]):
                x = rng.choice(UC_VALUES[kind])
                raw = UC_RAW[kind](x)
                gold_v = round(raw, UC_DIGITS[kind]) if kind in UC_DIGITS else raw
                fields, controls, extra, said = [], [], [], []
                for spec in (lure, ctx):
                    if spec is None:
                        said.append("no further options")
                        continue
                    v, phrase = ctx_value(rng, spec, [x, gold_v])
                    fields.append(spec[:3])
                    extra.append((spec[0], v))
                    controls.append(spec[0])
                    said.append(phrase)
                query = rng.choice(UC_SAY[m.split]).format(src=src.format(num(x, 3)), lure=said[0], c1=said[1], C1=cap(said[1]))
                fields.insert(rng.randrange(len(fields) + 1), (field, "float", fdesc))
                m.add("unit_convert", stem, desc, fields, query, {field: gold_v, **dict(extra)}, kind, [field], controls)
                m.rows[-1].update(_raw=raw, _digits=UC_DIGITS.get(kind, 0))


# ---------------------------------------------------------------- 两数四则与取百分比
def arith(kind, rng):
    """返回 (金标, 数 a, 数 b)；a、b 是请求里写出的两个数。金标不得等于 a、b。"""
    for _ in range(1000):
        if kind == "sum":
            a, b = round(rng.uniform(0.25, 40), 2), round(rng.uniform(0.25, 40), 2)
            r = round(a + b, 2)
        elif kind == "diff":
            a = round(rng.uniform(60, 9000), 2)
            b = round(rng.uniform(1, a * 0.9), 2)
            r = round(a - b, 2)
        elif kind == "mul":
            a, b = rng.randint(2, 60), rng.choice([2.5, 3.75, 4.2, 7.99, 12.5, 14.25, 19.99, 0.8, 6.4])
            r = round(a * b, 2)
        elif kind == "div":                           # 总额 ÷ 份数 = 每份（要求除尽）
            n, share = rng.randint(2, 12), round(rng.uniform(3, 90), 2)
            total = n * share
            if abs(total * 100 - round(total * 100)) > 1e-6:
                continue
            a, b, r = total, n, share
        else:                                         # percent_of：p% × amount
            amount = 20 * rng.randint(5, 500)
            a, b = rng.choice([4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30, 40]), amount
            r = round(a * b / 100, 2)
        if not any(same(r, v) for v in (a, b)) and abs(r * 100 - round(r * 100)) < 1e-6:
            return r, a, b
    raise RuntimeError(kind)


# 题材, 工具说明, 四则种类, 两个数的说法, 目标字段, 目标说明, 上下文字段（原样抄；取值范围是整数区间或字符串列表）
AA_STEMS = {
    "train": [
        ("timesheet", "Submits a weekly timesheet.", "sum", ("{} hours on Monday", "{} hours on Tuesday"), "total_hours",
         "Total hours worked, as a decimal number.",
         ("project", "str", "Project code exactly as given.", "project {}", ["AL-10", "BE-22", "CX-31", "DQ-48", "ER-55"])),
        ("budget", "Reports the amount left in a budget.", "diff", ("a budget of {} dollars", "{} dollars already spent"),
         "remaining", "Amount left in the budget in dollars.",
         ("month", "str", "Month the budget belongs to.", "in {}", ["March", "April", "May", "June", "July"])),
        ("invoice", "Creates an invoice for a repeated line item.", "mul", ("{} items", "{} dollars each"), "total",
         "Invoice total in dollars.",
         ("customer", "str", "Customer name exactly as written.", "for {}", ["Northwind Ltd", "Acme Corp", "Globex LLC", "Initech Inc"])),
        ("poll", "Aggregates the results of a poll.", "sum", ("{} votes for the first option", "{} votes for the second option"),
         "total_votes", "Total number of votes cast.", ("ward", "int", "Ward number.", "ward {}", 1, 40, 0)),
        ("run", "Logs what remains of a training run.", "diff", ("a planned distance of {} kilometers", "{} kilometers already covered"),
         "distance_left", "Distance still to run, in kilometers.",
         ("runner", "str", "Name of the runner exactly as written.", "for {}", ["Ines", "Jonas", "Kira", "Liam", "Mira"])),
        ("bill", "Splits a restaurant bill.", "div", ("a bill of {} dollars", "{} people sharing"), "share_each",
         "Amount each person pays in dollars.", ("table", "int", "Table number.", "table {}", 1, 60, 0)),
        ("discount", "Computes the discount for a priced item.", "percent_of", ("a discount of {} percent", "a price of {} dollars"),
         "discount_amount", "Discount amount in dollars.",
         ("color", "str", "Color variant chosen by the customer.", "the {} model", ["red", "blue", "green", "black", "white"])),
        ("storage", "Reports the free space on a volume.", "diff", ("a quota of {} gigabytes", "{} gigabytes already used"),
         "free_gb", "Free space in gigabytes.",
         ("volume", "str", "Volume name exactly as given.", "volume {}", ["vol-a", "vol-b", "data-01", "data-02"])),
    ],
    "val": [
        ("donation", "Matches employee donations.", "mul", ("{} employees", "{} dollars per employee"), "matched_total",
         "Total matched amount in dollars.", ("campaign", "str", "Campaign code.", "campaign {}", ["C-1", "C-2", "GIVE"])),
        ("group", "Divides participants into equal groups.", "div", ("{} participants in total", "{} groups"), "group_size",
         "Number of participants per group.", ("session", "str", "Session name.", "session {}", ["alpha", "beta", "gamma"])),
        ("tax", "Adds sales tax to an order.", "percent_of", ("a tax rate of {} percent", "a subtotal of {} dollars"), "tax_amount",
         "Sales tax amount in dollars.", ("order_id", "str", "Order identifier exactly as given.", "order {}", ["SO-77", "SO-91", "SO-106"])),
    ],
    "sel": [
        ("quota", "Checks a monthly quota.", "diff", ("a quota of {} units", "{} units already produced"), "units_left",
         "Units still to produce.", ("line", "int", "Production line number.", "line {}", 1, 9, 0)),
        ("tip", "Calculates a service charge.", "percent_of", ("a service charge of {} percent", "a bill of {} dollars"),
         "charge_amount", "Service charge amount in dollars.",
         ("receipt", "str", "Receipt number.", "receipt {}", ["R-105", "R-209", "R-314"])),
        ("fund", "Adds two contributions.", "sum", ("{} dollars from the first fund", "{} dollars from the second fund"),
         "combined", "Combined amount in dollars.", ("drive", "str", "Fund drive name.", "drive {}", ["spring", "autumn", "winter"])),
    ],
    "test": [
        ("ride", "Fares a ride with two segments.", "sum", ("{} miles in the first segment", "{} miles in the second segment"),
         "trip_miles", "Total trip length in miles.",
         ("cab", "str", "Cab license plate.", "cab {}", ["K-22", "M-87", "T-09", "P-63"])),
        ("coupon", "Applies a coupon to a basket.", "percent_of", ("a coupon worth {} percent", "a basket of {} dollars"),
         "reduction", "Amount taken off the basket in dollars.",
         ("banner", "str", "Banner text as typed.", "banner {}", ["SAVE", "Nov-sale", "Members"])),
        ("credit", "Works out the credit left on a card.", "diff", ("a credit limit of {} dollars", "{} dollars used so far"),
         "credit_left", "Credit still available in dollars.",
         ("card", "str", "Card alias.", "card {}", ["travel", "main", "backup"])),
        ("class", "Splits a class into teams.", "div", ("{} students in the class", "{} teams"), "team_size",
         "Number of students per team.", ("subject", "str", "Subject name.", "subject {}", ["maths", "physics", "art"])),
        ("factory", "Totals two work sessions.", "sum", ("{} hours in the morning session", "{} hours in the afternoon session"),
         "paid_hours", "Paid hours in total.", ("site", "str", "Site code.", "site {}", ["S-01", "S-07", "N-4"])),
        ("stock", "Works out the stock still on order.", "diff", ("an order of {} units", "{} units already delivered"),
         "outstanding", "Units still to be delivered.", ("sku", "str", "Stock code exactly as given.", "sku {}", ["A-100", "B-250", "C-333"])),
    ],
}
AA_SAY = {
    "train": ["Log {a} and {b}. {c}.", "Please record {a} and {b}. {C}.", "Use {a} together with {b}. {C}.", "{a}; {b}; {c}.",
              "Take {b} first, then {a}. {C}.", "For {b} and {a}, {c}."],
    "val": ["{a} with {b}. {C}.", "{a} and {b}; {c}.", "Record {a} and {b}. {C}."],
    "test": ["I need this for {a} and {b}. {C}.", "Assuming {b}, process {a} ({c}).", "{a} please, along with {b}. {C}.",
             "Could you take {a} and {b}? {C}", "Given {b} ({c}), work from {a}.", "Go with {b} and {c}; {a}."],
}
AA_SAY["sel"] = AA_SAY["test"]


def gen_arith(m):
    rng = m.rng
    for stem, desc, kind, (say_a, say_b), field, fdesc, ctx in AA_STEMS[m.split]:
        for _ in range(SIZES[m.split][1]):
            for _ in range(SIZES[m.split][0]):
                r, a, b = arith(kind, rng)
                if isinstance(ctx[4], list):               # 字符串对照：从固定列表里取
                    cv = rng.choice(ctx[4])
                    phrase = ctx[3].format(cv)
                else:                                      # 整数对照：避开金标与两个操作数
                    cv, phrase = ctx_value(rng, ctx, [r, a, b])
                query = rng.choice(AA_SAY[m.split]).format(a=say_a.format(num(a)), b=say_b.format(num(b)), c=phrase, C=cap(phrase))
                m.add("arith_pair", stem, desc, [(field, "float", fdesc), ctx[:3]], query, {field: r, ctx[0]: cv}, kind,
                      [field], [ctx[0]])


# ---------------------------------------------------------------- 日期重排
DATE_OUT = dict(yyyymmdd=("in YYYYMMDD format.", lambda y, mo, d: f"{y:04d}{mo:02d}{d:02d}"),
                iso=("in YYYY-MM-DD format.", lambda y, mo, d: f"{y:04d}-{mo:02d}-{d:02d}"),
                us=("as MM/DD/YYYY.", lambda y, mo, d: f"{mo:02d}/{d:02d}/{y:04d}"),
                long=("written as DD Month YYYY (for example, 09 September 2015).", lambda y, mo, d: f"{d:02d} {MONTHS[mo - 1]} {y:04d}"))
DATE_IN = dict(written=lambda y, mo, d: f"{MONTHS[mo - 1]} {d}, {y}", written2=lambda y, mo, d: f"{d} {MONTHS[mo - 1]} {y}",
               iso=lambda y, mo, d: f"{y:04d}-{mo:02d}-{d:02d}", us=lambda y, mo, d: f"{mo:02d}/{d:02d}/{y:04d}")
# 题材, 工具说明, 目标字段, 输出格式, 上下文字段（原样抄的字符串）
DR_STEMS = {
    "train": [("archive", "Searches a newspaper archive by publication date.", "publication_date", "yyyymmdd",
               ("edition", "str", "Edition name exactly as written.", "the {} edition", ["English", "French", "German", "Spanish"])),
              ("report", "Exports a report starting from a given date.", "start_date", "iso",
               ("department", "str", "Department that owns the report.", "the {} department", ["Sales", "Legal", "Support", "Finance"])),
              ("booking", "Creates a hotel booking.", "check_in", "iso",
               ("guest", "str", "Guest name exactly as written.", "guest {}", ["Ada Lovelace", "Max Weber", "Ana Torres", "Jon Feld"])),
              ("payroll", "Runs a payroll batch for a given day.", "batch_date", "yyyymmdd",
               ("company", "str", "Company code.", "company {}", ["ACME", "GLOB", "NRTH"])),
              ("shipping", "Schedules a delivery.", "delivery_date", "us",
               ("carrier", "str", "Carrier name.", "via {}", ["DHL", "UPS", "FedEx", "DPD"])),
              ("exam", "Registers a candidate for an exam.", "exam_date", "us",
               ("centre", "str", "Exam centre.", "at the {} centre", ["north", "central", "riverside"])),
              ("rental", "Books a car rental.", "pickup_date", "long",
               ("model", "str", "Car model.", "a {} model", ["Golf", "Passat", "Corsa", "Civic"])),
              ("clinic", "Books a clinic appointment.", "appointment", "iso",
               ("clinic_name", "str", "Name of the clinic.", "at {} clinic", ["Elm", "Oak", "Willow"]))],
    "val": [("backup", "Starts a backup from a point in time.", "from_date", "yyyymmdd",
             ("server", "str", "Server name.", "server {}", ["srv-1", "srv-2", "app-7"])),
            ("library", "Reserves a book until a date.", "until", "us",
             ("branch", "str", "Library branch.", "the {} branch", ["central", "harbour", "west"])),
            ("court", "Lists hearings for a day.", "hearing_day", "long",
             ("room", "str", "Courtroom.", "courtroom {}", ["1", "2A", "5B"]))],
    "sel": [("festival", "Announces a festival day.", "festival_date", "iso",
             ("stage", "str", "Stage name.", "on the {} stage", ["main", "acoustic", "river"])),
            ("due", "Sets an invoice due day.", "due_day", "us",
             ("vendor", "str", "Vendor name.", "vendor {}", ["Bolt Ltd", "Kit and Co"])),
            ("survey", "Opens a survey on a day.", "open_day", "yyyymmdd",
             ("panel", "str", "Panel name.", "panel {}", ["A", "B", "C"]))],
    "test": [("subscription", "Starts a subscription on a day.", "start_day", "iso",
              ("plan", "str", "Plan name.", "on the {} plan", ["basic", "plus", "pro"])),
             ("delivery_note", "Issues a delivery note for a day.", "note_date", "long",
              ("depot", "str", "Depot name.", "from the {} depot", ["Ash", "Birch", "Cedar"])),
             ("ticket", "Validates a ticket for an event day.", "event_day", "yyyymmdd",
              ("gate", "str", "Gate name.", "gate {}", ["A", "B", "north"])),
             ("lecture", "Schedules a lecture.", "lecture_date", "us",
              ("hall", "str", "Lecture hall.", "in hall {}", ["H1", "H2", "K3"])),
             ("maintenance", "Plans a maintenance window.", "window_day", "iso",
              ("asset", "str", "Asset tag.", "asset {}", ["PUMP-4", "VALVE-9", "MOTOR-2"])),
             ("reunion", "Announces a reunion day.", "reunion_day", "long",
              ("batch", "str", "Graduating batch.", "the {} batch", ["1998", "2004", "2011"]))],
}
DR_SAY = {
    "train": ["The date in question is {date}, and the request was made on {asked}. {c}.",
              "Use {date}; the request itself is dated {asked}. {C}.", "Go for {date} (asked on {asked}). {C}.",
              "{date} — {asked} — {c}.", "Target day {date}, requested {asked}. {C}.",
              "For {c}: the day is {date} and it was requested on {asked}."],
    "val": ["{date}, requested on {asked}. {C}.", "{date} / {asked}; {c}.", "Day {date} (asked {asked}). {C}."],
    "test": ["I need the day {date} — the request itself came in on {asked}. {C}.",
             "Assuming the request is dated {asked}, book {date} ({c}).", "{date} please; it was requested on {asked}. {C}.",
             "Could you use {date}? It was asked for on {asked}. {C}", "Given {asked} ({c}), the day to use is {date}.",
             "Go with {c}; day {date}, requested {asked}."],
}
DR_SAY["sel"] = DR_SAY["test"]


def a_date(rng):
    y, mo = rng.randint(1920, 2034), rng.randint(1, 12)
    limit = MDAYS[mo - 1] + (1 if mo == 2 and y % 4 == 0 and (y % 100 != 0 or y % 400 == 0) else 0)
    return y, mo, rng.randint(1, limit)


def shift(date, days):
    d = datetime.date(*date) + datetime.timedelta(days=days)
    return d.year, d.month, d.day


def gen_date(m):
    rng = m.rng
    for stem, desc, field, out_fmt, ctx in DR_STEMS[m.split]:
        say, fmt = DATE_OUT[out_fmt]
        for _ in range(SIZES[m.split][1]):
            for _ in range(SIZES[m.split][0]):
                banned = {out_fmt} | ({"written2"} if out_fmt == "long" else set())
                in_fmt = rng.choice([k for k in DATE_IN if k not in banned])
                date, other = a_date(rng), shift(a_date(rng), rng.randint(2, 900))
                kind = f"{in_fmt}_to_{out_fmt}"
                cv = rng.choice(ctx[4])
                query = rng.choice(DR_SAY[m.split]).format(date=DATE_IN[in_fmt](*date), asked=DATE_IN[in_fmt](*other),
                                                           c=ctx[3].format(cv), C=cap(ctx[3].format(cv)))
                fields = [(field, "str", f"{cap(field.replace('_', ' '))} {say}"),
                          ("requested_on", "str", "Date the request was made, exactly as written."), ctx[:3]]
                m.add("date_reformat", stem, desc, fields, query,
                      {field: fmt(*date), "requested_on": DATE_IN[in_fmt](*other), ctx[0]: cv}, kind, [field],
                      ["requested_on", ctx[0]])


# ---------------------------------------------------------------- 标识符规范化
CN_DESC = dict(lower="in lowercase letters.", upper="in uppercase letters.",
               slug="Slug: the words in lowercase and joined by hyphens instead of spaces.")
CN_CONV = dict(lower=str.lower, upper=str.upper, slug=lambda s: s.lower().replace(" ", "-"))
CN_SRC = dict(
    lower=["Berlin", "Buenos Aires", "New York", "São Paulo", "Cape Town", "Rio de Janeiro", "San Francisco", "Hong Kong",
           "Amsterdam", "Zürich", "Reykjavík", "HELSINKI", "OSLO", "TOKYO", "Lisbon", "Porto Alegre", "Charmander", "Pikachu",
           "Wave Runner XL", "AirMax 270", "North Wind", "Jonas Weber", "Mira Santos"],
    upper=["jfk", "lhr", "cdg", "abc-12x", "q7", "eu-west", "xt-9", "mixCase", "br-7", "ktp", "zx-44", "abq", "nr-2b", "hkg"],
    slug=["Climate Leaders", "Machine Learning Basics", "Customer Success Stories", "Data Engineering 101", "Front End Tips",
          "User Research Notes", "Open Source Handbook", "Design Systems Weekly", "Applied Statistics", "Deep Learning Lab",
          "Remote Working Guide", "Green Energy Report"])
# 题材, 工具说明, 种类, 目标字段, 目标说明的前半句
CN_STEMS = {
    "train": [("geocode", "Looks up coordinates for a place.", "lower", "city", "City name"),
              ("airport", "Searches for flights arriving at an airport.", "upper", "airport", "IATA airport code"),
              ("channel", "Creates a chat channel.", "slug", "slug", "Channel"),
              ("userdir", "Finds an entry in the staff directory.", "lower", "username", "Username"),
              ("tag", "Creates a tag for a content category.", "slug", "slug", "Tag"),
              ("badge", "Prints a badge for an event.", "upper", "badge_code", "Badge code"),
              ("catalog", "Searches a product catalog.", "lower", "product", "Product name"),
              ("station", "Finds a transit station.", "upper", "station", "Station abbreviation")],
    "val": [("course", "Creates a course page.", "slug", "slug", "Course"),
            ("coupon", "Validates a coupon.", "upper", "code", "Coupon code"),
            ("vendor", "Finds a vendor record.", "lower", "vendor", "Vendor name")],
    "sel": [("playlist", "Creates a playlist from a title.", "slug", "slug", "Playlist"),
            ("warehouse", "Finds a stock item.", "upper", "sku", "Stock-keeping unit (SKU)"),
            ("newsletter", "Opens a newsletter edition.", "slug", "slug", "Newsletter")],
    "test": [("pokemon", "Lists the moves a Pokémon can learn.", "lower", "name", "Pokémon name"),
             ("wiki", "Creates a wiki page.", "slug", "page_slug", "Page"),
             ("forum", "Opens a forum thread.", "slug", "thread_slug", "Thread"),
             ("event", "Registers an entry for an event.", "upper", "event_code", "Event code"),
             ("server", "Finds a game server.", "upper", "server_tag", "Server tag"),
             ("movie", "Looks up a movie title.", "lower", "title", "Movie title")],
}
CN_SCOPE = ["this week", "in English", "for the mobile app", "only active records", "the default view", "with thumbnails off"]
CN_SAY = {
    "train": ["Look up {x} for user {id}. {c}.", "Please find {x}; the id is {id}. {C}.", "Use {x} with id {id}. {C}.",
              "{x} (user {id}), {c}.", "Take {x}; user {id}. {C}.", "For {c}, look up {x} with user id {id}."],
    "val": ["{x}, user {id}. {C}.", "{x} (id {id}); {c}.", "Find {x} for user {id}. {C}."],
    "test": ["I need {x} — my user id is {id}. {C}.", "Assuming user {id}, find {x} ({c}).", "{x} please, for user {id}. {C}.",
             "Could you look up {x}? User {id}. {C}", "Given {c} (user {id}), go for {x}.", "Go with {c}; {x}, user {id}."],
}
CN_SAY["sel"] = CN_SAY["test"]


def gen_case(m):
    """诱饵字段 search_term 要原样抄用户敲的写法，目标字段要换成规范写法：同一个字符串，两种要求的格式。"""
    rng = m.rng
    for stem, desc, kind, field, head in CN_STEMS[m.split]:
        for _ in range(SIZES[m.split][1]):
            for _ in range(SIZES[m.split][0]):
                x, uid, scope = rng.choice(CN_SRC[kind]), rng.randint(100, 9999), rng.choice(CN_SCOPE)
                query = rng.choice(CN_SAY[m.split]).format(x=x, id=uid, c=scope, C=cap(scope))
                fields = [(field, "str", f"{head} {CN_DESC[kind]}"), ("search_term", "str", "Search term exactly as typed."),
                          ("user_id", "int", "Identifier of the user.")]
                m.add("case_norm", stem, desc, fields, query, {field: CN_CONV[kind](x), "search_term": x, "user_id": uid},
                      kind, [field], ["search_term", "user_id"])


def generate(split, seed):
    m = Maker(split, seed)
    for fn in (gen_pct, gen_unit, gen_arith, gen_date, gen_case):
        fn(m)
    return m.rows


def numbers_in(query):
    return [float(x.replace(",", "")) for x in _NUM.findall(query)]


def gap(query_span, phrase_span):
    """两个字符区间之间的字符数（相交或相接为 0）。"""
    return max(phrase_span[0] - query_span[1], query_span[0] - phrase_span[1], 0)


def rate_numbers(query, q1, q2, skip=(), near=14, margin=1.5):
    """请求里量名 1、量名 2 各自带着哪个数：在离任一量名 near 个字符以内、且不等于上下文字段取值（skip）的数里，
    找一组"一个数只归一个量名"的分配，使两个距离之和最小；次优分配与最优相差不足 margin 个字符时算分不清，
    返回 (None, None)。候选不足两个时不去掉上下文字段的数再找一次。"""
    numbers = [(m.start(), m.end(), float(m.group().replace(",", ""))) for m in _NUM.finditer(query)]
    spans = {q: [(m.start(), m.end()) for m in re.finditer(re.escape(q), query)] for q in (q1, q2)}
    if not all(spans.values()):
        return None, None
    for excluded in (skip, ()):
        cand = [n for n in numbers if not any(same(n[2], s) for s in excluded)]
        if len(cand) < 2:
            continue
        d = [{i: min(gap((s, e), p) for p in spans[q]) for i, (s, e, _) in enumerate(cand)} for q in (q1, q2)]
        best = sorted(((d[0][i] + d[1][j], i, j) for i in range(len(cand)) for j in range(len(cand))
                       if i != j and d[0][i] <= near and d[1][j] <= near))
        if best and not (len(best) > 1 and best[1][0] - best[0][0] < margin):
            return cand[best[0][1]][2], cand[best[0][2]][2]
    return None, None


def template_problems():
    """每个请求句式里，量名 1 旁边必须是数 a、量名 2 旁边必须是数 b：按出现顺序排开（QONE、QTWO、ANEW、BNEW 四个记号），
    QONE 与 ANEW 必须相邻、QTWO 与 BNEW 必须相邻（中间不夹另一个量名或另一个数）。用字母当占位值把句式渲染出来查，
    与具体数字无关。"""
    problems = []
    marks = ("QONE", "QTWO", "ANEW", "BNEW")
    for (split, kind), templates in PCT_SAY.items():
        for t in templates:
            text = t.format(q1="QONE", q2="QTWO", a="ANEW", b="BNEW", c1="CONE", c2="CTWO", C1="CONE")
            order = sorted((text.index(m), m) for m in marks)
            seq = [m for _, m in order]
            ok = all(abs(seq.index(phrase) - seq.index(own)) == 1 for phrase, own in (("QONE", "ANEW"), ("QTWO", "BNEW")))
            if len(set(seq)) < 4 or not ok:
                problems.append(("", f"句式里量名与数的归属不清（出现顺序 {seq}）", text))
    return problems


def role_problem(x):
    """百分数题：两个率同时在请求里，谁的数归谁。小数字段的说明用的是量 1 的名字，百分数字段用的是量 2 的；
    请求写百分数时小数字段 = 量 1 ÷ 100、百分数字段 = 量 2；请求写小数时小数字段 = 量 1、百分数字段 = 量 2 × 100。
    只看请求原文和金标，不用生成器里的变量。（2026-12-13 的归属互换就是因为没有这一条检查。）"""
    if x["_op"] != "pct_convert" or "_q1" not in x:
        return None
    args = x["arguments"]
    context = [args[c] for c in x["_controls"][1:]]          # 上下文字段（原样抄的数字）不是率
    n1, n2 = rate_numbers(x["query"], x["_q1"], x["_q2"], skip=context)
    lure = x["_controls"][0]                               # 诱饵字段排在对照字段最前
    dec_f, pct_f = (lure, x["_targets"][0]) if x["_variant"] == "d2p" else (x["_targets"][0], lure)
    ok = None not in (n1, n2) and (
        same(args[dec_f], n1) and same(args[pct_f], 100 * n2) if x["_variant"] == "d2p"
        else same(args[dec_f], n1 / 100) and same(args[pct_f], n2))
    if not ok:
        return (x["query_id"], f"两个率的归属不对（或从请求里分不清）：{x['_q1']}={n1}、{x['_q2']}={n2}；"
                               f"金标 {dec_f}={args[dec_f]}、{pct_f}={args[pct_f]}", x["query"])
    return None


def check(rows):
    problems = []
    for x in rows:
        args = x["arguments"]
        res = S2.evaluate(json.dumps(args, ensure_ascii=False), args, x["tool"]["parameters"])
        if not res["semantic"]:
            problems.append((x["query_id"], "金标文本按 v2.1 评分不为对", res))
        if role_problem(x):
            problems.append(role_problem(x))
        if "note" in args:
            problems.append((x["query_id"], "应省略的 note 出现在金标里", ""))
        for f in x["_targets"]:
            v = args[f]
            if isinstance(v, str):
                if v in x["query"]:
                    problems.append((x["query_id"], f"目标字段 {f} 的金标字符串 {v!r} 原样出现在请求里", x["query"]))
            elif isinstance(v, (int, float)):
                if any(same(n, v) for n in numbers_in(x["query"])):
                    problems.append((x["query_id"], f"目标字段 {f} 的金标数值 {v!r} 原样出现在请求里", x["query"]))
            else:
                problems.append((x["query_id"], f"目标字段 {f} 的金标类型未处理: {type(v).__name__}", ""))
        for f in x["_controls"]:
            v = args[f]
            if isinstance(v, str):
                ok = v in x["query"]
            else:
                ok = any(same(n, v) for n in numbers_in(x["query"]))
            if not ok:
                problems.append((x["query_id"], f"对照字段 {f} 的金标 {v!r} 没有出现在请求里", x["query"]))
        if x.get("_digits"):                             # 四舍五入的金标不能落在进位的歧义点（x.xx5）
            t = abs(x["_raw"]) * 10 ** x["_digits"]
            if abs(t - int(t) - 0.5) < 1e-6:
                problems.append((x["query_id"], "四舍五入的金标落在进位的歧义点", x["_raw"]))
    return problems


def main(show=0):
    rows, meta = {}, collections.OrderedDict()
    for split in ("train", "val", "sel", "test"):
        rows[split] = generate(split, 20261213 + len(rows))
    problems = check([r for k in rows for r in rows[k]]) + template_problems()
    ids = [r["query_id"] for k in rows for r in rows[k]]
    tools = collections.defaultdict(set)
    for k in rows:
        for r in rows[k]:
            tools[r["family_id"]].add((r["tool"]["description"], tuple(r["tool"]["parameters"])))
    if len(set(ids)) != len(ids) or any(len(v) != 1 for v in tools.values()):
        problems.append(("", "query_id 重复，或同一个工具名对应了不同的工具定义", ""))
    os.makedirs(OUT, exist_ok=True)
    for split, rs in rows.items():
        with open(f"{OUT}/CONSTRUCT_{split}.jsonl", "w", encoding="utf-8") as fo:
            for r in rs:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        meta[split] = collections.OrderedDict()
        for r in rs:
            e = meta[split].setdefault(r["_op"], dict(items=0, tools=set(), variants=collections.OrderedDict()))
            e["items"] += 1
            e["tools"].add(r["family_id"])
            e["variants"][r["_variant"]] = e["variants"].get(r["_variant"], 0) + 1
        for e in meta[split].values():
            e["tools"] = len(e["tools"])
    json.dump(dict(note="D5 构造数据。tools 计的是工具名数（同题材的变体名字不同、字段顺序不同）。",
                   sizes={k: dict(items=len(v), tools=len({r["family_id"] for r in v})) for k, v in rows.items()},
                   ops=meta, problems=len(problems)),
              open(f"{OUT}/CONSTRUCT_META.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for split, rs in rows.items():
        print(f"{split:6s} {len(rs):5d} 题  {len({r['family_id'] for r in rs}):3d} 个工具名  "
              + "  ".join(f"{op}={sum(1 for r in rs if r['_op'] == op)}" for op in OPS))
    print(f"自检问题：{len(problems)}")
    for p in problems[:20]:
        print("  ", p)
    if show:
        from operation_pyramid import items as ITEMS
        for r in rows["test"][:show]:
            print("\n" + ITEMS.PROMPT.format(name=r["tool"]["name"], description=r["tool"]["description"],
                                             params=ITEMS.serialize_schema(r["tool"]["parameters"]), query=r["query"]))
            print("金标:", json.dumps(r["arguments"], ensure_ascii=False), "| 操作:", r["_op"], r["_variant"])
    return len(problems)


if __name__ == "__main__":
    n = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 0
    raise SystemExit(1 if main(n) else 0)
