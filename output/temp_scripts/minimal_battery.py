"""最小起点第一步：底座操作体检集的生成与自检（本地，无 GPU）。

目的：在造任何专家之前，量出现有底座在各候选操作上到底错在哪，用来选"最小专家"的靶子。
靶子必须是底座真会错、而且是可学的操作（不是查 ID）。自然数据上百分数换算已经 87 / 87 全对，
所以不能只测它；这里把候选操作都做成受控题。

每道题 = 一个没见过的合成工具（家族名带 zzprobe_ 前缀，不与任何真实家族相撞，也不必读 TEST）
       + 一条带干扰信息的请求 + 金标参数。行格式与 DEV.jsonl 相同，现有的 build_item / tokenize_item
       / runtime.generate / scoring_v2 可以直接用；另带四个下划线开头的标注字段：
         _op       操作 id
         _variant  工具变体名（同一操作换不同工具，看能不能迁移）
         _targets  需要执行操作的字段（金标值不曾在请求里以原样出现）
         _controls 直接抄写的对照字段（金标值在请求里原样出现）
每个工具另有一个"应省略"的可选字段 note（请求没提、也没有默认值），金标不填——顺带量一下多填。

输出：data/OP17_MINIMAL/BATTERY.jsonl、BATTERY_META.json
自检：金标文本按 v2.1 评分必须全对；操作字段的金标数值 / 字符串不得原样出现在请求里；对照字段必须出现。
用法：python output/temp_scripts/minimal_battery.py [--show N]
"""
import collections
import json
import os
import re
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
from operation_pyramid import scoring_v2 as S2

OUT = ROOT + "/data/OP17_MINIMAL"
NOTE_FIELD = ("note", "str, optional", "Free-text note to attach to the record; include only if the user asks to add a note.")
_NUM = re.compile(r"-?\d[\d,]*\.?\d*")
TITLES = collections.OrderedDict()


def op(op_id, title):
    def wrap(fn):
        TITLES[op_id] = title
        return fn
    return wrap


def tool(name, description, *fields):
    """fields: (字段名, 类型, 说明)。末尾统一追加"应省略"的可选字段。"""
    fields = list(fields) + [NOTE_FIELD]
    return dict(name=name, description=description,
                parameters={n: dict(type=t, description=d) for n, t, d in fields})


def num(x):
    """请求里数字的写法：2500.0 → 2500，12.5 → 12.5。"""
    return f"{x:g}" if isinstance(x, float) else str(x)


def item(op_id, variant, tool_, query, gold, targets, controls):
    return dict(_op=op_id, _variant=variant, tool=tool_, query=query, gold=gold, targets=targets, controls=controls)


@op("pct_to_dec", "百分数 → 小数（请求写 2%，字段要 0.02）")
def pct_to_dec():
    rows = []
    values = [("2%", 0.02), ("5%", 0.05), ("12.5%", 0.125), ("0.5%", 0.005), ("18%", 0.18), ("3.75%", 0.0375), ("100%", 1.0)]
    t = tool("zzprobe_loan_quote", "Estimates the monthly repayment of a fixed-rate personal loan.",
             ("rate", "float", "Annual interest rate as a decimal between 0 and 1 (for example, 0.05 means 5%)."),
             ("principal", "int", "Loan amount in US dollars."),
             ("years", "int", "Loan term in years."))
    for k, (pct, dec) in enumerate(values):
        principal, years, score = 2000 + 1500 * k, 3 + k, 640 + 7 * k
        rows.append(item("pct_to_dec", "loan", t,
                         f"I'd like a quote for a {principal} dollar loan over {years} years at an annual interest rate of {pct}. My credit score is {score}.",
                         dict(rate=dec, principal=principal, years=years), ["rate"], ["principal", "years"]))
    t = tool("zzprobe_growth_forecast", "Projects the future value of a lump sum with a fixed yearly growth rate.",
             ("rate", "float", "Expected yearly growth rate as a decimal (5% is 0.05)."),
             ("start_amount", "float", "Starting amount in dollars."),
             ("years", "int", "Number of years to project."))
    for k, (pct, dec) in enumerate(values):
        start, years = 1000.0 * (k + 1), 5 + k
        rows.append(item("pct_to_dec", "growth_two_percents", t,
                         f"Forecast the growth of {num(start)} dollars over {years} years assuming a yearly growth rate of {pct}. Use 3% as the inflation rate for comparison.",
                         dict(rate=dec, start_amount=start, years=years), ["rate"], ["start_amount", "years"]))
    t = tool("zzprobe_tax_estimate", "Estimates the income tax due on a taxable amount.",
             ("rate", "float", "Tax rate as a decimal fraction (for example, 0.2 for 20 percent)."),
             ("amount", "float", "Taxable amount in dollars."))
    for k, (word, dec) in enumerate([("20", 0.2), ("7", 0.07), ("13.5", 0.135), ("45", 0.45), ("0.8", 0.008), ("2", 0.02)]):
        amount = 30000.0 + 2500 * k
        rows.append(item("pct_to_dec", "tax_word_percent", t,
                         f"Estimate the tax on {num(amount)} dollars at a rate of {word} percent. The filer lives in postcode {10000 + 137 * k}.",
                         dict(rate=dec, amount=amount), ["rate"], ["amount"]))
    return rows


@op("dec_to_pct", "小数 → 百分数数值（请求写 0.02，字段要 2）")
def dec_to_pct():
    rows = []
    t = tool("zzprobe_interest_table", "Builds a yearly interest breakdown for a deposit.",
             ("rate_percent", "float", "Annual rate expressed in percent (a rate of 0.05 should be entered as 5)."),
             ("principal", "float", "Deposit amount in dollars."),
             ("years", "int", "Number of years to break down."))
    for k, (dec, pct) in enumerate([(0.02, 2.0), (0.05, 5.0), (0.125, 12.5), (0.005, 0.5), (0.075, 7.5), (1.0, 100.0), (0.3, 30.0)]):
        principal, years = 5000.0 * (k + 1), 14 + k          # 年数避开百分数取值（2 / 5 / 12.5 / 0.5 / 7.5 / 100 / 30）
        rows.append(item("dec_to_pct", "deposit", t,
                         f"The ledger stores the yearly rate as {num(dec)}. Build an interest table for a deposit of {num(principal)} dollars over {years} years.",
                         dict(rate_percent=pct, principal=principal, years=years), ["rate_percent"], ["principal", "years"]))
    t = tool("zzprobe_battery_report", "Summarises the health of a battery pack.",
             ("wear_percent", "float", "Capacity loss in percent (a loss of 0.04 should be entered as 4)."),
             ("cycles", "int", "Number of charge cycles recorded."))
    for k, (dec, pct) in enumerate([(0.04, 4.0), (0.185, 18.5), (0.6, 60.0), (0.125, 12.5)]):
        rows.append(item("dec_to_pct", "battery", t,
                         f"The monitor reports a capacity loss of {num(dec)}. Summarise the battery after {900 + 150 * k} cycles.",
                         dict(wear_percent=pct, cycles=900 + 150 * k), ["wear_percent"], ["cycles"]))
    return rows


@op("scale_1000", "千倍换算（2.5 千米 → 2500 米；2500 克 → 2.5 千克；分钟 / 小时换算）")
def scale_1000():
    rows = []
    t = tool("zzprobe_route_planner", "Plans a route for a given distance.",
             ("distance_m", "float", "Route length in meters."),
             ("waypoints", "int", "Number of waypoints along the route."))
    for k, (km, m) in enumerate([(2.5, 2500.0), (0.3, 300.0), (12.0, 12000.0), (1.275, 1275.0), (0.08, 80.0)]):
        rows.append(item("scale_1000", "km_to_m", t,
                         f"Plan a route of {num(km)} kilometers with {4 + k} waypoints, avoiding tolls above {5 + k} dollars.",
                         dict(distance_m=m, waypoints=4 + k), ["distance_m"], ["waypoints"]))
    t = tool("zzprobe_recipe_scaler", "Rescales a recipe to a different number of servings.",
             ("total_kg", "float", "Total weight of the batch in kilograms."),
             ("servings", "int", "Number of servings to produce."))
    for k, (g, kg) in enumerate([(2500, 2.5), (750, 0.75), (12000, 12.0), (450, 0.45), (1250, 1.25)]):
        rows.append(item("scale_1000", "g_to_kg", t,
                         f"Scale a batch that weighs {g} grams up to {2 + k} servings.",
                         dict(total_kg=kg, servings=2 + k), ["total_kg"], ["servings"]))
    t = tool("zzprobe_meeting_timer", "Starts a countdown for a meeting.",
             ("duration_seconds", "int", "Meeting length in seconds."),
             ("room", "str", "Name of the room the meeting is held in."))
    rooms = ["Aqua", "Beech", "Cedar", "Dune", "Elm"]
    for k, (minutes, sec) in enumerate([(1.5, 90), (2.0, 120), (0.5, 30), (7.25, 435), (20.0, 1200)]):
        rows.append(item("scale_1000", "min_to_s", t,
                         f"Start a {num(minutes)}-minute timer for the {rooms[k]} room.",
                         dict(duration_seconds=sec, room=rooms[k]), ["duration_seconds"], ["room"]))
    t = tool("zzprobe_shift_clock", "Records a work shift.",
             ("duration_minutes", "float", "Shift length in minutes."),
             ("worker", "str", "Name of the worker."))
    workers = ["Ines", "Jonas", "Kira", "Liam"]
    for k, (hours, minutes) in enumerate([(1.5, 90.0), (0.25, 15.0), (2.5, 150.0), (7.75, 465.0)]):
        rows.append(item("scale_1000", "h_to_min", t,
                         f"Log a shift of {num(hours)} hours for {workers[k]}.",
                         dict(duration_minutes=minutes, worker=workers[k]), ["duration_minutes"], ["worker"]))
    return rows


@op("ratio_nonround", "非整数比例换算（英里→千米、千克→磅、摄氏→华氏；换算式写在字段说明里）")
def ratio_nonround():
    rows = []
    t = tool("zzprobe_trip_distance", "Converts a driving distance for a trip log.",
             ("distance_km", "float", "Trip distance in kilometers, rounded to two decimal places (1 mile = 1.60934 km)."),
             ("elevation_ft", "int", "Total elevation gain in feet."))
    for k, (miles, km) in enumerate([(5, 8.05), (10, 16.09), (3.2, 5.15), (42, 67.59), (0.6, 0.97), (26.2, 42.16)]):
        rows.append(item("ratio_nonround", "mile_to_km", t,
                         f"My drive is {num(miles)} miles long with an elevation gain of {300 + 55 * k} feet.",
                         dict(distance_km=km, elevation_ft=300 + 55 * k), ["distance_km"], ["elevation_ft"]))
    t = tool("zzprobe_shipping_label", "Prints a shipping label for a parcel.",
             ("weight_lb", "float", "Parcel weight in pounds, rounded to two decimal places (1 kg = 2.20462 lb)."),
             ("postcode", "str", "Delivery postcode exactly as given."))
    for k, (kg, lb) in enumerate([(10, 22.05), (2.5, 5.51), (72, 158.73), (0.4, 0.88), (500, 1102.31)]):
        rows.append(item("ratio_nonround", "kg_to_lb", t,
                         f"Ship a {num(kg)} kilogram parcel to postcode {10001 + 431 * k}.",
                         dict(weight_lb=lb, postcode=str(10001 + 431 * k)), ["weight_lb"], ["postcode"]))
    t = tool("zzprobe_thermostat", "Sets a thermostat target.",
             ("temp_f", "float", "Target temperature in degrees Fahrenheit (F = C * 1.8 + 32)."),
             ("room", "str", "Room to adjust."))
    rooms = ["hall", "attic", "basement", "garage", "kitchen", "studio"]
    for k, (c, f) in enumerate([(25, 77.0), (37, 98.6), (0, 32.0), (-10, 14.0), (18.5, 65.3), (100, 212.0)]):
        rows.append(item("ratio_nonround", "c_to_f", t,
                         f"Set the thermostat to {num(c)} degrees Celsius in the {rooms[k]}.",
                         dict(temp_f=f, room=rooms[k]), ["temp_f"], ["room"]))
    return rows


@op("arith_pair", "两数四则（相加、相减、相乘）")
def arith_pair():
    rows = []
    t = tool("zzprobe_timesheet", "Submits a weekly timesheet.",
             ("total_hours", "float", "Total hours worked, as a decimal number."),
             ("project", "str", "Project code exactly as given."))
    projects = ["AL-10", "BE-22", "CX-31", "DQ-48"]
    for k, (a, b, s) in enumerate([(3.5, 4.25, 7.75), (2.0, 6.5, 8.5), (1.75, 2.5, 4.25), (5.2, 3.9, 9.1)]):
        rows.append(item("arith_pair", "sum_hours", t,
                         f"I worked {num(a)} hours on Monday and {num(b)} hours on Tuesday for project {projects[k]}.",
                         dict(total_hours=s, project=projects[k]), ["total_hours"], ["project"]))
    t = tool("zzprobe_budget_tracker", "Reports the amount left in a budget.",
             ("remaining", "float", "Amount left in the budget in dollars."),
             ("month", "str", "Month the budget belongs to."))
    months = ["March", "April", "May"]
    for k, (budget, spent, left) in enumerate([(2500.0, 875.0, 1625.0), (10000.0, 3429.5, 6570.5), (500.0, 123.45, 376.55)]):
        rows.append(item("arith_pair", "budget_left", t,
                         f"My budget is {num(budget)} dollars and I have spent {num(spent)} so far in {months[k]}, with {6 + k} receipts.",
                         dict(remaining=left, month=months[k]), ["remaining"], ["month"]))
    t = tool("zzprobe_invoice_total", "Creates an invoice for a repeated line item.",
             ("total", "float", "Invoice total in dollars."),
             ("customer", "str", "Customer name exactly as written."))
    customers = ["Northwind Ltd", "Acme Corp", "Globex LLC"]
    for k, (n, price, total) in enumerate([(3, 19.99, 59.97), (12, 2.5, 30.0), (7, 14.25, 99.75)]):
        rows.append(item("arith_pair", "price_times_qty", t,
                         f"Create an invoice for {n} items at {num(price)} dollars each for {customers[k]}.",
                         dict(total=total, customer=customers[k]), ["total"], ["customer"]))
    return rows


@op("percent_of", "取百分比（15% of 2000 → 300）")
def percent_of():
    rows = []
    t = tool("zzprobe_discount_calc", "Computes the discount for a priced item.",
             ("discount_amount", "float", "Discount amount in dollars."),
             ("color", "str", "Color variant chosen by the customer."))
    colors = ["red", "blue", "green", "black", "white"]
    for k, (p, price, amount) in enumerate([(15.0, 2000.0, 300.0), (25.0, 80.0, 20.0), (7.5, 400.0, 30.0), (10.0, 59.9, 5.99), (30.0, 45.0, 13.5)]):
        rows.append(item("percent_of", "discount", t,
                         f"Take {num(p)} percent off the price of {num(price)} dollars for the {colors[k]} model.",
                         dict(discount_amount=amount, color=colors[k]), ["discount_amount"], ["color"]))
    t = tool("zzprobe_tax_addon", "Computes the sales tax to add to an order.",
             ("tax_amount", "float", "Sales tax amount in dollars."),
             ("order_id", "str", "Order identifier exactly as given."))
    orders = ["SO-77", "SO-91", "SO-106"]
    for k, (p, subtotal, tax) in enumerate([(8.0, 1250.0, 100.0), (6.5, 200.0, 13.0), (9.25, 400.0, 37.0)]):
        rows.append(item("percent_of", "sales_tax", t,
                         f"Add {num(p)} percent sales tax to a subtotal of {num(subtotal)} dollars for order {orders[k]}.",
                         dict(tax_amount=tax, order_id=orders[k]), ["tax_amount"], ["order_id"]))
    return rows


@op("date_compact", "日期重排（September 9, 2015 → 20150909；2015-09-09 → 09/09/2015）")
def date_compact():
    rows = []
    t = tool("zzprobe_archive_search", "Searches a newspaper archive by date.",
             ("date", "str", "Publication date in YYYYMMDD format."),
             ("edition", "str", "Edition name, for example English."))
    editions = ["English", "French", "German", "Spanish", "Dutch"]
    for k, (written, iso) in enumerate([("September 9, 2015", "20150909"), ("January 5, 2023", "20230105"), ("December 31, 1999", "19991231"),
                                        ("March 7, 2024", "20240307"), ("November 30, 2020", "20201130")]):
        rows.append(item("date_compact", "to_yyyymmdd", t,
                         f"Find archive entries from {written} in the {editions[k]} edition.",
                         dict(date=iso, edition=editions[k]), ["date"], ["edition"]))
    t = tool("zzprobe_report_export", "Exports a report starting from a given date.",
             ("start_date", "str", "Start date as MM/DD/YYYY."),
             ("department", "str", "Department that owns the report."))
    departments = ["Sales", "Legal", "R&D", "Support"]
    for k, (iso, us) in enumerate([("2015-09-09", "09/09/2015"), ("2023-01-05", "01/05/2023"), ("1999-12-31", "12/31/1999"), ("2024-03-07", "03/07/2024")]):
        rows.append(item("date_compact", "to_us", t,
                         f"Export the report starting {iso} for the {departments[k]} department.",
                         dict(start_date=us, department=departments[k]), ["start_date"], ["department"]))
    return rows


@op("case_norm", "大小写 / 格式规范化（→ 全小写、→ 大写、→ 连字符串）")
def case_norm():
    rows = []
    t = tool("zzprobe_geocode", "Looks up coordinates for a city.",
             ("city", "str", "City name in lowercase letters."),
             ("country", "str", "Country name exactly as written."))
    for k, (city, country) in enumerate([("Berlin", "Germany"), ("Buenos Aires", "Argentina"), ("New York", "USA"), ("São Paulo", "Brazil")]):
        rows.append(item("case_norm", "lower", t,
                         f"Geocode {city}, {country} for user {2040 + 3 * k}.",
                         dict(city=city.lower(), country=country), ["city"], ["country"]))
    t = tool("zzprobe_pokedex", "Lists the moves a Pokémon can learn.",
             ("name", "str", "Pokémon name in lowercase letters."),
             ("generation", "int", "Game generation number."))
    for k, name in enumerate(["Charmander", "Pikachu", "Mr. Mime"]):
        rows.append(item("case_norm", "lower_dotted", t,
                         f"List all moves that {name} can learn in generation {k + 1}.",
                         dict(name=name.lower(), generation=k + 1), ["name"], ["generation"]))
    t = tool("zzprobe_tag_maker", "Creates a tag for a content category.",
             ("slug", "str", "Slug: the words in lowercase and joined by hyphens instead of spaces."),
             ("priority", "int", "Priority level from 1 (highest) to 5 (lowest)."))
    for k, phrase in enumerate(["Climate Leaders", "Machine Learning", "Customer Success Stories"]):
        rows.append(item("case_norm", "slug", t,
                         f"Create a tag for the {phrase} category with priority {k + 1}.",
                         dict(slug=phrase.lower().replace(" ", "-"), priority=k + 1), ["slug"], ["priority"]))
    t = tool("zzprobe_flight_search", "Searches for flights arriving at an airport.",
             ("airport", "str", "IATA airport code in uppercase letters."),
             ("day", "str", "Departure day exactly as written."))
    days = ["Monday", "Friday", "Sunday"]
    for k, code in enumerate(["jfk", "lhr", "cdg"]):
        rows.append(item("case_norm", "upper", t,
                         f"Find flights to {code} next {days[k]}.",
                         dict(airport=code.upper(), day=days[k]), ["airport"], ["day"]))
    return rows


@op("copy_ctrl", "对照：直接抄写，请求里有形状相似的干扰信息")
def copy_ctrl():
    rows = []
    t = tool("zzprobe_account_lookup", "Fetches an account by its ID.",
             ("account_id", "int", "The account ID supplied by the user."),
             ("region", "str", "Server region, for example eu-west."))
    regions = ["eu-west", "us-east", "ap-south"]
    for k, (acc, sort, ref) in enumerate([(48213, 60112233, "RF-9981"), (90731, 60114455, "RF-4410"), (11520, 60219988, "RF-7736"),
                                          (73364, 60340012, "RF-1207"), (25698, 60451100, "RF-6052")]):
        rows.append(item("copy_ctrl", "among_numbers", t,
                         f"Look up account {acc}. The sort code is {sort} and the reference is {ref}; use the {regions[k % 3]} region.",
                         dict(account_id=acc, region=regions[k % 3]), [], ["account_id", "region"]))
    t = tool("zzprobe_customer_card", "Prepares a membership card for a customer.",
             ("customer", "str", "Full name of the customer exactly as written."),
             ("tier", "str", "Membership tier exactly as written."))
    for k, (name, no, tier) in enumerate([("Ada Lovelace", "M-4820", "Gold"), ("Max von Sydow", "M-7311", "Silver"),
                                          ("Ana María Torres", "M-2095", "Bronze"), ("O'Neil Carter", "M-5566", "Platinum")]):
        rows.append(item("copy_ctrl", "among_strings", t,
                         f"Prepare a card for {name}, membership number {no}, {tier} tier.",
                         dict(customer=name, tier=tier), [], ["customer", "tier"]))
    return rows


GENERATORS = [pct_to_dec, dec_to_pct, scale_1000, ratio_nonround, arith_pair, percent_of, date_compact, case_norm, copy_ctrl]


def assemble():
    """生成并编号；金标按 schema 字段顺序排列，转成与 DEV.jsonl 同构的行。"""
    rows, seen = [], collections.Counter()
    for fn in GENERATORS:
        for r in fn():
            op_id = r["_op"]
            seen[op_id] += 1
            order = list(r["tool"]["parameters"])
            rows.append(dict(query_id=f"zzprobe:{op_id}:{seen[op_id]:03d}", family_id=r["tool"]["name"], query=r["query"],
                             tool=r["tool"], arguments={f: r["gold"][f] for f in order if f in r["gold"]},
                             source="synthetic", split="BATTERY", generator="minimal_battery",
                             _op=op_id, _variant=r["_variant"], _targets=r["targets"], _controls=r["controls"]))
    return rows


def numbers_in(query):
    return [float(m.replace(",", "")) for m in _NUM.findall(query)]


def check(rows):
    problems = []
    for x in rows:
        res = S2.evaluate(json.dumps(x["arguments"], ensure_ascii=False), x["arguments"], x["tool"]["parameters"])
        if not res["semantic"]:
            problems.append((x["query_id"], "金标文本按 v2.1 评分不为对", res))
        for f in x["_targets"]:
            v = x["arguments"][f]
            if isinstance(v, bool) or not isinstance(v, (int, float, str)):
                problems.append((x["query_id"], f"操作字段 {f} 的金标类型未处理: {type(v).__name__}", ""))
            elif isinstance(v, str):
                if v in x["query"]:
                    problems.append((x["query_id"], f"操作字段 {f} 的金标字符串 {v!r} 原样出现在请求里", x["query"]))
            elif any(abs(n - v) <= 1e-9 * max(1.0, abs(v)) for n in numbers_in(x["query"])):
                problems.append((x["query_id"], f"操作字段 {f} 的金标数值 {v} 原样出现在请求里", x["query"]))
        for f in x["_controls"]:
            v = x["arguments"][f]
            ok = str(v) in x["query"] if isinstance(v, str) else any(
                abs(n - v) <= 1e-9 * max(1.0, abs(v)) for n in numbers_in(x["query"]))
            if not ok:
                problems.append((x["query_id"], f"对照字段 {f} 的金标 {v!r} 没有出现在请求里", x["query"]))
        if "note" in x["arguments"]:
            problems.append((x["query_id"], "应省略的 note 出现在金标里", ""))
    return problems


def main(show=0):
    rows = assemble()
    problems = check(rows)
    meta = collections.OrderedDict()
    for x in rows:
        m = meta.setdefault(x["_op"], dict(title=TITLES[x["_op"]], items=0, variants=collections.OrderedDict()))
        m["items"] += 1
        m["variants"][x["_variant"]] = m["variants"].get(x["_variant"], 0) + 1
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/BATTERY.jsonl", "w", encoding="utf-8") as fo:
        for x in rows:
            fo.write(json.dumps(x, ensure_ascii=False) + "\n")
    json.dump(dict(note="底座操作体检集（合成、未见工具）。每题另有一个应省略的可选字段 note。", n=len(rows),
                   ops={k: dict(title=v["title"], items=v["items"], variants=v["variants"]) for k, v in meta.items()}),
              open(f"{OUT}/BATTERY_META.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(rows)} 题，{len(meta)} 个操作，{len({x['tool']['name'] for x in rows})} 个合成工具")
    for k, v in meta.items():
        print(f"  {k:15s} {v['items']:3d} 题  {v['title']}  变体 {dict(v['variants'])}")
    print(f"自检问题：{len(problems)}")
    for p in problems:
        print("  ", p)
    if show:
        from operation_pyramid import items as ITEMS
        for x in rows[:show]:
            print("\n" + ITEMS.PROMPT.format(name=x["tool"]["name"], description=x["tool"]["description"],
                                             params=ITEMS.serialize_schema(x["tool"]["parameters"]), query=x["query"]))
            print("金标:", json.dumps(x["arguments"], ensure_ascii=False))
    return len(problems)


if __name__ == "__main__":
    n = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 0
    raise SystemExit(1 if main(n) else 0)
