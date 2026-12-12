"""D4（证据绑定修复）结果分析（本地，无 GPU；评分口径 v2.1）。

输入：data/OP16_BIND/ 下的
  PROBE/PROBE.json；{S种子_臂_变体}/{L,P,O,G}_DEV.jsonl、B1.json、BIND.json、SENS.json；I1 基线补格 S*_I1/G_DEV.jsonl
对照：data/OP15_I1_LOCAL/{S种子_臂}/{L,P,O}_DEV.jsonl（I1 原评测，这里按 v2.1 重评；G 格取基线补格）
输出：data/OP16_BIND/D4_ANALYSIS.json，并按预注册门槛（docs/D4_BIND_REPAIR_ZH.md §五）逐项打印：
  1) 探针        六格的证据跨度质量（训练流样本 / DEV / 位置置零）与选定的预阶段配置
  2) G1 绑定形成 各 D4 run 的跨度质量、归一化熵、位置置零后的质量
  3) G2 读状态   金标路径上的 argmax 改变率（P / X / M / G）；自由解码 L − G、L − P
  4) G3 端到端   干净面板 L / O 对同臂 I1 基线；experts 对 shared 在含推断/变换/嵌套类字段的题上
  5) O 格逐类值错误   6) euclidean_distance   7) 门槛汇总
缺产物的 run 自动跳过（可在运行途中执行）。
"""
import collections
import json
import math
import os
import re
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
from operation_pyramid import scoring_v2 as S2
from operation_pyramid.taxonomy import classify_v2, query_numbers

DATA = ROOT + "/data"
D4 = os.environ.get("D4_ROOT") or DATA + "/OP16_BIND"      # 环境变量只用于拿冒烟产物试跑
I1 = DATA + "/OP15_I1_LOCAL"
CELLS = ("L", "P", "O", "G")
ORACLE = "VD"                    # 上限诊断变体：读出取金标证据跨度首 token，只作上限参照，不设门槛
EXPERT_CLASSES = ("infer_symbol", "infer_number", "nested_structure", "transform")
G1_MASS, G1_ENTROPY, G1_CONTENT = 0.50, 0.50, 0.25      # 跨度质量、归一化熵、位置置零后的跨度质量
G2_SENS, G2_FREE, G3_GAIN = 0.05, 1.0, 0.5              # argmax 改变率、L − G（百分点）、对 I1 基线的增量（百分点）
# I1 基线的金标路径敏感度（种子 1；D3 报告 §5.2）：状态位 argmax 改变率
I1_SENS = {"shared": dict(P=0.0011, X=0.0007, M=0.0028, G=0.0035),
           "experts": dict(P=0.0067, X=0.0065, M=0.0053, G=0.0082)}


def rows_of(path):
    if not os.path.exists(path):
        return None
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        out[r["query_id"]] = r
    return out


def load_cells(run_dir):
    return {c: rows_of(f"{run_dir}/{c}_DEV.jsonl") for c in CELLS}


def json_of(path):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def run_dirs(root):
    """run 目录名：S<种子>_<臂>[_<变体>]（D4 的变体 run、I1 基线补格与 I1 原评测共用这个形状）。"""
    return sorted(d for d in os.listdir(root)
                  if re.fullmatch(r"S\d+_(shared|experts)(_V[A-Z]|_I1)?", d) and os.path.isdir(f"{root}/{d}"))


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def mcnemar(b, c):
    """逐题配对：b = A 对 B 错，c = A 错 B 对；双侧精确二项 p。"""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def num(x, nd=3, nones="-"):
    return f"{x:.{nd}f}" if x is not None else nones


def main():
    gold = {json.loads(l)["query_id"]: json.loads(l) for l in open(DATA + "/CYCLE3_DATA/DEV.jsonl", encoding="utf-8")}
    judge = json.load(open(DATA + "/CYCLE3_DATA/DEV_JUDGMENT.json", encoding="utf-8"))
    clean = {q for q, j in judge.items() if j["keep"]}
    core = {q for q in clean if not judge[q]["knowledge"] and not judge[q]["unit_undeclared"]}

    def field_classes(rec):
        qnums = query_numbers(rec["query"])
        return [(classify_v2(f, v, spec, rec["query"], qnums), f)
                for f, v in rec["arguments"].items() if isinstance(spec := rec["tool"]["parameters"].get(f, {}), dict)]

    classes = {q: field_classes(rec) for q, rec in gold.items()}
    expert_items = {q for q, cs in classes.items() if any(c in EXPERT_CLASSES for c, _ in cs)}
    euclid = {q for q, rec in gold.items() if rec["tool"]["name"] == "euclidean_distance"}
    out = dict(panels=dict(full=len(gold), clean=len(clean), core=len(core), expert_items=len(expert_items)))
    print(f"面板：全量 {len(gold)} / 干净 {len(clean)} / 核心 {len(core)}；含推断/变换/嵌套类字段的题 {len(expert_items)}")

    # 读入并按 v2.1 重评；I1 基线补格（G）并入同名 I1 run
    raw = {("D4", d): load_cells(f"{D4}/{d}") for d in run_dirs(D4)}
    for d in run_dirs(I1):
        raw[("I1", d)] = load_cells(f"{I1}/{d}")
    for (kind, d), cells in list(raw.items()):
        if kind == "D4" and d.endswith("_I1"):
            raw[("I1", d[:-3])].update({c: r for c, r in cells.items() if r})
    raw = {k: v for k, v in raw.items() if not (k[0] == "D4" and k[1].endswith("_I1"))}

    def rescore(cells):
        return {c: {q: int(S2.evaluate(r["text"], gold[q]["arguments"], gold[q]["tool"]["parameters"])["semantic"])
                    for q, r in rows.items()} for c, rows in cells.items() if rows}

    tables = {k: rescore(v) for k, v in raw.items()}
    out["cells"] = {f"{k}:{d}": sorted(c) for (k, d), c in tables.items()}
    print("各 run 已有评测格：", json.dumps(out["cells"], ensure_ascii=False))

    def rate(table, ids=None):
        keys = [q for q in table if ids is None or q in ids]
        return dict(n=len(keys), rate=sum(table[q] for q in keys) / max(1, len(keys)) * 100)

    def paired(a, b, ids=None):
        keys = [q for q in a if q in b and (ids is None or q in ids)]
        win = sum(1 for q in keys if a[q] and not b[q])
        lose = sum(1 for q in keys if not a[q] and b[q])
        return dict(win=win, lose=lose, p=mcnemar(win, lose))

    def names(kind):
        return sorted(d for (k, d) in tables if k == kind)

    # ------------------------------------------------------------ 1) 探针
    print("\n1) 探针（只训绑定；抄写类字段的证据跨度质量，uniform = 均匀基线）")
    probe = json_of(f"{D4}/PROBE/PROBE.json")
    out["probe"] = None
    if probe:
        print(f"  {probe['steps']} 步，lr {probe['lr']}；训练集 {probe['train_items']} 题，其中没有绑定目标的 {probe['items_without_target']} 题；"
              f"原参数化逐头算式对冻结 evidence 的最大绝对差 {probe['orig_reproduces_evidence_max_abs_diff']:.2e}")
        head = f"  {'格':40s} {'训练流 初→末':>14s} {'DEV 初→末':>14s} {'DEV 位置置零':>10s} {'DEV 熵':>7s} {'DEV 自己份额':>10s} {'τ':>7s}"
        print(head)
        out["probe"] = dict(steps=probe["steps"], lr=probe["lr"], cells={}, b1_config=probe.get("b1_config"))
        for c in probe["cells"]:
            h = c["history"]
            tr0, tr1, d0, d1 = h[0]["train_sample"], h[-1]["train_sample"], h[0]["dev"], h[-1]["dev"]
            nopos = (h[-1].get("dev_nopos") or {}).get("mass")
            out["probe"]["cells"][c["name"]] = dict(
                train_mass=[tr0["mass"], tr1["mass"]], dev_mass=[d0["mass"], d1["mass"]], dev_uniform=d1["uniform"],
                dev_entropy=d1["entropy"], dev_own_share=d1["own_share_among_spans"], dev_nopos_mass=nopos,
                tau=c["tau"], n_params=c["n_params"],
                history=[dict(step=r["step"], train_loss=r["train_loss"], dev=r["dev"]["mass"],
                              dev_nopos=(r.get("dev_nopos") or {}).get("mass"), train=r["train_sample"]["mass"]) for r in h])
            print(f"  {c['name']:40s} {tr0['mass']:6.3f}→{tr1['mass']:6.3f}   {d0['mass']:6.3f}→{d1['mass']:6.3f}   "
                  f"{num(nopos):>10s}  {d1['entropy']:7.3f}  {num(d1['own_share_among_spans']):>10s}  {num(c['tau'], 2):>7s}")
        print("  DEV 跨度质量随步数：")
        for name, c in out["probe"]["cells"].items():
            print(f"    {name:40s} " + "  ".join(f"{r['step']}:{r['dev']:.3f}" for r in c["history"]))
        print("  选定的预阶段配置：", json.dumps(probe.get("b1_config"), ensure_ascii=False))
    else:
        print("  尚无 PROBE.json")

    # ------------------------------------------------------------ 2) G1
    print(f"\n2) G1 绑定形成（BIND.json，DEV；通过线：跨度质量 ≥ {G1_MASS}、归一化熵 ≤ {G1_ENTROPY}；位置置零后 ≥ {G1_CONTENT} 才算靠内容）")
    out["g1"] = {}
    for d in names("D4"):
        b = json_of(f"{D4}/{d}/BIND.json")
        if not b:
            continue
        s, cf = b["stats"], b.get("copy_fields") or {}
        hist = (json_of(f"{D4}/{d}/B1.json") or {})
        row = dict(mass=s["mass_copy"]["mean"], entropy=s["norm_entropy"]["mean"], uniform=s["uniform_baseline_copy"]["mean"],
                   nopos_mass=(cf.get("without_pos") or {}).get("mass"), tau=cf.get("tau"), n=s["mass_copy"]["n"],
                   fields=b["fields"], att_cos_across_fields=s["att_cos_across_fields"]["mean"],
                   b1=[dict(step=r["step"], dev=r["dev"]["mass"], dev_nopos=(r.get("dev_nopos") or {}).get("mass"),
                            train=r["train_sample"]["mass"]) for r in hist.get("history") or []],
                   b1_config=hist.get("config"))
        for k, v in (("first", "first_mass"), ("argmax_in_span", "argmax_in_span"), ("own_share", "own_share_among_spans")):
            row[k] = s[v]["mean"] if v in s and s[v].get("n") else None
        row["pass"] = bool(row["mass"] >= G1_MASS and row["entropy"] <= G1_ENTROPY)
        row["pass_content"] = bool(row["nopos_mass"] is None or row["nopos_mass"] >= G1_CONTENT)
        out["g1"][d] = row
        verdict = "通过" if row["pass"] else "不过"
        if row["pass"] and not row["pass_content"]:
            verdict += "（靠位置）"
        elif row["pass"]:
            verdict += "（内容）"
        if d.endswith("_" + ORACLE):
            row["pass"] = row["pass_content"] = None
            verdict = "上限诊断（按构造）"
        print(f"  {d:26s} 质量 {row['mass']:.3f}（均匀 {row['uniform']:.3f}）  熵 {row['entropy']:.3f}  位置置零 "
              f"{num(row['nopos_mass'])}  首 token {num(row['first'])}  argmax 在跨度内 {num(row['argmax_in_span'])}  "
              f"自己份额 {num(row['own_share'])}  字段间余弦 {row['att_cos_across_fields']:.3f}  τ {num(row['tau'], 2)}  → {verdict}")
        if row["b1"]:
            print("       预阶段 DEV 质量（步:质量/位置置零）：" + "  ".join(
                f"{r['step']}:{r['dev']:.3f}" + (f"/{r['dev_nopos']:.3f}" if r["dev_nopos"] is not None else "") for r in row["b1"])
                + f"   配置 {json.dumps(row['b1_config'], ensure_ascii=False)}")
    out["g1"]["I1_baseline"] = 0.126          # D3 报告 §5.3：I1 四 run 0.126–0.127，熵 0.994
    print("  I1 基线（D3）：质量 0.126（均匀 0.104），熵 0.994")

    # ------------------------------------------------------------ 3) G2
    print(f"\n3) G2 解码器读状态（(a) 门槛：G 模式 argmax 改变率 ≥ {G2_SENS*100:.0f}%；(b) 门槛：全量 L − G ≥ {G2_FREE}pp）")
    out["g2"] = {}
    for d in names("D4"):
        sens = json_of(f"{D4}/{d}/SENS.json")
        if sens:
            agg = sens["agg"]
            arm = d.split("_")[1]
            row = {m: dict(disagree=agg[f"all_{m}"]["disagree_rate"], delta_hit=agg[f"all_{m}"]["delta_hit"],
                           positions=agg[f"all_{m}"]["state_positions"],
                           items_hit_changed=agg[f"all_{m}"]["items_gold_hit_changed"]) for m in "PXMG"}
            out["g2"].setdefault(d, {})["sens"] = row
            out["g2"][d]["pass_a"] = row["G"]["disagree"] >= G2_SENS
            print(f"  {d:26s} (a) 金标路径 argmax 改变率（抽样 {sens['sample']} 题）：" + "  ".join(
                f"{m} {row[m]['disagree']*100:5.2f}%（I1 {I1_SENS[arm][m]*100:.2f}%）" for m in "PXMG")
                + f"   首个值 token 金标命中变化 G {row['G']['delta_hit']:+d} / P {row['P']['delta_hit']:+d}"
                + f"   → {'通过' if out['g2'][d]['pass_a'] else '不过'}")
    print("  (b) 自由解码 L − G、L − P（百分点，全量 / 干净；配对 +L对G错/−L错G对）")
    for kind, d in sorted(tables):
        t = tables[(kind, d)]
        row = {}
        for c in ("G", "P"):
            if "L" in t and c in t:
                entry = {}
                for name, ids in (("full", None), ("clean", clean)):
                    l, x = rate(t["L"], ids)["rate"], rate(t[c], ids)["rate"]
                    entry[name] = dict(L=l, cell=x, diff=l - x, **paired(t["L"], t[c], ids))
                entry["invalid_L"] = sum(1 for r in raw[(kind, d)]["L"].values() if not r["result"]["valid"])
                entry["invalid_cell"] = sum(1 for r in raw[(kind, d)][c].values() if not r["result"]["valid"])
                row["L_minus_" + c] = entry
        if row:
            out["g2"].setdefault(d, {})["free"] = row
            if kind == "I1":
                out["g2"][d]["baseline"] = True
            parts = []
            for c in ("G", "P"):
                if "L_minus_" + c in row:
                    e = row["L_minus_" + c]
                    parts.append(f"  L−{c} {e['full']['diff']:+6.2f} / {e['clean']['diff']:+6.2f}（+{e['full']['win']}/−{e['full']['lose']}；"
                                 f"无效 {e['invalid_cell'] - e['invalid_L']:+d}）")
            print(f"  {kind}:{d:22s}" + "".join(parts))
    for d in names("D4"):
        if d in out["g2"] and "free" in out["g2"][d] and "L_minus_G" in out["g2"][d]["free"]:
            f = out["g2"][d]["free"]["L_minus_G"]
            e = f["full"]
            ok = e["diff"] >= G2_FREE and (f["invalid_cell"] - f["invalid_L"]) <= e["win"] / 3
            out["g2"][d]["pass_b"] = bool(ok)
            out["g2"][d]["invalid_delta"] = f["invalid_cell"] - f["invalid_L"]

    # ------------------------------------------------------------ 4) G3
    print(f"\n4) G3 端到端（干净面板 v2.1；门槛：L 或 O 对同臂 I1 两种子均值 ≥ +{G3_GAIN}pp）")
    out["g3"] = {}
    for d in names("D4"):
        t = tables[("D4", d)]
        seed, arm = d.split("_")[:2]
        both = [x for x in names("I1") if x.split("_", 1)[1] == arm and "O" in tables[("I1", x)]]
        row = {}
        for c in ("L", "O"):
            if c not in t:
                continue
            e = dict(d4=rate(t[c], clean)["rate"], d4_full=rate(t[c], None)["rate"], d4_core=rate(t[c], core)["rate"],
                     invalid=sum(1 for r in raw[("D4", d)][c].values() if not r["result"]["valid"]))
            if both:
                e["base_mean"] = mean(rate(tables[("I1", x)][c], clean)["rate"] for x in both)
                e["delta_mean"] = e["d4"] - e["base_mean"]
            if seed + "_" + arm in names("I1") and c in tables[("I1", seed + "_" + arm)]:
                e["base_seed"] = rate(tables[("I1", seed + "_" + arm)][c], clean)["rate"]
                e["delta_seed"] = e["d4"] - e["base_seed"]
                e.update(paired(t[c], tables[("I1", seed + "_" + arm)][c], clean))
            row[c] = e
        if "L" in t and "O" in t:
            row["expert_items"] = {c: rate(t[c], expert_items)["rate"] for c in ("L", "O")}
        row["all_copy_items"] = {c: rate(t[c], set(gold) - expert_items)["rate"] for c in ("L", "O") if c in t}
        out["g3"][d] = row
        for c in ("L", "O"):
            if c in row:
                e = row[c]
                print(f"  {d:26s} {c}  干净 {e['d4']:.2f}（全量 {e['d4_full']:.2f} / 核心 {e['d4_core']:.2f}；无效 {e['invalid']}）"
                      + (f"  I1 两种子 {e['base_mean']:.2f}（{e['delta_mean']:+.2f}）" if "base_mean" in e else "")
                      + (f"  同种子 {e['base_seed']:.2f}（{e['delta_seed']:+.2f}；+{e['win']}/−{e['lose']}，p={e['p']:.3g}）"
                         if "base_seed" in e else ""))
        if "expert_items" in row:
            print(f"  {'':26s} 含推断/变换/嵌套类字段的题（n={len(expert_items)}）L {row['expert_items']['L']:.2f}  O {row['expert_items']['O']:.2f}"
                  f"   其余题 L {row['all_copy_items']['L']:.2f}  O {row['all_copy_items']['O']:.2f}")
        gains = [row[c].get("delta_mean") for c in ("L", "O") if c in row]
        if d.endswith("_" + ORACLE):
            row["pass"] = None                               # 上限诊断：只报数，不判过线
            print(f"  {'':26s} → 上限诊断（不设门槛）")
        elif any(g is not None for g in gains):
            row["pass"] = max(g for g in gains if g is not None) >= G3_GAIN
            print(f"  {'':26s} → {'通过' if row['pass'] else '不过'}")
    for d, row in sorted(out["g3"].items()):                  # 上限（VD）减主实验（VB）：绑定质量与读出上的剩余差距
        peer = d[:-len(ORACLE)] + "VB" if d.endswith("_" + ORACLE) else None
        if peer is None or ("D4", peer) not in tables:
            continue
        for c in ("L", "O"):
            if c in tables[("D4", peer)] and c in row:
                cmp = paired(tables[("D4", d)][c], tables[("D4", peer)][c], clean)
                diff = row[c]["d4"] - out["g3"][peer][c]["d4"]
                print(f"  {peer:26s} {c}  上限（VD）− 主实验（VB），干净面板 {diff:+.2f}"
                      f"（VD 对 VB +{cmp['win']}/−{cmp['lose']}，p={cmp['p']:.3g}）")
                out["g3"][d].setdefault("ceiling_minus_VB", {})[c] = dict(diff=diff, **cmp)
    print("  I1 基线（干净面板）：")
    for x in names("I1"):
        t = tables[("I1", x)]
        print(f"    {x:24s} " + "  ".join(f"{c} {rate(t[c], clean)['rate']:.2f}" for c in ("L", "P", "O", "G") if c in t))
    for arm in ("shared", "experts"):
        e = mean(tables[("I1", x)]["O"][q] for x in names("I1") if x.endswith("_" + arm) for q in expert_items)
        if e is not None:
            out.setdefault("baseline_expert_items", {})[arm] = dict(O=e * 100, n=len(expert_items) * sum(
                1 for x in names("I1") if x.endswith("_" + arm)))

    # ------------------------------------------------------------ 5) O 格逐类值错误
    print("\n5) O 格逐类值错误（干净面板；金标字段的 taxonomy 类别）")
    out["o_class"] = {}
    for kind, d in sorted(tables):
        rows = raw[(kind, d)]["O"]
        if not rows:
            continue
        wrong = collections.Counter()
        for q, r in rows.items():
            if q not in clean:
                continue
            gen = S2.parse_output(r["text"]) or {}
            for cls, f in classes[q]:
                if not (f in gen and S2.norm_eq(gen[f], gold[q]["arguments"][f])):
                    wrong[cls] += 1
        out["o_class"][f"{kind}:{d}"] = dict(total=sum(wrong.values()), wrong=dict(wrong))
        print(f"  {kind}:{d:22s} 错值字段 {sum(wrong.values()):4d}  "
              + "  ".join(f"{k} {v}" for k, v in sorted(wrong.items(), key=lambda x: -x[1])))

    # ------------------------------------------------------------ 6) euclidean_distance
    print(f"\n6) euclidean_distance（{len(euclid)} 题；D3 里 I1 experts 臂的首 token 失败模式）")
    out["euclidean"] = {}
    for kind, d in sorted(tables):
        row = {c: rate(tables[(kind, d)][c], euclid) for c in ("L", "O") if c in tables[(kind, d)]}
        if row:
            out["euclidean"][f"{kind}:{d}"] = {c: v["rate"] for c, v in row.items()}
            print(f"  {kind}:{d:22s} " + "  ".join(f"{c} {v['rate']:.1f}%" for c, v in row.items()))

    # ------------------------------------------------------------ 7) 门槛汇总
    out["gates"] = {d: dict(G1=out["g1"].get(d, {}).get("pass"), G1_content=out["g1"].get(d, {}).get("pass_content"),
                            G2a=out["g2"].get(d, {}).get("pass_a"), G2b=out["g2"].get(d, {}).get("pass_b"),
                            G3=out["g3"].get(d, {}).get("pass")) for d in names("D4")}
    print("\n7) 门槛汇总：", json.dumps(out["gates"], ensure_ascii=False))
    json.dump(out, open(D4 + "/D4_ANALYSIS.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
