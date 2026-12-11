"""D3 结果解读前的混杂核查（本地，无 GPU，只读回收的输出）。与 i1_analysis.py 互补：
  1) L 对同种子冻结 F / A 的逐题配对翻转（McNemar），O 对冻结 O 同理
  2) 干预格的下降拆成"无效输出"与"值错"两部分
  3) perm 对单字段工具是恒等变换 → 干预差与文本同一率限定在 schema 字段数 >= 2 的题上重算
  4) L 对冻结 F 的逐类值错误（缺失 / 在而错），检验 experts 臂在 infer / transform 类是否超过 shared
  5) O 格残余失败的家族集中度（解释逐类错值字段数的 run 间波动）
  6) 评分敏感性：description 里声明的默认值（schema 无 default 键）也按"显式填充 ≡ 省略"处理时，各格分数与 L − F、O − O 的变化
输出：data/OP15_I1_LOCAL/I1_DIAGNOSTICS.json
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
I1 = DATA + "/OP15_I1_LOCAL"
OLD = DATA + "/OP13_MULTI_SEED"
RUNS = ("S20270211_shared", "S20270211_experts", "S20270225_shared", "S20270225_experts")
INT_RUNS = ("S20270211_shared", "S20270211_experts")
CLASSES = ("base_copy", "infer_symbol", "infer_number", "nested_structure", "transform", "default_omit")


def mcnemar(b, c):
    """逐题配对：b = 前者对后者错，c = 反之；双侧精确二项 p。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def text_of(r):
    return r["stream"]["text"] if "stream" in r else r["text"]


def main():
    gold = {json.loads(l)["query_id"]: json.loads(l) for l in open(DATA + "/CYCLE3_DATA/DEV.jsonl", encoding="utf-8")}
    judge = json.load(open(DATA + "/CYCLE3_DATA/DEV_JUDGMENT.json", encoding="utf-8"))
    clean = {q for q, j in judge.items() if j["keep"]}
    core = {q for q in clean if not judge[q]["knowledge"] and not judge[q]["unit_undeclared"]}
    nfields = {q: len(rec["tool"]["parameters"]) for q, rec in gold.items()}
    multi = {q for q in gold if nfields[q] >= 2}
    cls_of = {}
    for q, rec in gold.items():
        qnums = query_numbers(rec["query"])
        cls_of[q] = [classify_v2(f, v, rec["tool"]["parameters"].get(f, {}), rec["query"], qnums)
                     for f, v in rec["arguments"].items() if isinstance(rec["tool"]["parameters"].get(f, {}), dict)]
    infer_like = {c for c in CLASSES if c != "base_copy"}
    out = {}
    trunc = collections.Counter()

    def load(path, rescore):
        rows = {}
        for l in open(path, encoding="utf-8"):
            r = json.loads(l)
            rec = gold[r["query_id"]]
            text = text_of(r)
            trunc[path.split("/")[-2] + "/" + path.split("/")[-1][:1]] += int(len(text) >= 600)
            ok = int(S2.evaluate(text, rec["arguments"], rec["tool"]["parameters"])["semantic"]) if rescore \
                else int(r["result"]["semantic"])
            rows[r["query_id"]] = dict(ok=ok, text=text, valid=int(r["result"]["valid"]) if not rescore else None)
        return rows

    i1, fz = {}, {}
    for run in RUNS:
        i1[run] = {c: load(f"{I1}/{run}/{c}_DEV.jsonl", False) for c in "LZPNO" if os.path.exists(f"{I1}/{run}/{c}_DEV.jsonl")}
        fz[run] = {c: load(f"{OLD}/{run}/{fn}", True) for c, fn in (("A", "FINAL_DEV.jsonl"), ("F", "F_DEV.jsonl"),
                                                                   ("O", "PLAN_O_DEV.jsonl"))}

    print(f"子集：全量 {len(gold)}  干净 {len(clean)}  核心 {len(core)}  schema 字段数>=2 的题 {len(multi)}"
          f"（干净内 {len(multi & clean)}）")
    print(f"截断到 600 字符的输出数：{dict(trunc) if trunc else 0}")

    # 1) 逐题配对
    print("\n1) 逐题配对（v2 语义正确；赢 = 前者对后者错）")
    out["paired"] = {}
    for sub, ids in (("全量", set(gold)), ("干净", clean)):
        for a, b, la, lb in (("L", "F", "I1", "冻结"), ("L", "A", "I1", "冻结"), ("O", "O", "I1", "冻结"),
                             ("F", "A", "冻结", "冻结")):
            tot = [0, 0, 0, 0]
            line = []
            for run in RUNS:
                if a not in i1[run] and la == "I1":
                    continue
                x = i1[run][a] if la == "I1" else fz[run][a]
                y = fz[run][b] if lb == "冻结" else i1[run][b]
                win = sum(1 for q in ids if x[q]["ok"] and not y[q]["ok"])
                lose = sum(1 for q in ids if y[q]["ok"] and not x[q]["ok"])
                tot[0] += win; tot[1] += lose; tot[2] += sum(x[q]["ok"] for q in ids); tot[3] += len(ids)
                line.append(f"{run.split('_')[0][6:]}{'s' if run.endswith('shared') else 'e'} {win - lose:+4d}({win}/{lose},p={mcnemar(win, lose):.2f})")
            n_each = tot[3] // len(line)
            print(f"  [{sub}] {la}{a} 对 {lb}{b}：净 {tot[0] - tot[1]:+4d} 题 = {100 * (tot[0] - tot[1]) / tot[3]:+.2f}pp，"
                  f"合并 p={mcnemar(tot[0], tot[1]):.4f}   " + "  ".join(line))
            out["paired"][f"{sub}_{la}{a}_vs_{lb}{b}"] = dict(win=tot[0], lose=tot[1], net=tot[0] - tot[1],
                                                              pp=round(100 * (tot[0] - tot[1]) / tot[3], 2),
                                                              p_merged=round(mcnemar(tot[0], tot[1]), 4), runs=line)

    # 2) 干预格下降的拆分
    print("\n2) 干预格相对 L 的下降拆分（相对 L 正确的题）")
    out["anatomy"] = {}
    for run in INT_RUNS:
        L = i1[run]["L"]
        for c in "ZPN":
            X = i1[run][c]
            inv = sum(1 for q in L if L[q]["ok"] and not X[q]["valid"])
            val = sum(1 for q in L if L[q]["ok"] and X[q]["valid"] and not X[q]["ok"])
            gain = sum(1 for q in L if not L[q]["ok"] and X[q]["ok"])
            print(f"  {run:20s} {c}：无效输出 {sum(1 for q in X if not X[q]['valid']):4d}（L {sum(1 for q in L if not L[q]['valid'])}）"
                  f"  L 对 {c} 错 {inv + val:4d} = 无效 {inv:4d} + 值错 {val:4d}；{c} 对 L 对 {gain:3d}")
            out["anatomy"][f"{run}_{c}"] = dict(invalid=inv, value=val, gain=gain)

    # 3) 多字段限定 + 文本同一率
    print("\n3) schema 字段数>=2 的题上的干预差（perm 在这里才不是恒等变换）与文本逐字同一率")
    out["multi"] = {}
    for run in INT_RUNS:
        for sub, ids in (("全部", set(gold)), ("字段>=2", multi), ("字段=1", set(gold) - multi)):
            rate = {c: 100 * sum(i1[run][c][q]["ok"] for q in ids) / len(ids) for c in "LZPN"}
            same = {c: 100 * sum(i1[run][c][q]["text"] == i1[run]["L"][q]["text"] for q in ids) / len(ids) for c in "ZPN"}
            print(f"  {run:20s} [{sub:6s} n={len(ids):4d}] L−Z {rate['L'] - rate['Z']:+6.2f}  L−P {rate['L'] - rate['P']:+6.2f}"
                  f"  L−N {rate['L'] - rate['N']:+6.2f}   与 L 文本逐字相同：Z {same['Z']:5.1f}%  P {same['P']:5.1f}%  N {same['N']:5.1f}%")
            out["multi"][f"{run}_{sub}"] = dict(n=len(ids), rate=rate, L_minus={c: rate["L"] - rate[c] for c in "ZPN"}, same=same)

    # 4) L 对冻结 F 的逐类值错误（干净面板；缺失 / 在而错）与逐类题级正确率
    print("\n4) L 对冻结 F：干净面板上金标字段的逐类错值（缺失 / 在而错）与含该类字段之题的正确数")
    out["l_class"] = {}
    for run in RUNS:
        arm = run.split("_")[1]
        for cell, src in (("L", i1[run]["L"]), ("F", fz[run]["F"])):
            miss, wrong, fc = collections.Counter(), collections.Counter(), collections.Counter()
            item_ok = collections.Counter()
            item_n = collections.Counter()
            for q in clean:
                rec = gold[q]
                gen = S2.parse_output(src[q]["text"]) or {}
                for f, v, c in zip(rec["arguments"], rec["arguments"].values(), cls_of[q]):
                    fc[c] += 1
                    if f not in gen:
                        miss[c] += 1
                    elif not S2.norm_eq(gen[f], v):
                        wrong[c] += 1
                for c in set(cls_of[q]):
                    item_n[c] += 1
                    item_ok[c] += src[q]["ok"]
            tot = sum(miss.values()) + sum(wrong.values())
            out["l_class"][f"{run}_{cell}"] = dict(
                total=tot, miss=dict(miss), wrong=dict(wrong), fields=dict(fc),
                item_ok={c: [item_ok[c], item_n[c]] for c in item_n})
            print(f"  {run:20s} {cell}  错值字段 {tot:4d}（缺失 {sum(miss.values())}，在而错 {sum(wrong.values())}）  "
                  + "  ".join(f"{c[:9]} {miss[c] + wrong[c]}/{fc[c]}" for c in CLASSES if fc[c]))
            print(f"  {'':20s} {'':2s}  含该类字段之题正确数："
                  + "  ".join(f"{c[:9]} {item_ok[c]}/{item_n[c]}" for c in CLASSES if item_n[c]))
    print("  两 run 合计（同臂两种子相加）：")
    for arm in ("shared", "experts"):
        rs = [r for r in RUNS if r.endswith(arm)]
        for grp, cs in (("infer/transform/nested", ("infer_symbol", "infer_number", "nested_structure", "transform")),
                        ("base_copy", ("base_copy",))):
            row = []
            for cell in ("L", "F"):
                ok = sum(out["l_class"][f"{r}_{cell}"]["item_ok"][c][0] for r in rs for c in cs if c in out["l_class"][f"{r}_{cell}"]["item_ok"])
                n = sum(out["l_class"][f"{r}_{cell}"]["item_ok"][c][1] for r in rs for c in cs if c in out["l_class"][f"{r}_{cell}"]["item_ok"])
                w = sum(out["l_class"][f"{r}_{cell}"]["miss"].get(c, 0) + out["l_class"][f"{r}_{cell}"]["wrong"].get(c, 0)
                        for r in rs for c in cs)
                row.append(f"{cell} 题正确 {ok}/{n} 错值字段 {w}")
            print(f"    {arm:8s} {grp:24s} " + "   ".join(row))

    # L − F 按金标字段数 / 是否含非抄写类拆分（全量，四 run 合计）
    print("  L − F（四 run 合计，全量）按题型拆分：")
    out["l_by_shape"] = {}
    for name, pred in (("金标字段数=1", lambda q: len(gold[q]["arguments"]) == 1),
                       ("金标字段数=2", lambda q: len(gold[q]["arguments"]) == 2),
                       ("金标字段数>=3", lambda q: len(gold[q]["arguments"]) >= 3),
                       ("全部字段为 base_copy", lambda q: not (set(cls_of[q]) & infer_like)),
                       ("含 infer/transform/nested", lambda q: bool(set(cls_of[q]) & infer_like))):
        d = []
        for run in RUNS:
            ids = [q for q in gold if pred(q)]
            d.append((sum(i1[run]["L"][q]["ok"] for q in ids) - sum(fz[run]["F"][q]["ok"] for q in ids), len(ids)))
        print(f"    {name:24s} " + "  ".join(f"{v:+4d}/{n}" for v, n in d) + f"   合计 {sum(v for v, _ in d):+4d}/{sum(n for _, n in d)}")
        out["l_by_shape"][name] = d

    # 5) O 格残余失败的家族集中度（干净面板）
    print("\n5) O 格残余失败的家族集中度（干净面板）")
    out["o_family"] = {}
    for run in RUNS:
        for cell, src in (("I1", i1[run]["O"]), ("冻结", fz[run]["O"])):
            fam = collections.Counter(gold[q]["family_id"] for q in clean if not src[q]["ok"])
            top = fam.most_common()
            print(f"  {run:20s} {cell}  失败 {sum(fam.values()):3d} 题 / {len(fam):2d} 个家族；Top-5："
                  + ", ".join(f"{f[:28]}({n})" for f, n in top[:5]))
            out["o_family"][f"{run}_{cell}"] = dict(fails=sum(fam.values()), families=len(fam), top=top[:8])

    # 6) 评分敏感性：description 里声明的默认值（schema 无 default 键）是否也视为"显式填充 ≡ 省略"
    #    v2 的程序层只认 schema 的 default 键；这里双向扩展——多出的字段等于 description 默认值则剥除，
    #    金标字段等于 description 默认值而输出省略也判对。仅作敏感性附注，不回写历史分数。
    print("\n6) 评分敏感性：description 声明的默认值 ≡ 省略（v2 仅认 schema default 键）")
    NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"

    def desc_defaults(spec):
        d = spec.get("description") if isinstance(spec, dict) else None
        if not isinstance(d, str) or "default" not in d.lower():
            return []
        out = []
        for m in re.finditer(r"default(?:s)?\s*(?:is|to|of|=|:)?\s*(" + NUM + r")", d, re.I):
            out.append(("num", float(m.group(1))))
        for m in re.finditer(r"default(?:s)?\s*(?:is|to|of|=|:)?\s*[\"']([^\"']+)[\"']", d, re.I):
            out.append(("str", m.group(1)))
        return out

    def is_desc_default(value, schema, f):
        spec = schema.get(f)
        if not isinstance(spec, dict) or "default" in spec or isinstance(value, (dict, list)):
            return False
        for kind, d in desc_defaults(spec):
            if kind == "num" and not isinstance(value, bool) and S2._num(value) == d:
                return True
            if kind == "str" and isinstance(value, str) and S2._norm(value) == S2._norm(d):
                return True
        return False

    def sem_v2b(text, rec):
        raw = S2.parse_output(text)
        if raw is None:
            return int(S2.evaluate(text, rec["arguments"], rec["tool"]["parameters"])["semantic"])
        schema = rec["tool"]["parameters"]
        proc = S2.program_layer(raw, schema)
        for f in list(proc):
            if f not in rec["arguments"] and is_desc_default(proc[f], schema, f):
                del proc[f]
        gold = {f: v for f, v in rec["arguments"].items() if f in proc or not is_desc_default(v, schema, f)}
        return int(S2.score_semantic(proc, gold, schema))

    out["scoring_sens"] = {}
    for sub, ids in (("全量", set(gold)), ("干净", clean)):
        table = {}
        for run in RUNS:
            for name, src in (("I1 L", i1[run]["L"]), ("I1 O", i1[run]["O"]), ("冻结F", fz[run]["F"]),
                              ("冻结A", fz[run]["A"]), ("冻结O", fz[run]["O"])):
                v2 = sum(src[q]["ok"] for q in ids)
                v2b = sum(sem_v2b(src[q]["text"], gold[q]) for q in ids)
                table[f"{run}_{name}"] = (v2, v2b)
        out["scoring_sens"][sub] = {k: dict(v2=v[0], v2b=v[1], gain=v[1] - v[0]) for k, v in table.items()}
        for name in ("I1 L", "冻结F", "冻结A", "I1 O", "冻结O"):
            gains = [table[f"{r}_{name}"][1] - table[f"{r}_{name}"][0] for r in RUNS]
            m_v2 = sum(table[f"{r}_{name}"][0] for r in RUNS) / len(RUNS)
            m_v2b = sum(table[f"{r}_{name}"][1] for r in RUNS) / len(RUNS)
            print(f"  [{sub}] {name:5s} v2 均值 {m_v2:7.1f}  改判增益/run {sum(gains) / len(gains):5.1f}（{', '.join('%+d' % g for g in gains)}）  敏感口径均值 {m_v2b:7.1f}")
        d_v2 = sum(table[f"{r}_I1 L"][0] - table[f"{r}_冻结F"][0] for r in RUNS) / len(RUNS)
        d_v2b = sum(table[f"{r}_I1 L"][1] - table[f"{r}_冻结F"][1] for r in RUNS) / len(RUNS)
        o_v2 = sum(table[f"{r}_I1 O"][0] - table[f"{r}_冻结O"][0] for r in RUNS) / len(RUNS)
        o_v2b = sum(table[f"{r}_I1 O"][1] - table[f"{r}_冻结O"][1] for r in RUNS) / len(RUNS)
        print(f"  [{sub}] I1 L − 冻结 F：v2 {d_v2:+.1f} 题/run（{100 * d_v2 / len(ids):+.2f}pp）  敏感口径 {d_v2b:+.1f} 题/run（{100 * d_v2b / len(ids):+.2f}pp）")
        print(f"  [{sub}] I1 O − 冻结 O：v2 {o_v2:+.1f} 题/run（{100 * o_v2 / len(ids):+.2f}pp）  敏感口径 {o_v2b:+.1f} 题/run（{100 * o_v2b / len(ids):+.2f}pp）")

    json.dump(out, open(I1 + "/I1_DIAGNOSTICS.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
