"""D4 补充分析（本地，无 GPU；评分口径 v2.1）：门槛之外、用来读懂 D4_ANALYSIS.json 的几项。

  A) 金标路径上首个值 token 的命中率（SENS.json 的 L 模式；与 D3 报告 §5.2 的 I1 数字对照）
  B) 自由解码的输出文本与 L 格逐字相同的比例（P、G 格）：状态换了之后输出动没动
  C) L 格失败分解（干净面板）：无效输出 / 只缺字段 / 只多字段 / 只值错 / 混合，以及各类的计数
  D) 逐题配对差是否集中在少数家族：VD、VB 对同种子 I1（L 与 O）
输出 data/OP16_BIND/D4_EXTRA.json。
"""
import collections
import json
import os
import re
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
from operation_pyramid import scoring_v2 as S2

DATA = ROOT + "/data"
D4 = DATA + "/OP16_BIND"
I1 = DATA + "/OP15_I1_LOCAL"
I1_FIRST_TOKEN_HIT = {"shared": 99.18, "experts": 99.01}      # D3 报告 §5.2（种子 1，同一批 1452 题 / 2818 个状态位）


def load(path):
    return {json.loads(l)["query_id"]: json.loads(l) for l in open(path, encoding="utf-8")}


def anatomy(rec, text):
    """一条输出错在哪：返回 (类别, 缺字段数, 多字段数, 错值字段数)。判定与 scoring_v2 的语义层同一套原语。"""
    gen = S2.parse_output(text)
    if not isinstance(gen, dict):
        return "invalid", 0, 0, 0
    schema = rec["tool"]["parameters"]
    gold = rec["arguments"]
    missing = [f for f in gold if f not in gen
               and not S2._is_default(gold[f], schema.get(f, {}), S2.value_eq, True)]
    extra = [f for f in gen if f not in gold
             and not S2._is_default(gen[f], schema.get(f, {}), S2.value_eq, True)]
    wrong = [f for f in gold if f in gen and not S2.value_eq(gen[f], gold[f])]
    kinds = [bool(missing), bool(extra), bool(wrong)]
    if sum(kinds) == 0:
        return "ok", 0, 0, 0
    name = ["missing", "extra", "wrong"][kinds.index(True)] if sum(kinds) == 1 else "mixed"
    return name, len(missing), len(extra), len(wrong)


def main():
    gold = {json.loads(l)["query_id"]: json.loads(l) for l in open(DATA + "/CYCLE3_DATA/DEV.jsonl", encoding="utf-8")}
    judge = json.load(open(DATA + "/CYCLE3_DATA/DEV_JUDGMENT.json", encoding="utf-8"))
    clean = {q for q, j in judge.items() if j["keep"]}
    def cells_of(root, d, names):
        return {c: load(f"{root}/{d}/{c}_DEV.jsonl") for c in names if os.path.exists(f"{root}/{d}/{c}_DEV.jsonl")}

    is_run = lambda d: re.fullmatch(r"S\d+_(shared|experts)(_V[A-Z]|_I1)?", d) is not None   # 排除冒烟与旧目录
    d4 = {d: cells_of(D4, d, "LPOG") for d in sorted(os.listdir(D4)) if is_run(d)}
    i1 = {d: cells_of(I1, d, "LPO") for d in sorted(os.listdir(I1)) if is_run(d)}
    for d, cells in d4.items():                       # I1 基线补格（G）并入同名 I1 run
        if d.endswith("_I1"):
            i1.setdefault(d[:-3], {}).update(cells)
    out = {}

    print("A) 金标路径上首个值 token 的命中率（同一批 1452 题、2818 个状态位）")
    out["first_token_hit"] = {"I1 (D3 §5.2)": I1_FIRST_TOKEN_HIT}
    for d, cells in d4.items():
        p = f"{D4}/{d}/SENS.json"
        if not os.path.exists(p):
            continue
        L = json.load(open(p, encoding="utf-8"))["agg"]["all_L"]
        out["first_token_hit"][d] = round(L["gold_hit"] / L["state"] * 100, 2)
        print(f"   {d:26s} {L['gold_hit']}/{L['state']} = {out['first_token_hit'][d]:.2f}%   （I1 同臂 {I1_FIRST_TOKEN_HIT[d.split('_')[1]]}%）")

    print("\nB) 输出文本与 L 格逐字相同的比例（全量 DEV）")
    out["same_text"] = {}
    for tag, runs in (("D4", d4), ("I1", i1)):
        for d, cells in sorted(runs.items()):
            if "L" not in cells:
                continue
            row = {}
            for c in "PG":
                if c in cells:
                    same = sum(1 for q in cells["L"] if cells[c][q]["text"] == cells["L"][q]["text"])
                    row[c] = round(same / len(cells["L"]) * 100, 2)
            if row:
                out["same_text"][f"{tag}:{d}"] = row
                print(f"   {tag}:{d:23s} " + "  ".join(f"与 {c} 格相同 {v:.2f}%" for c, v in row.items()))

    print("\nC) L 格失败分解（干净面板 3608 题）")
    out["anatomy_L"] = {}
    for tag, runs in (("D4", d4), ("I1", i1)):
        for d, cells in sorted(runs.items()):
            if "L" not in cells:
                continue
            cat = collections.Counter()
            fields = collections.Counter()
            for q in clean:
                name, nm, ne, nw = anatomy(gold[q], cells["L"][q]["text"])
                cat[name] += 1
                fields.update(missing=nm, extra=ne, wrong=nw)
            wrong_items = len(clean) - cat["ok"]
            out["anatomy_L"][f"{tag}:{d}"] = dict(items=dict(cat), fields=dict(fields), wrong_items=wrong_items)
            print(f"   {tag}:{d:23s} 错 {wrong_items:4d}：无效 {cat['invalid']:3d}  只缺 {cat['missing']:3d}  只多 {cat['extra']:3d}  "
                  f"只值错 {cat['wrong']:4d}  混合 {cat['mixed']:3d}   字段：缺 {fields['missing']:5.0f}  多 {fields['extra']:5.0f}  值错 {fields['wrong']:5.0f}")

    print("\nD) 逐题配对差按家族聚集（对同种子 I1；正数 = D4 更好）")
    out["family"] = {}
    for d in ("S20270211_shared_VD", "S20270211_shared_VB", "S20270211_experts_VB"):
        arm = d.split("_")[1]
        base = i1[f"S20270211_{arm}"]
        for c in "LO":
            net = collections.Counter()
            win = lose = 0
            for q in clean:
                a = int(S2.evaluate(d4[d][c][q]["text"], gold[q]["arguments"], gold[q]["tool"]["parameters"])["semantic"])
                b = int(S2.evaluate(base[c][q]["text"], gold[q]["arguments"], gold[q]["tool"]["parameters"])["semantic"])
                if a != b:
                    win += a
                    lose += b
                    net[gold[q]["family_id"]] += a - b
            top = net.most_common(5)
            bottom = net.most_common()[-5:][::-1]
            pos = sum(v for v in net.values() if v > 0)
            out["family"][f"{d}:{c}"] = dict(win=win, lose=lose, net=win - lose, families_changed=len(net),
                                             top=top, bottom=bottom, positive_total=pos,
                                             top3_share=round(sum(v for _, v in top[:3]) / pos, 3) if pos else None)
            print(f"   {d} {c}：+{win}/−{lose}（净 {win - lose:+d}），涉及 {len(net)} 个家族；"
                  f"净增前 3 的家族占全部净增的 {out['family'][f'{d}:{c}']['top3_share']}")
            print("      最多：", "  ".join(f"{f} {v:+d}" for f, v in top[:4]), "   最少：", "  ".join(f"{f} {v:+d}" for f, v in bottom[:4]))

    json.dump(out, open(D4 + "/D4_EXTRA.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
