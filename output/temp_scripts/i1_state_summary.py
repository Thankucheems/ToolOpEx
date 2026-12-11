"""I1 状态诊断汇总（本地，无 GPU）：读 data/OP15_I1_LOCAL/STATE_DIAG/ 下的 S*.json 与 BIND_S*.json
（服务器端 i1_state_diag.py / i1_state_diag2.py 的只读诊断产物），打印三张表并写 SUMMARY.json：
  A 状态区分度：同一题内不同字段的 composer 状态有多不一样（决定 perm 干预的扰动幅度）
  B 金标路径敏感度：把状态换成 P/X/M/G 后，状态位（首个值 token）与其余位置的 argmax 变化
  C 绑定注意力：沿 spec 嵌入 → field_encode → bind_q → 注意力 逐级的字段间可区分度，及注意力落在金标证据跨度上的质量
若存在 S{run}_STATS.json（--stats-only 重算的状态区分度），先把它的 stats 并回 S{run}.json 再删除，保证产物自洽。
余弦与相对距离是同一对向量的两个度量，等范数时相对距离 = sqrt(2·(1 − 余弦))，表中并列以便互相校验。
"""
import json
import math
import os

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
D = ROOT + "/data/OP15_I1_LOCAL/STATE_DIAG"
RUNS = ("S20270211_shared", "S20270211_experts", "S20270225_shared", "S20270225_experts")
SENS = ("S20270211_shared", "S20270211_experts")
BIND_RUNS = RUNS + ("S20270211_shared_FROZEN", "S20270211_experts_FROZEN")     # 后两个是冻结 OP13 的最终 checkpoint
MODES = ("P", "X", "M", "G")
MODE_NAME = {"P": "同题相邻字段", "X": "同家族别题同名字段", "M": "同类别均值", "G": "全局均值"}


def q(d, f="p50"):
    return f"{d[f]:.4f}" if d.get(f) is not None else "  -   "


def load(name):
    p = f"{D}/{name}"
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def merge_stats():
    for run in RUNS:
        extra = load(f"{run}_STATS.json")
        if extra and load(f"{run}.json"):
            full = load(f"{run}.json")
            full["stats"] = extra["stats"]
            full["stats_recomputed"] = dict(seconds=extra.get("seconds"), peak_GiB=extra.get("peak_GiB"))
            json.dump(full, open(f"{D}/{run}.json", "w", encoding="utf-8"), ensure_ascii=False)
            os.remove(f"{D}/{run}_STATS.json")


def sens_table(run):
    """全量 / 多字段工具 / 焦点家族三个口径下的敏感度；Δhit 以同一子集上的 L 为准。"""
    d = load(f"{run}.json")
    if not d or "sensitivity" not in d:
        return None
    out = {}
    for name, pred in (("all", None), ("multi", lambda r: r["n_schema"] >= 2), ("euclidean", lambda r: r["family"] == "euclidean_distance")):
        sub = [r for r in d["sensitivity"] if pred is None or pred(r)]
        row = dict(items=len(sub), slots=sum(r["n_state"] for r in sub), gold_hit_L=sum(r["gold_hit_L"] for r in sub),
                   other=sum(r["n_other"] for r in sub), modes={})
        for m in MODES:
            used = [r for r in sub if m in r["modes"]]
            if not used:
                continue
            n = sum(len(r["modes"][m]["kl"]) for r in used)
            dis = sum(len(r["modes"][m]["conf_at_disagree"]) for r in used)
            hit = sum(r["modes"][m]["hit"] for r in used)
            lhit = sum(r["gold_hit_L"] for r in used)
            row["modes"][m] = dict(items=len(used), slots=n, disagree=dis, rate=100 * dis / n, hit=hit, hit_L=lhit,
                                   delta_hit=hit - lhit,
                                   other_dis=sum(r["modes"][m]["other_disagree"] for r in used),
                                   other_n=sum(r["n_other"] for r in used))
        out[name] = row
    return out


def main():
    merge_stats()
    out = {"distinctness": {}, "sensitivity": {}, "binding": {}}
    print("A 状态区分度（DEV 4140 题；同题内不同字段的两两比较，中位数 [p10, p90]；相对距离 = 差的范数 / 平均范数）")
    print(f"  {'run':18s} {'状态cos 异类':>22s} {'同类':>7s} {'相对距离':>8s} {'读取cos':>7s} {'跨题同名cos':>10s} {'跨题相对距离':>12s} {'范数 字段编码/读取/专家/合计':>28s}")
    for run in RUNS:
        d = load(f"{run}.json")
        if not d:
            continue
        s = d["stats"]
        out["distinctness"][run] = s
        n = s["norms_per_field"]
        print(f"  {run:18s} {q(s['within_cos_diffclass'])} [{s['within_cos_diffclass']['p10']:.3f},{s['within_cos_diffclass']['p90']:.3f}]"
              f" {q(s['within_cos_sameclass'])} {100 * s['within_rel_dist']['p50']:7.1f}% {q(s['within_read_cos'])} {q(s['cross_state_cos']):>10s}"
              f" {100 * (s['cross_state_rel_dist']['p50'] if s.get('cross_state_rel_dist', {}).get('p50') is not None else float('nan')):11.1f}%"
              f" {n['field_encode']:.2f} / {n['evidence_read']:.2f} / {n['expert_out']:.2f} / {n['composer_state']:.2f}")
    s0 = out["distinctness"][RUNS[0]]
    print("  （token 嵌入平均范数 %.3f；跨题同名字段的证据读取 cos 中位数 %s；等范数近似下余弦 %.3f 对应相对距离 %.0f%%）" % (
        s0["token_embedding_norm"], q(s0["cross_read_cos"]), s0["within_cos_diffclass"]["p50"],
        100 * math.sqrt(2 * (1 - s0["within_cos_diffclass"]["p50"]))))

    print("\nB 金标路径敏感度（teacher forcing；状态位 = 预测首个值 token 的位置）")
    for run in SENS:
        t = sens_table(run)
        if not t:
            continue
        out["sensitivity"][run] = t
        for name, label in (("all", "全部样本"), ("multi", "多字段工具"), ("euclidean", "euclidean_distance")):
            r = t[name]
            print(f"  {run:18s} [{label}] {r['items']} 题 {r['slots']} 槽位；L 金标首 token 命中 {r['gold_hit_L']}"
                  f"（{100 * r['gold_hit_L'] / r['slots']:.2f}%）")
            for m in MODES:
                a = r["modes"].get(m)
                if a:
                    print(f"      换成{MODE_NAME[m]:10s} 状态位 argmax≠L {a['disagree']:4d}/{a['slots']} = {a['rate']:5.2f}%"
                          f"   金标命中 {a['hit']}（同子集 L {a['hit_L']}，Δ {a['delta_hit']:+d}）"
                          f"   其余位置 argmax≠L {a['other_dis']}/{a['other_n']} = {100 * a['other_dis'] / a['other_n']:.3f}%")

    print("\nC 绑定注意力（DEV 4140 题；带金标证据跨度的字段；头平均注意力）")
    print(f"  {'run':26s} {'spec嵌入cos':>10s} {'相对距离':>8s} {'field_encode cos':>16s} {'相对距离':>8s} {'bind_q cos':>9s} | {'字段数':>5s} {'跨度质量均值':>10s} {'均匀基线':>8s}"
          f" {'最大权重':>8s} {'归一化熵':>8s} {'argmax在跨度内':>13s} {'自有份额':>8s} | {'逐头质量max':>10s} {'有头>0.5':>8s} {'各字段同argmax':>13s} {'字段间注意力cos':>14s}")
    for run in BIND_RUNS:
        d = load(f"BIND_{run}.json")
        if not d:
            continue
        s = d["stats"]
        out["binding"][run] = dict(items=d["items"], stats=s, seconds=d["seconds"], ckpt=d.get("ckpt"))
        g = lambda k, f="p50": s[k][f] if s.get(k) and s[k].get(f) is not None else float("nan")
        m = lambda k: s[k]["mean"] if s.get(k) and s[k].get("mean") is not None else float("nan")
        print(f"  {run:26s} {q(s['spec_cos']):>10s} {100 * g('spec_rel_dist'):7.1f}% {q(s['field_encode_cos']):>16s} {100 * g('field_encode_rel_dist'):7.1f}%"
              f" {q(s['bind_q_cos']):>9s} | {s['mass']['n']:5d} {m('mass'):10.3f} {m('uniform_baseline'):8.3f} {g('max_weight'):8.3f} {g('norm_entropy'):8.3f}"
              f" {100 * m('argmax_in_span'):12.1f}% {m('own_share_among_spans'):8.3f} | {g('head_mass_max'):10.3f}"
              f" {100 * m('heads_mass_gt_half'):7.1f}% {100 * m('heads_all_fields_same_argmax'):12.1f}% {q(s['att_cos_across_fields']):>14s}")
    if RUNS[0] in out["binding"]:
        s = out["binding"][RUNS[0]]["stats"]
        tk = s.get("tokenizer", {})
        print("  均匀基线（跨度 token 数 / 请求 token 数）：抄写类 %.3f（n=%d），非抄写类 %.3f（n=%d）；抄写类字段的跨度质量均值 %.3f（中位 %.3f）" % (
            s["uniform_baseline_copy"]["mean"] if s.get("uniform_baseline_copy", {}).get("mean") is not None else float("nan"),
            s["uniform_baseline_copy"]["n"] if s.get("uniform_baseline_copy") else 0,
            s["uniform_baseline_other"]["mean"] if s.get("uniform_baseline_other", {}).get("mean") is not None else float("nan"),
            s["uniform_baseline_other"]["n"] if s.get("uniform_baseline_other") else 0,
            s["mass_copy"]["mean"], s["mass_copy"]["p50"]))
        if tk:
            print("  服务器 tokenizer：请求偏移为零宽 (start, start) 的比例 %s；请求平均 %s token；样例 %s" % (
                tk.get("offsets_zero_width_fraction"), tk.get("request_tokens"), tk.get("offsets_sample")))
    json.dump(out, open(D + "/SUMMARY.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
