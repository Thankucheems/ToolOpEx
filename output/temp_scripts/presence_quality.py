"""存在性头质量分析（P0 附带，本地无卡）：
1) 全 schema 字段上的 AUROC/Brier/均值分离
2) 实际生成字段上的区分力（困难负例视角：模型认为该填的字段里，存在性分数能否区分对错）
3) PVE 阈值 0.7 的决策质量（会误杀多少金标字段 / 能拦住多少编造字段）
"""
import json
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
from operation_pyramid import scoring as S

DATA = ROOT + "/data"
RUNS = DATA + "/OP13_MULTI_SEED"
SEEDS = ("S20270211", "S20270225", "S20270301", "S20270315")


def auroc(pairs):
    """Rank-based AUROC; pairs = [(prob, label)]."""
    pos = sorted(p[0] for p in pairs if p[1] == 1)
    neg = sorted(p[0] for p in pairs if p[1] == 0)
    if not pos or not neg:
        return None
    import bisect
    wins = ties = 0
    for p0 in pos:
        lo = bisect.bisect_left(neg, p0)   # negs strictly below -> concordant
        hi = bisect.bisect_right(neg, p0)
        ties += hi - lo
        wins += lo
    return (wins + 0.5 * ties) / (len(pos) * len(neg))


def load(run):
    out = []
    for line in open(f"{RUNS}/{run}/FINAL_DEV.jsonl", encoding="utf-8"):
        out.append(json.loads(line))
    return out


def main():
    gold_rows = {json.loads(l)["query_id"]: json.loads(l) for l in open(DATA + "/CYCLE3_DATA/DEV.jsonl", encoding="utf-8")}
    report = {}
    for seed in SEEDS:
        for arm in ("shared", "experts"):
            run = f"{seed}_{arm}"
            rows = load(run)
            all_pairs, gen_pairs = [], []
            brier_all = brier_gen = n_all = n_gen = 0.0
            thr = 0.7
            thr_gold_blocked = thr_extra_pass = n_gold = n_extra = 0
            gen_field_correct = gen_field_wrong = 0
            for r in rows:
                rec = gold_rows[r["query_id"]]
                schema = list(rec["tool"]["parameters"].keys())
                gold = set(rec["arguments"])
                probs = r.get("inclusion_probs") or []
                if len(probs) < len(schema):
                    probs = (probs + [0.5] * len(schema))[:len(schema)]
                pmap = dict(zip(schema, probs))
                for f in schema:
                    lab = 1.0 if f in gold else 0.0
                    all_pairs.append((pmap[f], lab))
                    brier_all += (pmap[f] - lab) ** 2
                    n_all += 1
                gen = S.parse_output(r["stream"]["text"]) or {}
                for f, v in gen.items():
                    if f not in pmap:
                        continue
                    ok = f in gold and json.dumps(gen[f], default=str) == json.dumps(rec["arguments"].get(f), default=str)
                    gen_pairs.append((pmap[f], 1 if (f in gold) else 0))
                    brier_gen += (pmap[f] - (1 if f in gold else 0)) ** 2
                    n_gen += 1
                    if f in gold:
                        n_gold += 1
                        if pmap[f] < thr:
                            thr_gold_blocked += 1
                        if ok:
                            gen_field_correct += 1
                        else:
                            gen_field_wrong += 1
                    else:
                        n_extra += 1
                        if pmap[f] >= thr:
                            thr_extra_pass += 1
            report[run] = dict(
                all_auroc=round(auroc(all_pairs), 4), all_brier=round(brier_all / n_all, 4),
                gen_auroc=round(auroc(gen_pairs), 4) if gen_pairs else None,
                gen_brier=round(brier_gen / n_gen, 4),
                gen_fields=int(n_gen), gold_fields=n_gold, extra_fields=n_extra,
                thr07_gold_blocked=n_gold and round(100 * thr_gold_blocked / n_gold, 2),
                thr07_extra_pass=n_extra and round(100 * thr_extra_pass / n_extra, 2),
                gen_value_acc=round(100 * gen_field_correct / max(1, gen_field_correct + gen_field_wrong), 2),
            )
    json.dump(report, open(RUNS + "/PRESENCE_QUALITY.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"{'run':22s} {'AUROC全':>7s} {'AUROC生':>7s} {'Brier生':>7s} {'值acc':>6s} {'0.7误杀金标%':>10s} {'0.7漏放编造%':>10s}")
    for run, d in report.items():
        print(f"{run:22s} {d['all_auroc']:7.4f} {d['gen_auroc']:7.4f} {d['gen_brier']:7.4f}"
              f" {d['gen_value_acc']:6.2f} {d['thr07_gold_blocked']:10.2f} {d['thr07_extra_pass']:10.2f}")


if __name__ == "__main__":
    main()
