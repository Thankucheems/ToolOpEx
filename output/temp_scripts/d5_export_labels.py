"""D5 值专家训练语料的标注导出（本地，只读，无 GPU）：把"自然数据按规则打标签"的结果和构造数据的标注导成可读的 jsonl，
供打包转交给别的研究者 / AI 参考。标签规则与训练时完全相同——repo/operation_expert/profile.py 的文本规则
（只看金标值、字段说明、请求原文；不依赖分词，所以本地导出与服务器训练时逐条一致）。

输入：
  data/CYCLE3_DATA/OPERATIONS_TRAIN.jsonl          自然训练集（xlam_function_calling_60k），训练 / 验证按家族隔离，划法同冻结栈 build_cache
  data/OP17_MINIMAL/CONSTRUCT_{train,val}.jsonl    构造数据（生成器 d5_construct.py 产出，带 _op / _variant / _targets / _controls）
  data/OP17_MINIMAL/TARGETS.json                   两个靶子操作
输出（目录由参数给出）：
  expert_writer_samples.jsonl      两个值专家实际用到的全部写值样本（自然命中 + 构造训练 / 验证），带写值提示词与目标文本
  natural_train_fields_sample.jsonl  自然训练集每个金标标量字段的标签与命中依据，每个细类抽至多 60 条（给人看的样例）
  construct_train.jsonl / construct_val.jsonl      构造数据原行
  stats.json                       计数
加 --full 时另写 natural_train_fields.jsonl：自然训练集（含按家族留出的验证部分）全部金标标量字段的标签，不抽样。
用法：python output/temp_scripts/d5_export_labels.py <输出目录> [--full]
"""
import collections
import json
import os
import random
import re
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
from operation_expert import profile as PF, writer
from operation_pyramid import items as ITEMS, taxonomy as TX

NATURAL = ROOT + "/data/CYCLE3_DATA/OPERATIONS_TRAIN.jsonl"
CONSTRUCT = ROOT + "/data/OP17_MINIMAL/CONSTRUCT_{split}.jsonl"
TARGETS = ROOT + "/data/OP17_MINIMAL/TARGETS.json"
VAL_FRACTION, VAL_CAP, SPLIT_SEED = 0.02, 384, 20261120      # 与冻结栈 worker.build_cache 相同
PAIR_OPS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "b-a": lambda a, b: b - a,
            "*": lambda a, b: a * b if a and b else None, "/": lambda a, b: a / b if b else None}
PER_SUBTYPE_SAMPLE = 60


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def write(path, rows):
    with open(path, "w", encoding="utf-8") as fo:
        for row in rows:
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")


def natural_val_families(rows):
    """按家族隔离的验证集（与训练时 build_cache 的划法相同）：随机抽 2% 的家族（至少 20 个）。"""
    families = sorted({r["family_id"] for r in rows})
    return set(random.Random(SPLIT_SEED).sample(families, max(20, int(len(families) * VAL_FRACTION))))


def evidence(value, spec, query):
    """标签是按哪条规则命中的（只给人看；判定循环与冻结标注器 taxonomy.classify / classify_v2 相同）。"""
    qnums = TX.query_numbers(query)
    if value is None or value == "" or value == "null":
        return dict(rule="omit_null")
    if isinstance(value, bool):
        return dict(rule="bool_choice")
    if isinstance(spec, dict) and isinstance(value, str) and spec.get("enum") and value in spec["enum"]:
        return dict(rule="enum_choice")
    numeric = isinstance(value, (int, float)) or TX.NUM_RE.fullmatch(str(value).strip()) is not None
    if numeric:
        v = float(str(value).replace(",", ""))
        hit = [x for x in qnums if abs(v - x) <= 1e-9 * max(1, abs(v))]
        if hit:
            return dict(rule="numeric_copy", query_number=hit[0])
        d = TX.parse_date(str(value))
        if d and any(TX.parse_date(m) == d for m in re.findall(r"[\d]{1,4}[-/][\d]{1,2}[-/][\d]{1,4}", query)):
            return dict(rule="date_reformat", date=d)
        for x in qnums:                                   # 金标值 = 请求里某个数 × 已知比例（含巧合）
            if x == 0:
                continue
            for r in TX.RATIOS:
                if abs(abs(v / x) - r) / r < 2e-3:
                    return dict(rule="unit_convert", query_number=x, ratio=round(r, 6))
        for i, a in enumerate(qnums):                     # 金标值 = 请求里两个数的四则运算
            for b in qnums[i:]:
                for name, op in PAIR_OPS.items():
                    t = op(a, b)
                    if t is not None and abs(t - v) <= 2e-3 * max(1.0, abs(v)):
                        return dict(rule="computed_pair", a=a, b=b, operator=name)
        return dict(rule="numeric_other")
    if isinstance(value, str) and value.strip():
        low = value.lower()
        if re.search(r"(?<![A-Za-z0-9_])" + re.escape(low) + r"(?![A-Za-z0-9_])", query.lower()):
            return dict(rule="case_variant_copy",
                        exact_case_in_query=re.search(r"(?<![A-Za-z0-9_])" + re.escape(value) + r"(?![A-Za-z0-9_])", query) is not None)
        if low in query.lower():
            return dict(rule="partial_copy")
        if re.search(r"(?<![A-Za-z0-9_])" + re.escape(value) + r"(?![A-Za-z0-9_])", query):
            return dict(rule="verbatim_copy")
        return dict(rule="string_absent")
    return dict(rule="type_other")


def spec_of(spec):
    """字段说明里与判定有关的部分。"""
    return {k: spec[k] for k in ("type", "description", "enum", "default") if isinstance(spec, dict) and k in spec}


def label_natural(row, field):
    value, spec, query = PF._parts(row, field)
    return dict(value=value, spec=spec_of(spec), subtype=PF.natural(row, field), op=PF.op_of(row, field),
                v2_class=TX.classify_v2(field, value, spec, query, TX.query_numbers(query)),
                evidence=evidence(value, spec, query))


def writer_sample(row, field, source, split, targets):
    """一条写值样本的可读形式：与训练时的 writer.pair 同一提示词、同一目标文本（只差 token id 与结束符）。"""
    lab = label_natural(row, field)
    item = ITEMS.build_item(row, None)
    return dict(sample_id=f"{source}:{row['query_id']}:{field}", source=source, split=split,
                query_id=row["query_id"], family_id=row["family_id"],
                tool=row["tool"].get("name", row["family_id"]), tool_description=row["tool"].get("description", ""),
                field=field, op=row["_op"] if source == "constructed" else lab["op"],
                subtype=row["_variant"] if source == "constructed" else lab["subtype"],
                value=lab["value"], spec=lab["spec"], query=row["query"], gold_arguments=row["arguments"],
                evidence=lab["evidence"],
                writer_prompt=writer.prompt_of(item, field), target_text=writer.value_text(lab["value"]))


def main(out, full):
    os.makedirs(out, exist_ok=True)
    targets = json.load(open(TARGETS, encoding="utf-8"))["ops"]
    rows = load(NATURAL)
    val_families = natural_val_families(rows)

    fields, samples = [], []
    count = collections.Counter()
    for row in rows:
        split = "natural_val" if row["family_id"] in val_families else "natural_train"
        count[f"{split}_items"] += 1
        for field in PF.scalar_fields(row):
            lab = label_natural(row, field)
            rec = dict(query_id=row["query_id"], family_id=row["family_id"], natural_split=split,
                       tool=row["tool"].get("name", row["family_id"]), field=field, query=row["query"], **lab,
                       in_expert_corpus=lab["op"] in targets)
            fields.append(rec)
            count[f"{split}|fields"] += 1
            count[f"{split}|subtype|{lab['subtype']}"] += 1
            count[f"{split}|v2|{lab['v2_class']}"] += 1
            if lab["op"] in targets:
                count[f"{split}|op|{lab['op']}"] += 1
                samples.append(writer_sample(row, field, "natural", split, targets))

    for split in ("train", "val"):
        for row in load(CONSTRUCT.format(split=split)):
            count[f"construct_{split}|items"] += 1
            count[f"construct_{split}|op|{row['_op']}"] += 1
            if row["_op"] in targets:
                for field in row["_targets"]:
                    samples.append(writer_sample(row, field, "constructed", f"construct_{split}", targets))

    per_expert = collections.Counter((s["source"], s["op"]) for s in samples)
    stats = dict(
        targets=targets,
        natural=dict(items=len(rows), families=len({r["family_id"] for r in rows}),
                     val_families=len(val_families), scalar_gold_fields=len(fields)),
        expert_writer_samples=dict(total=len(samples),
                                   by_source_and_op={f"{k[0]}|{k[1]}": v for k, v in sorted(per_expert.items())},
                                   by_op={op: sum(v for (src, o), v in per_expert.items() if o == op) for op in targets}),
        counts=dict(sorted(count.items())),
        subtype_by_op={op: dict(sorted(collections.Counter(r["subtype"] for r in fields if r["op"] == op).items()))
                       for op in targets + [None]})
    write(os.path.join(out, "expert_writer_samples.jsonl"), samples)
    rng = random.Random(20261120)
    seen, sample = collections.Counter(), []
    for rec in sorted(fields, key=lambda r: rng.random()):
        if seen[rec["subtype"]] < PER_SUBTYPE_SAMPLE:
            sample.append(rec)
            seen[rec["subtype"]] += 1
    write(os.path.join(out, "natural_train_fields_sample.jsonl"), sample)
    if full:
        write(os.path.join(out, "natural_train_fields.jsonl"), fields)
    for split in ("train", "val"):
        write(os.path.join(out, f"construct_{split}.jsonl"), load(CONSTRUCT.format(split=split)))
    json.dump(stats, open(os.path.join(out, "stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("专家写值样本：", len(samples), stats["expert_writer_samples"]["by_source_and_op"])
    print("自然训练集金标标量字段：", len(fields), "样例：", len(sample), "条，覆盖细类", len(seen))
    print("靶子操作的细类构成：", json.dumps(stats["subtype_by_op"], ensure_ascii=False))
    print("已写到", out)


if __name__ == "__main__":
    main(sys.argv[1], "--full" in sys.argv[2:])
