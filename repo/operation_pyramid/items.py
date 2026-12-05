
"""Cycle-3 item pipeline: raw rows -> training/evaluation items with full supervision labels.

All labels are text-derivable; no gold information enters inference-time inputs.
The prompt is a single fixed template over (tool schema, request); the answer is the
gold arguments serialized in schema field order.
"""
import json
import re
import sys
from pathlib import Path

from .taxonomy import classify_v2, query_numbers

DATA = Path(__file__).resolve().parent.parent / "runs" / "CYCLE3_DATA_V1"

PROMPT = (
    "You are given one tool and a request. Respond with the JSON arguments of a single "
    "call to the tool.\nTool {name}: {description}\nParameters:\n{params}\nRequest: {query}\nJSON:"
)


def serialize_schema(params):
    lines = []
    for k, v in params.items():
        if not isinstance(v, dict):
            continue
        parts = [f"- {k} ({v.get('type', 'any')}"]
        if "default" in v:
            parts.append(f"default={json.dumps(v['default'])}")
        if v.get("enum"):
            parts.append("enum=" + "|".join(str(x) for x in v["enum"]))
        desc = re.sub(r"\s+", " ", str(v.get("description", ""))).strip()
        lines.append(" ".join(parts) + "): " + desc)
    return "\n".join(lines)


def ordered_arguments(row):
    order = [k for k in row["tool"]["parameters"] if k in row["arguments"]]
    order += [k for k in row["arguments"] if k not in order]
    return {k: row["arguments"][k] for k in order}


def value_span(field, value, query):
    """Character span of the value literal in the query, when it is a copy source."""
    if isinstance(value, bool) or value is None:
        return None
    s = str(value)
    if s and re.search(r"(?<![A-Za-z0-9_])" + re.escape(s) + r"(?![A-Za-z0-9_])", query):
        m = re.search(r"(?<![A-Za-z0-9_])" + re.escape(s) + r"(?![A-Za-z0-9_])", query)
        return (m.start(), m.end())
    try:
        f = float(s.replace(",", ""))
        for m in re.finditer(r"\d[\d,]*\.?\d*", query):
            if abs(float(m.group().replace(",", "")) - f) <= 1e-9 * max(1, abs(f)):
                return (m.start(), m.end())
    except Exception:
        pass
    return None


def field_labels(row):
    """Per-field supervision labels, all derived from text + schema.

    Only schema-known fields receive auxiliary labels; gold fields outside the
    schema (xlam annotation extras) are trained by answer CE alone.
    """
    params = row["tool"]["parameters"]
    out = {}
    for f in row["arguments"]:
        if f not in params:
            continue
        spec = params.get(f, {})
        action = classify_v2(f, row["arguments"][f], spec, row["query"], query_numbers(row["query"]))
        out[f] = dict(action=action, span=value_span(f, row["arguments"][f], row["query"]))
    for f, spec in params.items():
        if isinstance(spec, dict) and "default" in spec and f not in row["arguments"]:
            out[f] = dict(action="inclusion_negative", span=None)  # gold omits a default field
    return out


def build_item(row, tokenizer):
    params = row["tool"]["parameters"]
    prompt_text = PROMPT.format(name=row["tool"].get("name", row["family_id"]),
                                description=row["tool"].get("description", ""),
                                params=serialize_schema(params),
                                query=row["query"])
    answer_obj = ordered_arguments(row)
    answer_text = json.dumps(answer_obj, ensure_ascii=False)
    labels = field_labels(row)
    return dict(query_id=row["query_id"], family_id=row["family_id"],
                prompt=prompt_text, answer=answer_text, request=row["query"],
                fields=list(answer_obj.keys()),
                schema_fields=list(params.keys()),
                spec_lines=(serialize_schema(params).splitlines() if params else []),
                schema_params=params,
                labels=labels, construction=row.get("construction"))


def tokenize_item(item, tok):
    """Token ids + per-answer-token field index; copy-alignment positions."""
    prompt_ids = tok(item["prompt"], add_special_tokens=False)["input_ids"]
    answer_ids = tok(item["answer"], add_special_tokens=False)["input_ids"]
    request_ids = tok(item["request"], add_special_tokens=False)["input_ids"]
    spec_ids = [tok(line, add_special_tokens=False)["input_ids"] for line in item["spec_lines"]]
    offsets = tok(item["answer"], add_special_tokens=False,
                  return_offsets_mapping=True)["offset_mapping"]
    answer_text = item["answer"]
    scope = scope_from_offsets(item, offsets)
    # copy alignment, token-level and class-agnostic: an answer token earns copy
    # supervision whenever its id occurs inside the field's trusted source span.
    # Compound fields (bind+transform, bind+compute, nested+copy) thus get their
    # copyable segments supervised while the rest belongs to the expert classes.
    request_offsets = tok(item["request"], add_special_tokens=False,
                          return_offsets_mapping=True)["offset_mapping"]
    id_to_positions = {}
    for i, x in enumerate(request_ids):
        id_to_positions.setdefault(x, []).append(i)
    copy_align = {}
    for f, lab in item["labels"].items():
        if not lab.get("span"):
            continue
        a, b = lab["span"]
        inside = [i for i, (x, y) in enumerate(request_offsets) if x < b and y > a]
        inside_ids = {request_ids[i] for i in inside}
        field_positions = [t for t, s_ in enumerate(scope)
                           if s_ >= 0 and item["schema_fields"][s_] == f
                           and answer_ids[t] in inside_ids]
        if field_positions:
            copy_align[f] = field_positions
    # EOS so the model learns to stop; alignment positions are unaffected (append-only)
    answer_ids = answer_ids + [tok.eos_token_id]
    return dict(item, prompt_ids=prompt_ids, answer_ids=answer_ids, request_ids=request_ids,
                spec_ids=spec_ids, scope_fields=scope, copy_align=copy_align,
                span_positions=span_token_positions(item, tok))


def span_token_positions(item, tok):
    """Per copy-class field: request token indices overlapping its query span."""
    request_offsets = tok(item["request"], add_special_tokens=False,
                          return_offsets_mapping=True)["offset_mapping"]
    out = {}
    for f, lab in item["labels"].items():
        if not lab.get("span"):
            continue
        a, b = lab["span"]
        positions = [i for i, (x, y) in enumerate(request_offsets) if x < b and y > a]
        if positions:
            out[f] = positions
    return out


def item_answer_values(item):
    values = json.loads(item["answer"])
    return values if isinstance(values, dict) else {}


def answer_field_regions(item):
    """Value token-index region per field inside the serialized answer."""
    text = item["answer"]
    regions = {}
    keys = [(f, text.find('"' + f + '":')) for f in item["fields"]]
    keys = [(f, p) for f, p in keys if p >= 0]
    for i, (f, start) in enumerate(keys):
        value_start = text.find(":", start) + 1
        value_end = keys[i + 1][1] if i + 1 < len(keys) else len(text)
        regions[f] = (value_start, value_end)
    return regions


def scope_from_offsets(item, offsets):
    """Per answer token: index into schema_fields of the field it belongs to (-1 else)."""
    regions = answer_field_regions(item)
    field_index = {f: i for i, f in enumerate(item["schema_fields"])}
    scope = []
    for a, b in offsets:
        owner = -1
        for f, (va, vb) in regions.items():
            if a < vb and b > va:
                owner = field_index.get(f, -1)
                break
        scope.append(owner)
    return scope


def main():
    from transformers import AutoTokenizer
    import hashlib
    tok = AutoTokenizer.from_pretrained(_MODEL_PATH())
    items = []
    for line in open(DATA / "OPERATIONS_TRAIN.jsonl", encoding="utf-8"):
        row = json.loads(line)
        items.append(build_item(row, tok))
    counts = {}
    for it in items[:200]:
        t = tokenize_item(it, tok)
        for f, lab in t["labels"].items():
            counts[lab["action"]] = counts.get(lab["action"], 0) + 1
        counts["_with_copy_align"] = counts.get("_with_copy_align", 0) + len(t["copy_align"])
    print(json.dumps(dict(sampled_field_labels=counts, items=len(items)), indent=1))


def _MODEL_PATH():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from op_direct.common import MODEL
    return MODEL


if __name__ == "__main__":
    main()
