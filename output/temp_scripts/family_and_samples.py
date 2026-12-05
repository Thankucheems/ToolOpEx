"""Family structure of xlam-60k and real per-class example queries for the design review."""
import collections
import json
import sys

sys.path.insert(0, r"C:/Users/<USER>/.codex/tmp/zcode_takeover/bench")
from annotate_v2 import classify_v2
from annotate_actions import query_numbers

BENCH = r"C:/Users/<USER>/.codex/tmp/zcode_takeover/bench"
rows = json.load(open(BENCH + "/xlam60k.json", encoding="utf-8"))

families = collections.Counter()
multi_call = 0
single = 0
for row in rows:
    try:
        answers = json.loads(row["answers"])
    except Exception:
        continue
    names = tuple(sorted({c.get("name", "") for c in answers if isinstance(c, dict)}))
    if len(names) > 1:
        multi_call += 1
    else:
        single += 1
    families[names] += 1
print("rows:", len(rows), "single-tool:", single, "multi-tool:", multi_call)
print("distinct tool-sets:", len(families))
print("top families:", families.most_common(5))

# per-class real examples: pick natural queries where the class appears, short and readable
wanted = {"infer_symbol": 3, "infer_number": 3, "default_omit": 3, "nested_structure": 3,
          "transform": 3}
picks = collections.defaultdict(list)
for row in rows:
    if len(json.loads(row["answers"] or "[]")) != 1:
        continue
    try:
        call = json.loads(row["answers"])[0]
        tools = json.loads(row["tools"])
        schemas = {t["name"]: t.get("parameters", {}) for t in tools if isinstance(t, dict)}
    except Exception:
        continue
    q = row["query"]
    if len(q) > 240:
        continue
    props = schemas.get(call.get("name"), {})
    for f, v in (call.get("arguments") or {}).items():
        spec = props.get(f) if isinstance(props, dict) else None
        cls = classify_v2(f, v, spec, q, query_numbers(q))
        if cls in wanted and len(picks[cls]) < wanted[cls] and v is not None:
            picks[cls].append(dict(tool=call.get("name"), field=f, value=str(v)[:50], query=q))
    if all(len(picks[k]) >= wanted[k] for k in wanted):
        break
print(json.dumps({k: v for k, v in picks.items()}, ensure_ascii=False, indent=1))
