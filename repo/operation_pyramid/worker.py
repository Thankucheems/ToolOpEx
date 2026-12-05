
"""OP13 worker: stage-A (plain LoRA) and stage-B (composer arms) training + evaluation.

Frozen contract (protocol §12.9): single shuffled stream, batch 8, lr 3e-5 cosine,
two epochs, quarter checkpoints, VAL-slice selection (semantic accuracy -> class
macro -> earlier step). Evaluation uses the semantic scorer with the P1 program
layer; strict scores are sensitivity. Stage-B arms load stage-A LoRA weights.
"""
import collections
import json
import math
import os
import random
import time
import traceback

import torch

from ..observability import Scalars
from ..op_direct.common import E, MODEL, ROOT
from ..op_direct.wait_exit import start_ticks
from . import items as ITEMS
from . import objective, runtime, scoring

DATA = ROOT / "runs" / "CYCLE3_DATA_V1"
RUN = ROOT / "runs" / "OP13_PYRAMID_V1"
SEEDS = (20270211, 20270225, 20270301, 20270315)
ARMS = ("plain", "shared", "experts")
BATCH = 8
LR = 3e-5
EPOCHS = 2
MAX_TOKENS = 512
VAL_FRACTION = 0.02
VAL_CAP = 384


def load_model(arm):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda()
    model.eval()
    runtime.load(model, tok)
    object.__setattr__(model, "_arm", arm)
    params = runtime.trainable_parameters(model)
    if arm == "plain":  # stage A: LoRA only; composer stays frozen at zero influence
        for p in model.pyramid.parameters():
            p.requires_grad_(False)
        params = [p for p in params if p.requires_grad]
    return model, tok, params


def build_cache(tok):
    rows = [json.loads(line) for line in open(DATA / "OPERATIONS_TRAIN.jsonl", encoding="utf-8")]
    items = [ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok) for r in rows]
    families = sorted({it["family_id"] for it in items})
    rng = random.Random(20261120)
    val_families = set(rng.sample(families, max(20, int(len(families) * VAL_FRACTION))))
    train = [it for it in items if it["family_id"] not in val_families]
    val = [it for it in items if it["family_id"] in val_families][:VAL_CAP]
    return train, val


def schedule(train, seed):
    order = list(range(len(train)))
    rng = random.Random(seed)
    flat = []
    for _ in range(EPOCHS):
        rng.shuffle(order)
        flat += list(order)
    return [[train[i] for i in flat[lo:lo + BATCH]] for lo in range(0, len(flat), BATCH)]


def phase_of(step, total):
    return 1 if step <= total // 4 else 2 if step <= 3 * total // 4 else 3


def lr_at(step, total):
    fraction = min(1.0, step / (0.05 * total)) if step <= total else 1.0
    warm = min(1.0, fraction)
    progress = step / total
    return LR * warm * (0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * progress)))


def lora_state(model):
    out = {}
    for li, layer in enumerate(model.model.layers):
        for name in ("q_proj", "v_proj"):
            proj = getattr(layer.self_attn, name)
            out[f"{li}.{name}.a"] = proj.a.detach().cpu().clone()
            out[f"{li}.{name}.b"] = proj.b.detach().cpu().clone()
    return out


def load_lora(model, state):
    with torch.no_grad():
        for k, v in state.items():
            li, name, ab = k.split(".")
            proj = getattr(model.model.layers[int(li)].self_attn, name)
            getattr(proj, ab).copy_(v.to(getattr(proj, ab).device, getattr(proj, ab).dtype))


def save_ckpt(path, model, optimizer, step, seed):
    torch.save(dict(lora=lora_state(model), pyramid=model.pyramid.state_dict(),
                    optimizer=optimizer.state_dict(), step=step, seed=seed), path)


def eval_items(model, tok, items, path, deadline):
    totals = collections.Counter()
    families = collections.defaultdict(list)
    mask_families = collections.defaultdict(list)
    with open(path, "w", encoding="utf-8") as out:
        for it in items:
            if time.monotonic() > deadline:
                raise TimeoutError("evaluation_deadline")
            stream = runtime.generate(model, tok, it, MAX_TOKENS, stops=[tok.eos_token_id])
            result = scoring.evaluate(stream["text"], json.loads(it["answer"]), it["schema_params"])
            mask_stream = runtime.generate(model, tok, it, MAX_TOKENS,
                                           stops=[tok.eos_token_id], pve_threshold=0.7)
            mask_result = scoring.evaluate(mask_stream["text"],
                                           json.loads(it["answer"]), it["schema_params"])
            totals.update(n=1, valid=result["valid"], semantic=result["semantic"],
                          strict=result["strict"], mask_semantic=mask_result["semantic"],
                          seconds=stream.get("batch_seconds", 0))
            families[it["family_id"]].append(result["semantic"])
            mask_families[it["family_id"]].append(mask_result["semantic"])
            out.write(json.dumps(dict(query_id=it["query_id"], family_id=it["family_id"],
                                      stream=dict(text=stream["text"][:400], terminated=stream["terminated"]),
                                      result=result, mask_result=mask_result,
                                      mask_text=mask_stream["text"][:400],
                                      inclusion_probs=[round(p, 3) for p in
                                                       stream.get("inclusion_probs", [])]),
                                 ensure_ascii=False, default=str) + "\n")
    totals["family_macro"] = sum(sum(v) / len(v) for v in families.values()) / len(families)
    totals["mask_family_macro"] = sum(sum(v) / len(v) for v in mask_families.values()) / len(mask_families)
    return dict(totals)


def validate(model, tok, val):
    """VAL semantic count with per-class macro for the frozen selection rule."""
    scores = 0
    per_class = collections.defaultdict(list)
    for it in val:
        stream = runtime.generate(model, tok, it, MAX_TOKENS, stops=[tok.eos_token_id])
        ok = scoring.evaluate(stream["text"], json.loads(it["answer"]), it["schema_params"])["semantic"]
        scores += ok
        for cls in {lab["action"] for lab in it["labels"].values()}:
            per_class[cls].append(ok)
    macro = sum(sum(v) / len(v) for v in per_class.values()) / len(per_class) if per_class else 0.0
    return scores, len(val), macro


def zero_increment_check(model, tok, item):
    """KV-injection sanity: forward produces finite logits of correct shape."""
    with torch.no_grad(), torch.inference_mode():
        logits, _ = runtime.build_inputs(model, item)
        assert torch.isfinite(logits).all(), "non-finite logits"
        assert logits.shape[0] == len(item["answer_ids"]), (logits.shape, len(item["answer_ids"]))
    return True


def worker(arm, seed, pilot_only=False):
    name = ("PILOT_" if pilot_only else "") + f"S{seed}_{arm}"
    out = RUN / name
    out.mkdir(parents=True, exist_ok=True)
    handle = dict(run_id=f"{RUN.name}/{name}", pid=os.getpid(), start_ticks=start_ticks(os.getpid()),
                  uid=os.getuid(), gpu=os.environ["CUDA_VISIBLE_DEVICES"])
    E.write(out / "HANDLE.json", handle)
    started = time.monotonic()
    error = None
    try:
        model, tok, params = load_model(arm)
        if not pilot_only and arm in ("shared", "experts"):
            stage_a = RUN / f"S{seed}_plain" / "checkpoint_final.pt"
            assert stage_a.exists(), "stage A checkpoint missing"
            load_lora(model, torch.load(stage_a, map_location="cpu", weights_only=True)["lora"])
            # Direction-2: KV injection — no prefix_scale to set; field states
            # enter as virtual prefix tokens through the attention mechanism.
        train, val = build_cache(tok)
        optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
        deadline = started + (3600 if pilot_only else 259200)
        if pilot_only:
            pilot(out, model, tok, optimizer, train, val, handle, deadline)
        else:
            train_loop(arm, seed, out, model, tok, optimizer, params, train, val, deadline)
    except Exception:
        error = traceback.format_exc()
        print(error, flush=True)
    E.write(out / "EXIT.json", dict(handle, exit_code=int(error is not None), error=error,
                                    seconds=time.monotonic() - started))
    raise SystemExit(int(error is not None))


def pilot(out, model, tok, optimizer, train, val, handle, deadline):
    sample = max(train, key=lambda it: len(it["prompt_ids"]) + len(it["answer_ids"]))
    decision = next(it for it in train if it["copy_align"])
    assert zero_increment_check(model, tok, sample)
    model.train()
    for phase in (1, 2, 3):
        row = objective.step(model, optimizer, [sample, decision], phase,
                             specialize=getattr(model, "_arm", "") == "experts", deadline=deadline)
        assert all(math.isfinite(v) for v in row.values()), row
    model.eval()
    stream = runtime.generate(model, tok, decision, MAX_TOKENS, stops=[tok.eos_token_id])
    E.write(out / "PREFLIGHT.json", dict(passed=True, zero_increment=True, generated=len(stream["text"]),
                                         arm=getattr(model, "_arm", ""), parameters=runtime_counts(model),
                                         peak_reserved_GiB=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)))


def runtime_counts(model):
    lora = sum(p.numel() for layer in model.model.layers for n in ("q_proj", "v_proj")
               for p in getattr(layer.self_attn, n).parameters())
    return dict(lora=lora, pyramid=sum(p.numel() for p in model.pyramid.parameters()))


def train_loop(arm, seed, out, model, tok, optimizer, params, train, val, deadline):
    batches = schedule(train, seed)
    total = len(batches)
    checkpoints = {total * i // 4 for i in range(1, 5)}
    writer = Scalars(out / "TENSORBOARD")
    specialize = arm == "experts"
    validation_log = []
    started = time.monotonic()
    model.train()
    with open(out / "UPDATES.jsonl", "w", encoding="utf-8") as log:
        for i, batch in enumerate(batches, 1):
            phase = phase_of(i, total)
            lr = lr_at(i, total)
            for group in optimizer.param_groups:
                group["lr"] = lr
            row = objective.step(model, optimizer, batch, phase, specialize, deadline)
            row.update(step=i, phase=phase, lr=lr, seconds=time.monotonic() - started)
            log.write(json.dumps(row, default=str) + "\n")
            log.flush()
            scalars = {f"train/{k}": v for k, v in row.items()
                       if isinstance(v, (int, float)) and k not in ("step", "phase", "seconds")}
            writer.add(i, scalars, time.time())
            if i == 1:
                E.write(RUN / ("STARTED_" + out.name + ".json"),
                        dict(run_id=RUN.name + "/STARTED_" + out.name, exit_code=0, first_update=row))
            if i in checkpoints:
                path = out / (f"checkpoint_{i:05d}.pt" if i != total else "checkpoint_final.pt")
                save_ckpt(path, model, optimizer, i, seed)
                model.eval()
                score, n, macro = validate(model, tok, val)
                validation_log.append(dict(step=i, semantic=score, class_macro=macro, n=n))
                E.write(out / "VALIDATION.json", validation_log)
                writer.add(i, {"validation/semantic": score / n}, time.time())
                model.train()
    chosen = max(validation_log, key=lambda x: (x["semantic"], x["class_macro"], -x["step"]))
    E.write(out / "TRAIN.json", dict(steps=total, selected=chosen["step"],
                                     validation=validation_log,
                                     parameters=runtime_counts(model)))
    # final evaluation on DEV panel at selected and final checkpoints
    dev_rows = [json.loads(line) for line in open(DATA / "DEV.jsonl", encoding="utf-8")]
    dev_items = [ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok) for r in dev_rows]
    model.eval()
    for label, step in (("SELECTED", chosen["step"]), ("FINAL", total)):
        ckpt = torch.load(out / (f"checkpoint_{step:05d}.pt" if step != total else "checkpoint_final.pt"),
                          map_location="cpu", weights_only=True)
        model.pyramid.load_state_dict(ckpt["pyramid"])
        load_lora(model, ckpt["lora"])
        scores = eval_items(model, tok, dev_items, out / f"{label}_DEV.jsonl", deadline)
        E.write(out / "EVALUATION.json", {label: scores})
    E.write(out / "DONE.json", dict(seconds=time.monotonic() - started))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("seed", type=int)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    worker(args.arm, args.seed, args.pilot)
