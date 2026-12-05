
"""OP13 objective: answer CE + four directly-supervised auxiliary interfaces.

Loss = answer_ce
      + w_aux(phase) * [ w_r * router_ce + w_i * inclusion_bce
                         + w_c * copy_align_loss + w_b * bind_loss ]

  router_ce      6-class per-schema-field action classification, class-weighted
  inclusion_bce  per-schema-field filled/omitted (the value-inclusion expert head)
  copy_align     (a) copy-target CE at aligned answer positions (the pointer must
                  be able to emit the answer token from the request), and
                  (b) activation BCE pushing the per-position copy gate to 1 at
                  aligned positions — the institutionalized OP12 lever
  bind_loss      -log(attention mass on the trusted query span) for copy fields

No gold information enters inference-time inputs; every label is text-derived
(items.py). Expert-arm phase-1 gradient scoping lives in the composer forward.
"""
import collections
import math
import time

import torch
from torch.nn import functional as F

from . import runtime

CLASSES = runtime.CLASSES
CLASS_WEIGHTS = {"base_copy": 1.0, "infer_symbol": 2.0, "infer_number": 2.0,
                 "inclusion_negative": 1.5, "nested_structure": 1.5, "transform": 2.0}
W_BIND, W_COPY, W_ROUTER = 0.5, 0.5, 1.0
W_INCLUSION, W_INFER, W_NESTED, W_TRANSFORM = 1.0, 1.0, 0.5, 0.5
# Expert class-targeted CE sits in the MAIN loss (not the aux bracket): phase-1 doubles
# the CE weight on expert-class value tokens, matching the historical target-field
# boost precedent; later phases hand over to end-to-end.
W_BASE_BY_PHASE = W_ROUTE_BY_PHASE = {1: 0.20, 2: 0.15, 3: 0.10}
W_EXP_BY_PHASE = {1: 1.0, 2: 0.5, 3: 0.25}
EXPERT_CLASSES = {"infer": ("infer_symbol", "infer_number"),
                  "nested": ("nested_structure",), "transform": ("transform",)}


def schema_field_labels(item):
    """Router/inclusion targets over ALL schema fields: action class per filled
    field, inclusion_negative for every field absent from gold."""
    labels = []
    filled = set(item["fields"])
    for f in item["schema_fields"]:
        if f in filled:
            action = item["labels"][f]["action"]
            action = "inclusion_negative" if action == "default_omit" else action
            labels.append(CLASSES.index(action))
        else:
            labels.append(CLASSES.index("inclusion_negative"))
    return labels


def router_loss(model, item, router_logits):
    targets = torch.tensor(schema_field_labels(item), device=router_logits.device)
    weights = torch.tensor([CLASS_WEIGHTS[CLASSES[t]] for t in targets],
                           device=router_logits.device)
    loss = F.cross_entropy(router_logits, targets, reduction="none")
    accurate = (router_logits.argmax(-1) == targets).float()
    return (loss * weights).mean(), accurate.mean()


def inclusion_loss(model, item, inclusion_logits):
    filled = torch.tensor([1.0 if f in item["fields"] else 0.0
                           for f in item["schema_fields"]], device=inclusion_logits.device)
    loss = F.binary_cross_entropy_with_logits(inclusion_logits, filled)
    accurate = ((inclusion_logits > 0).float() == filled).float().mean()
    return loss, accurate


def copy_align_loss(model, item, aux):
    """Copy-target CE + gate activation BCE at copy-aligned answer positions."""
    composer = model.pyramid
    request = aux["request"]
    keys = composer.copy_key(request.float())
    answer_hidden = aux["answer_hidden"]
    answer_ids = item["answer_ids"]
    request_ids = item["request_ids"]
    device = answer_hidden.device
    target_ce, activation = [], []
    for field, positions in item["copy_align"].items():
        for t in positions:
            if t >= len(answer_ids) or t >= answer_hidden.shape[0]:
                continue
            hidden_t = answer_hidden[t]
            scores = keys @ composer.copy_query(hidden_t.float())
            probs = scores.softmax(-1)
            rid = answer_ids[t]
            matching = [i for i, x in enumerate(request_ids) if x == rid]
            if not matching:
                continue  # token not copyable from request (tokenizer boundary)
            mass = probs[torch.tensor(matching, device=device)].sum()
            target_ce.append(-mass.clamp_min(1e-8).log())
            gate = torch.sigmoid(composer.copy_gate(hidden_t.float())).squeeze()
            activation.append(F.binary_cross_entropy(gate * composer.copy_mix,
                                                     torch.ones_like(gate * composer.copy_mix)))
    if not target_ce:
        zero = keys.new_zeros(())
        return zero, zero.clone(), 0
    return (torch.stack(target_ce).mean(), torch.stack(activation).mean(),
            len(target_ce))


def expert_loss(item, logits, targets):
    """Per-expert value CE, four independent slots (no cross-expert averaging).

    Each slot is the mean CE over that expert's own classes' value tokens when
    present and exactly zero otherwise: an expert's supervision strength never
    depends on which other experts happen to share the item.
    """
    slots = {}
    for expert, class_names in EXPERT_CLASSES.items():
        positions = []
        for i, f in enumerate(item["schema_fields"]):
            label = item["labels"].get(f)
            if label and label["action"] in class_names:
                positions += [t for t, s in enumerate(item["scope_fields"]) if s == i]
        if positions:
            idx = torch.tensor(positions, device=logits.device).clamp_max(len(targets) - 1)
            slots[expert] = F.cross_entropy(logits[idx], targets[idx])
        else:
            slots[expert] = logits.new_zeros(())
    return slots


def bind_loss(item, attention):
    """-log attention mass on the trusted query span for each copy field."""
    masses = []
    for f, positions in item["span_positions"].items():
        if f not in item["schema_fields"]:
            continue  # annotation extras carry no composer state
        i = item["schema_fields"].index(f)
        if i < attention.shape[0]:
            masses.append(attention[i, torch.tensor(positions, device=attention.device)].sum())
    if not masses:
        return attention.new_zeros(())
    return -torch.stack(masses).clamp_min(1e-8).log().mean()


def item_loss(model, item, phase, specialize=False):
    """specialize=True means hard routing (experts arm)."""
    logits, aux = runtime.build_inputs(model, item, specialize=specialize)
    targets = torch.tensor(item["answer_ids"], device=logits.device)
    answer_ce = F.cross_entropy(logits, targets)
    router, router_acc = router_loss(model, item, aux["router"])
    inclusion, inclusion_acc = inclusion_loss(model, item, aux["inclusion"])
    copy_target, copy_act, copy_n = copy_align_loss(model, item, aux)
    binding = bind_loss(item, aux["attention"])
    copy_loss = copy_target + copy_act
    slots = expert_loss(item, logits, targets)
    expert_ce = slots["infer"] + slots["nested"] + slots["transform"]
    base_total = W_BIND * binding + W_COPY * copy_loss
    route_total = W_ROUTER * router
    expert_total = (W_INCLUSION * inclusion + W_INFER * slots["infer"]
                    + W_NESTED * slots["nested"] + W_TRANSFORM * slots["transform"])
    loss = (answer_ce
            + W_BASE_BY_PHASE[phase] * base_total
            + W_ROUTE_BY_PHASE[phase] * route_total
            + W_EXP_BY_PHASE[phase] * expert_total)
    return loss, dict(ce=float(answer_ce.detach()), expert_ce=float(expert_ce.detach()),
                      prefix_scale=float(model.pyramid.prefix_scale.detach()),
                      copy_mix=float(model.pyramid.copy_mix.detach()),
                      router=float(router.detach()),
                      inclusion=float(inclusion.detach()), copy=float(copy_loss.detach()),
                      bind=float(binding.detach()), loss=float(loss.detach()),
                      router_acc=float(router_acc), inclusion_acc=float(inclusion_acc),
                      copy_positions=copy_n)


def step(model, optimizer, batch, phase, specialize, deadline):
    optimizer.zero_grad(set_to_none=True)
    metrics = collections.Counter(items=len(batch))
    for item in batch:
        if time.monotonic() > deadline:
            raise TimeoutError("training_deadline")
        loss, row = item_loss(model, item, phase, specialize)
        (loss / len(batch)).backward()
        for k, v in row.items():
            metrics[k] += v / len(batch)
    params = [p for p in runtime.trainable_parameters(model) if p.requires_grad]
    norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
    if not math.isfinite(norm) or not math.isfinite(metrics["loss"]) or norm <= 0:
        raise RuntimeError("invalid_training_gradient")
    optimizer.step()
    return dict(metrics, grad_norm=norm)
