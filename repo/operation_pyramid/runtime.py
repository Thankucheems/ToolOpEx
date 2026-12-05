
"""OP13 runtime: clean-stack base-chain learning layer + value experts + PVE-Mask."""
import math
import time

import torch
from torch import nn
from torch.nn import functional as F

RANK = 8
CLASSES = ("base_copy", "infer_symbol", "infer_number", "inclusion_negative",
           "nested_structure", "transform")
EXPERTS = ("infer", "inclusion", "transform")  # value experts only
CLASS_TO_EXPERT = {"infer_symbol": "infer", "infer_number": "infer",
                   "inclusion_negative": "inclusion", "transform": "transform"}
# base_copy and nested_structure: no expert — pure base chain handles them


class LoRA(nn.Module):
    def __init__(self, base, rank=RANK):
        super().__init__()
        self.base = [base]
        self.a = nn.Parameter(torch.empty(rank, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        delta = F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))
        return self.base[0](x) + 2 * delta


class PyramidComposer(nn.Module):
    def __init__(self, layer, cfg):
        super().__init__()
        attn = layer.self_attn
        object.__setattr__(self, "k_proj", attn.k_proj)
        object.__setattr__(self, "v_proj", attn.v_proj)
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        hidden = cfg.hidden_size
        self.bind_q = nn.Linear(hidden, hidden, bias=False)
        nn.init.normal_(self.bind_q.weight, std=0.02)
        self.field_encode = nn.Linear(hidden, hidden, bias=False)
        nn.init.normal_(self.field_encode.weight, std=0.02)
        self.router = nn.Linear(hidden, len(CLASSES))
        self.inclusion = nn.Linear(hidden, 1)
        self.experts = nn.ModuleList([nn.Linear(hidden, hidden, bias=False)
                                      for _ in EXPERTS])
        for e in self.experts:
            nn.init.zeros_(e.weight)
        self.copy_key = nn.Linear(hidden, 64, bias=False)
        self.copy_query = nn.Linear(hidden, 64, bias=False)
        self.copy_gate = nn.Linear(hidden, 1)
        nn.init.normal_(self.copy_key.weight, std=0.02)
        nn.init.normal_(self.copy_query.weight, std=0.02)
        self.prefix_scale = nn.Parameter(torch.tensor(0.0))
        self.copy_mix = nn.Parameter(torch.tensor(0.0))
        # Independent presence pathway: completely decoupled from value experts
        self.presence_encode = nn.Linear(hidden, hidden, bias=False)
        self.presence_context = nn.Linear(hidden, hidden, bias=False)
        nn.init.normal_(self.presence_encode.weight, std=0.02)
        nn.init.normal_(self.presence_context.weight, std=0.02)

    def field_states(self, spec_embeddings):
        return self.field_encode(spec_embeddings)

    def presence_logits(self, spec_embeddings, request_embeddings):
        """Independent presence pathway — no value expert interference."""
        p_states = self.presence_encode(spec_embeddings.float())
        p_context = self.presence_context(request_embeddings.float().mean(0, keepdim=True))
        return self.inclusion(p_states + p_context).squeeze(-1)

    def evidence(self, states, request):
        kv_dtype = self.k_proj.weight.dtype
        k = self.k_proj(request.to(kv_dtype)).float()
        v = self.v_proj(request.to(kv_dtype)).float()
        q = self.bind_q(states.float())
        q = q.view(len(states), self.heads, self.head_dim).transpose(0, 1)
        repeats = self.heads // self.kv_heads
        k = k.view(len(request), self.kv_heads, self.head_dim).transpose(0, 1).repeat_interleave(repeats, 0)
        v = v.view(len(request), self.kv_heads, self.head_dim).transpose(0, 1).repeat_interleave(repeats, 0)
        attention = (q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)).softmax(-1)
        read = (attention @ v).transpose(0, 1).reshape(len(states), -1)
        return read, attention.mean(0)

    def composer_states(self, states, spec_embeddings, item_classes=None, hard_routing=False):
        router_logits = self.router(states)
        router_probs = router_logits.softmax(-1)
        if hard_routing:
            if item_classes is not None:
                field_assignments = item_classes
            else:
                field_assignments = router_probs.argmax(-1).tolist()
            expert_out = torch.zeros_like(states)
            for i, name in enumerate(EXPERTS):
                ci = [j for j, c in enumerate(CLASSES) if CLASS_TO_EXPERT.get(c) == name]
                mask = torch.tensor(
                    [1.0 if field_assignments[j] in ci else 0.0
                     for j in range(len(field_assignments))],
                    device=states.device, dtype=states.dtype)
                expert_out = expert_out + mask.unsqueeze(-1) * self.experts[i](spec_embeddings)
        else:
            expert_out = torch.zeros_like(states)
            for i, name in enumerate(EXPERTS):
                ci = [j for j, c in enumerate(CLASSES) if CLASS_TO_EXPERT.get(c) == name]
                gate = router_probs[:, ci].sum(-1, keepdim=True)
                expert_out = expert_out + gate.to(states.dtype) * self.experts[i](spec_embeddings)
        return states + expert_out, router_logits


def _class_indices_of(expert_name):
    return [i for i, c in enumerate(CLASSES) if CLASS_TO_EXPERT.get(c) == expert_name]


def load(model, tok):
    for layer in model.model.layers:
        layer.self_attn.q_proj = LoRA(layer.self_attn.q_proj).cuda()
        layer.self_attn.v_proj = LoRA(layer.self_attn.v_proj).cuda()
    torch.manual_seed(20261120)
    model.pyramid = PyramidComposer(model.model.layers[13], model.config).cuda()
    model.pyramid_layer = model.model.layers[13]
    return model


def trainable_parameters(model):
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for layer in model.model.layers:
        for proj in (layer.self_attn.q_proj, layer.self_attn.v_proj):
            params += list(proj.parameters())
    params += list(model.pyramid.parameters())
    for p in params:
        p.requires_grad_(True)
    return params


def embeddings_for(model, item):
    emb = model.get_input_embeddings()
    device = emb.weight.device
    spec = torch.stack([emb(torch.tensor(ids, device=device)).mean(0)
                        for ids in item["spec_ids"]]) if item["spec_ids"] \
        else torch.zeros(1, emb.weight.shape[1], device=device)
    request = emb(torch.tensor(item["request_ids"], device=device))
    return spec, request


def build_inputs(model, item, specialize=False):
    emb = model.get_input_embeddings()
    device = emb.weight.device
    prompt = torch.tensor(item["prompt_ids"], device=device)
    answer = torch.tensor(item["answer_ids"][:-1], device=device)
    prompt_emb = emb(prompt)[None]
    spec_embeddings, request_embeddings = embeddings_for(model, item)
    spec32, request32 = spec_embeddings.float(), request_embeddings.float()
    states = model.pyramid.field_states(spec32)
    read, attention = model.pyramid.evidence(states, request32)
    states = states + read
    def _ra(name):
        return "inclusion_negative" if name == "default_omit" else name
    classes = [CLASSES.index(_ra((item["labels"].get(f) or {"action": "base_copy"})["action"]))
               for f in item["schema_fields"]]
    composer_states, router_logits = model.pyramid.composer_states(
        states, spec32, classes, hard_routing=specialize)
    inclusion_logits = model.pyramid.presence_logits(spec_embeddings, request_embeddings)
    field_prefix = composer_states.to(prompt_emb.dtype)
    inputs = torch.cat([field_prefix[None], prompt_emb, emb(answer)[None]], 1)
    hidden = model.model(inputs_embeds=inputs, use_cache=False).last_hidden_state
    start = inputs.shape[1] - len(answer)
    logits = model.lm_head(hidden[0, start - 1:]).float()
    return logits, dict(attention=attention, router=router_logits,
                        inclusion=inclusion_logits, request=request_embeddings,
                        answer_hidden=hidden[0, start - 1:])


@torch.inference_mode()
def generate(model, tok, item, max_tokens, stops, pve_threshold=None):
    """Greedy decode with KV injection, copy mixing, and optional PVE-Mask.

    PVE-Mask: at field-name boundary positions (after '{' or ','), mask the
    leading tokens of fields whose independent presence probability falls
    below pve_threshold, preventing cascading pollution from extra fields.
    """
    emb = model.get_input_embeddings()
    device = emb.weight.device
    spec_embeddings, request_embeddings = embeddings_for(model, item)
    spec32 = spec_embeddings.float()
    states = model.pyramid.field_states(spec32)
    read, _ = model.pyramid.evidence(states, request_embeddings.float())
    composer_states, _ = model.pyramid.composer_states(
        states + read, spec32, None,
        hard_routing=getattr(model, '_arm', '') == 'experts')
    keys = model.pyramid.copy_key(request_embeddings.float())
    request_ids = torch.tensor(item["request_ids"], device=device)
    inclusion_logits = model.pyramid.presence_logits(spec_embeddings, request_embeddings)
    inclusion_probs = torch.sigmoid(inclusion_logits).tolist()

    # PVE-Mask: pre-compute leading tokens of disallowed field names
    mask_tokens = set()
    if pve_threshold is not None:
        schema_fields = item["schema_fields"]
        disallowed = {f for i, f in enumerate(schema_fields)
                      if i < len(inclusion_probs) and inclusion_probs[i] < pve_threshold}
        for f in disallowed:
            for prefix in ('{"', ',"', '"'):
                toks = tok(prefix + f, add_special_tokens=False)["input_ids"]
                if toks:
                    mask_tokens.add(toks[0])
            bare = tok(f, add_special_tokens=False)["input_ids"]
            if bare:
                mask_tokens.add(bare[0])

    inputs = emb(torch.tensor(item["prompt_ids"], device=device))[None]
    width = inputs.shape[1]
    mask = torch.ones((1, width), device=device, dtype=torch.long)
    past = None
    generated = []
    for _ in range(max_tokens):
        result = model.model(inputs_embeds=inputs, attention_mask=mask,
                             past_key_values=past, use_cache=True, return_dict=True)
        hidden_t = result.last_hidden_state[:, -1]
        token_logits = model.lm_head(hidden_t).float()
        gate = torch.sigmoid(model.pyramid.copy_gate(hidden_t.float())).squeeze()
        token = int(token_logits.argmax(-1))
        if float(model.pyramid.copy_mix) != 0.0:
            scores = keys @ model.pyramid.copy_query(hidden_t[0].float())
            probs = token_logits.softmax(-1)[0]
            copy_vocab = torch.zeros_like(probs)
            copy_vocab.index_add_(0, request_ids, scores.softmax(-1))
            weight = gate * model.pyramid.copy_mix
            token = int(((1 - weight) * probs + weight * copy_vocab).argmax(-1))
        # PVE-Mask: at field-name boundary, block disallowed leading tokens
        if mask_tokens and generated:
            decoded_tail = tok.decode(generated[-4:], skip_special_tokens=False)
            stripped = decoded_tail.rstrip()
            if stripped.endswith('{') or stripped.endswith(',') or \
               stripped.endswith('{"') or stripped.endswith(',"'):
                for t in mask_tokens:
                    if 0 <= t < token_logits.shape[-1]:
                        token_logits[0, t] = -float('inf')
                token = int(token_logits.argmax(-1))
        generated.append(token)
        if token in stops:
            break
        past = result.past_key_values
        inputs = emb(torch.tensor([[token]], device=device))
        mask = F.pad(mask, (0, 1), value=1)
    ended = generated[-1] in stops
    text = tok.decode(generated[:-1] if ended else generated, skip_special_tokens=False)
    return dict(text=text, terminated=ended, input_tokens=width, output_tokens=len(generated),
                batch_seconds=0.0, batch_size=1, stop_id=generated[-1] if ended else None,
                inclusion_probs=inclusion_probs)
