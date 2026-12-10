"""Week 1 smoke: native Qwen3.5 text inputs, Transformers 5.27.0 only."""

from __future__ import annotations

import copy
import math
import random
import re
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, replace

import torch
from transformers.cache_utils import DynamicCache


FULL = "full_attention"
LINEAR = "linear_attention"
TEXT_LAYOUT = (LINEAR, LINEAR, LINEAR, FULL) * 8
FIRST_FULL = TEXT_LAYOUT.index(FULL)
DRAFT = "Check the listed value.\n"


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def checked(fn, *args):
    """Keep a failing probe visible in the final report instead of losing earlier evidence."""
    try:
        return fn(*args)
    except Exception as exc:
        return {"ok": False, "error": f"{fn.__name__}: {type(exc).__name__}: {exc}"}


def audit_lora_targets(model, wrapper, originals, cfg):
    r = cfg["r"]
    paths = sorted(originals)
    attached = {n for n, m in model.named_modules()
                if hasattr(m, "lora_A") or hasattr(m, "lora_B")}
    expected = {f"{n}.lora_{ab}.default.weight" for n in paths for ab in ("A", "B")}
    params = dict(model.named_parameters())
    trainable = {n for n, p in params.items() if p.requires_grad}
    ab_names = {n for n in params if ".lora_A." in n or ".lora_B." in n}
    forbidden = [p for p in attached if any(s in p for s in cfg["forbidden_substrings"])]
    need(len(paths) == cfg["expected_module_count"] == 200
         and attached == set(paths) and trainable == ab_names == expected
         and not forbidden, "LoRA path, trainable-set or forbidden-target mismatch")
    need({id(p) for p in wrapper.parameters() if p.requires_grad}
         == {id(params[n]) for n in expected}, "Trainable parameter outside the native model")
    for path, base in originals.items():
        layer = model.get_submodule(path)
        need(layer.get_base_layer() is base
             and set(layer.lora_A) == set(layer.lora_B) == {"default"}
             and tuple(layer.lora_A["default"].weight.shape) == (r, base.in_features)
             and tuple(layer.lora_B["default"].weight.shape) == (base.out_features, r),
             f"Wrong LoRA binding at {path}")
    n_params = sum(params[n].numel() for n in expected)
    need(n_params == r * sum(m.in_features + m.out_features for m in originals.values()),
         "LoRA parameter-count mismatch")
    return {"ok": True, "matched_count": len(paths), "trainable_tensors": len(expected),
            "trainable_parameters": n_params, "forbidden_hits": forbidden, "paths": paths}


def load_model(cfg):
    from huggingface_hub import HfApi
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    mc, lc = cfg["model"], cfg["lora"]
    need(mc["load_mode"] == "native_conditional_generation" and mc["dtype"] == "bfloat16",
         "This smoke run requires the native conditional-generation model in BF16")
    revision = HfApi().model_info(mc["model_id"], revision=mc["revision"]).sha
    need(isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision),
         "Could not resolve the model repository revision")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        mc["model_id"], revision=revision, dtype=torch.bfloat16,
        device_map={"": 0}, use_safetensors=True, attn_implementation="sdpa",
    )
    tc = model.config.text_config
    types = tuple(tc.layer_types)
    need(tc.num_hidden_layers == 32 and types == TEXT_LAYOUT,
         f"Unexpected text layer layout: {types}")
    need(tuple(lc[FULL]) == ("q_proj", "k_proj", "v_proj", "o_proj")
         and tuple(lc[LINEAR]) == ("in_proj_qkv", "in_proj_z", "out_proj")
         and tuple(lc["mlp"]) == ("gate_proj", "up_proj", "down_proj"),
         "The smoke projection whitelist changed")
    originals = {}
    for i, kind in enumerate(types):
        attn = "self_attn" if kind == FULL else "linear_attn"
        for group, names in ((attn, lc[kind]), ("mlp", lc["mlp"])):
            for name in names:
                path = f"model.language_model.layers.{i}.{group}.{name}"
                module = model.get_submodule(path)
                need(isinstance(module, torch.nn.Linear), f"Not a native linear: {path}")
                originals[path] = module
    model.requires_grad_(False)
    pattern = r"\A(?:" + "|".join(re.escape(p) for p in originals) + r")\Z"
    wrapped = get_peft_model(model, LoraConfig(
        r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
        target_modules=pattern, bias="none", init_lora_weights=True,
    ), autocast_adapter_dtype=False)
    need(wrapped.get_base_model() is model, "PEFT no longer wraps this native instance")
    audit = audit_lora_targets(model, wrapped, originals, lc)
    audit["layer_types"] = list(types)
    audit["floating_parameter_dtypes"] = dict(Counter(
        str(p.dtype) for p in model.parameters() if p.is_floating_point()))
    need(all(t.device == torch.device("cuda:0")
             for t in (*model.parameters(), *model.buffers())), "Model is not on cuda:0")
    wrapped.eval()
    # The single default adapter lives in the native modules. Use the native forward.
    tokenizer = AutoTokenizer.from_pretrained(mc["model_id"], revision=revision,
                                              trust_remote_code=False)
    tokenizer.padding_side = "left"
    need(tokenizer.pad_token_id is not None, "Tokenizer has no native pad ID")
    return model, tokenizer, audit, revision


def encode(tokenizer, text):
    return tuple(tokenizer.encode(text, add_special_tokens=False))


@dataclass(frozen=True)
class Controls:
    opening: tuple
    end: int
    tail: tuple
    budget: int

    @property
    def closing(self):
        return (self.end,) + self.tail

    @property
    def last_body(self):
        return self.budget - len(self.opening) - len(self.closing)


def controls(tokenizer, proto):
    opening = encode(tokenizer, proto["think_open"])
    start, = encode(tokenizer, "<think>")
    end, = encode(tokenizer, "</think>")
    tail = encode(tokenizer, "\n")
    ctl = Controls(opening, end, tail, proto["max_think_tokens"])
    need(bool(tail) and opening == (start,) + tail
         and encode(tokenizer, proto["think_close"]) == ctl.closing
         and start != end and ctl.budget == 64 and ctl.last_body > 2,
         "Unexpected thinking control IDs or budget")
    return ctl


def build_shared_prefix(tokenizer, messages, proto):
    base = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return base + proto["assistant_prefix_suffix"]


@dataclass(frozen=True)
class Case:
    uid: int
    length: int
    k: int
    messages: list
    text: str
    ids: tuple


def make_case(tokenizer, proto, length, k, uid, seed):
    labels = proto["option_labels"][:k]
    target = random.Random(seed + uid).randrange(k)
    choices = " ".join(f"{a}={i}" for i, a in enumerate(labels))
    n = 0
    for _ in range(8):
        messages = [
            {"role": "system", "content": "Return only the matching letter."},
            {"role": "user", "content":
             f"Match {target}. Ref {uid}.\n" + " x" * n + "\nChoices: " + choices},
        ]
        text = build_shared_prefix(tokenizer, messages, proto)
        ids = encode(tokenizer, text)
        if len(ids) == length:
            return Case(uid, length, k, messages, text, ids)
        n += length - len(ids)
        if n < 0:
            break
    raise ValueError(f"Cannot realize token length {length} for case {uid}, K={k}")


def make_cases(tokenizer, cfg):
    spec = cfg["probes"]
    grid = [(length, k) for length in spec["prompt_len_buckets"]
            for k in spec["option_counts"] for _ in range(8)]
    need(spec["num_samples"] == len(grid) == 128, "Wrong fixture grid size")
    return [make_case(tokenizer, cfg["protocol"], length, k, i, cfg["seed"])
            for i, (length, k) in enumerate(grid)]


def fixed_pair(tokenizer, case, proto, ctl, draft=DRAFT):
    text = case.text + proto["think_open"] + draft + proto["think_close"]
    full = encode(tokenizer, text)
    suffix = ctl.opening + encode(tokenizer, draft) + ctl.closing
    need(full == case.ids + suffix and len(suffix) <= ctl.budget,
         f"Fixed draft does not preserve the causal boundary: case {case.uid}")
    return full, suffix


def audit_option_tokens(tokenizer, labels, case, proto):
    s15 = case.text + proto["think_open"] + DRAFT + proto["think_close"]
    bases = ((case.text, case.ids), (s15, encode(tokenizer, s15)))
    tokens, issues = {}, []
    need(tuple(labels) == tuple("ABCDEFGHIJKLMNOP"), "Expected 16 distinct A–P labels")
    for label in labels:
        bare = encode(tokenizer, label)
        if len(bare) != 1 or any(encode(tokenizer, text + label) != ids + bare
                                 for text, ids in bases):
            issues.append(f"Not a stable single ID at both boundaries: {label}")
        else:
            tokens[label] = bare[0]
    if len(set(tokens.values())) != len(tokens):
        issues.append("Option IDs are not distinct")
    return {"ok": not issues, "token_ids": tokens, "issues": issues}


def cache_shape(cache):
    need(type(cache) is DynamicCache and not getattr(cache, "offloading", False)
         and len(cache.layers) == 32, "Unsupported cache: expected non-offloaded DynamicCache")
    keys = getattr(cache.layers[FIRST_FULL], "keys", None)
    need(isinstance(keys, torch.Tensor) and keys.ndim == 4 and keys.shape[-2] > 0,
         "Missing physical KV extent at full-attention layer 3")
    return keys.shape[0], keys.shape[-2]


def _layout(cache, types):
    # v5.3 used four parallel lists. Its cache helpers can be audited separately
    # from the v5.27 forward contract used by Runner.
    if type(cache).__name__ == "Qwen3_5DynamicCache":
        need(tuple(cache.layer_types) == tuple(types) == TEXT_LAYOUT,
             "Unknown legacy Qwen3.5 cache layout")
        meta = (tuple(cache.layer_types), tuple(cache.transformer_layers), cache.last_linear_layer)
        rows = {}
        kv = ("key_cache", "value_cache")
        linear = ("conv_states", "recurrent_states")
        for name in kv + linear:
            slots = getattr(cache, name)
            for i, (kind, t) in enumerate(zip(types, slots, strict=True)):
                if (name in kv) == (kind == FULL):
                    need(isinstance(t, torch.Tensor) and t.ndim >= 3,
                         f"Uninitialized {name} at layer {i}")
                    rows[i, name] = t
                else:
                    need(t is None, f"Unexpected {name} at layer {i}")
        need(len({t.shape[0] for t in rows.values()}) == 1
             and len({t.shape[-2] for (_, n), t in rows.items() if n in kv}) == 1,
             "Inconsistent legacy cache batch or length")
        return rows, {}, meta

    b, w = cache_shape(cache)
    rows, counters, meta = {}, {}, []
    for i, (layer, kind) in enumerate(zip(cache.layers, types, strict=True)):
        fields = ("device", "dtype", "is_initialized")
        if kind == FULL:
            for name in ("keys", "values"):
                t = getattr(layer, name, None)
                need(isinstance(t, torch.Tensor) and t.ndim == 4
                     and (t.shape[0], t.shape[-2]) == (b, w), f"Invalid KV layout: layer {i}")
                rows[i, name] = t
        elif kind == LINEAR:
            fields += ("number_of_states", "is_conv_states_initialized",
                       "is_recurrent_states_initialized", "has_previous_state",
                       "conv_kernel_size", "record_past")
            for name in ("conv_states", "recurrent_states"):
                states = getattr(layer, name, None)
                flags = getattr(layer, f"is_{name}_initialized", None)
                need(isinstance(states, dict) and isinstance(flags, dict)
                     and set(states) == set(flags) == set(range(layer.number_of_states))
                     and bool(states), f"Invalid linear state layout: layer {i}")
                for j, t in states.items():
                    need(flags[j] and isinstance(t, torch.Tensor) and t.ndim > 0
                         and t.shape[0] == b, f"Invalid {name}[{j}]: layer {i}")
                    rows[i, name, j] = t
            counter = getattr(layer, "cumulative_length_linear", None)
            need(isinstance(counter, torch.Tensor) and counter.numel() == 1,
                 f"Unknown linear counter: layer {i}")
            counters[i] = counter
        else:
            raise RuntimeError(f"Unsupported layer type: {kind}")
        meta.append((type(layer), tuple(copy.deepcopy(getattr(layer, f, None)) for f in fields)))
    return rows, counters, meta


def _same_tensors(a, b):
    return a.keys() == b.keys() and all(
        t.dtype == b[k].dtype and t.device == b[k].device and torch.equal(t, b[k])
        for k, t in a.items())


def _same_layout(a, b):
    return a[2] == b[2] and _same_tensors(a[0], b[0]) and _same_tensors(a[1], b[1])


def _storage(layout):
    return {(t.device, t.untyped_storage().data_ptr())
            for group in layout[:2] for t in group.values() if t.numel()}


@torch.no_grad()
def clone_hybrid_cache(cache, types=TEXT_LAYOUT):
    before = _layout(cache, types)
    cloned = copy.deepcopy(cache)
    after = _layout(cloned, types)
    need(not (_storage(before) & _storage(after)) and _same_layout(before, after),
         "Cache clone aliases source storage or changes its state")
    return cloned


@torch.no_grad()
def select_hybrid_cache(cache, indices, types=TEXT_LAYOUT, *, preserve=True):
    # preserve=False transfers ownership; only the selected rows survive.
    if preserve:
        cache = clone_hybrid_cache(cache, types)
    rows, counters, meta = _layout(cache, types)
    expected = {k: t.index_select(0, indices.to(t.device)) for k, t in rows.items()}
    counts = {k: t.clone() for k, t in counters.items()}
    cache.reorder_cache(indices)
    need(_same_layout((expected, counts, meta), _layout(cache, types)),
         "reorder_cache did not preserve the requested KV/linear rows and metadata")
    return cache


def left_pad(sequences, pad, device):
    w = max(map(len, sequences))
    ids = [[pad] * (w - len(s)) + list(s) for s in sequences]
    mask = [[0] * (w - len(s)) + [1] * len(s) for s in sequences]
    return (torch.tensor(ids, dtype=torch.long, device=device),
            torch.tensor(mask, dtype=torch.long, device=device))


@dataclass(frozen=True)
class State:
    cache: DynamicCache | None
    mask: torch.Tensor
    logits: torch.Tensor


class Runner:
    def __init__(self, model, tokenizer, max_seq_len):
        self.model = model
        self.types = tuple(model.config.text_config.layer_types)
        self.device = torch.device("cuda:0")
        self.pad = tokenizer.pad_token_id
        self.max_seq_len = max_seq_len

    @torch.no_grad()
    def _call(self, ids, mask, cache, use_cache):
        b, n = ids.shape
        rows, width = (b, 0) if cache is None else cache_shape(cache)
        need(not self.model.training and rows == b and mask.shape == (b, width + n)
             and 0 < n <= width + n <= self.max_seq_len, "Invalid eval/context shape")
        pos = (mask.long().cumsum(dim=-1) - 1).masked_fill(mask == 0, 0)[:, -n:]
        with torch.autocast(device_type="cuda", enabled=False):
            out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                             cache=cache, use_cache=use_cache, logits_to_keep=1)
        if use_cache:
            need(cache_shape(out.cache) == (b, width + n)
                 and (cache is None or out.cache is cache), "Unexpected native cache growth")
        else:
            need(out.cache is None, "The no-cache reference returned a cache")
        return State(out.cache, mask, out.logits[:, -1, :])

    def prefill(self, sequences):
        ids, mask = left_pad(sequences, self.pad, self.device)
        return self._call(ids, mask, None, True)

    def full(self, sequence):
        ids, mask = left_pad([sequence], self.pad, self.device)
        return self._call(ids, mask, None, False)

    def step(self, state, tokens):
        ids = torch.tensor(tokens, dtype=torch.long, device=self.device).reshape(-1, 1)
        mask = torch.cat((state.mask, torch.ones_like(ids)), dim=-1)
        return self._call(ids, mask, state.cache, True)

    def take(self, state, keep, *, preserve=False):
        b, w = cache_shape(state.cache)
        need(bool(keep) and len(set(keep)) == len(keep) and all(0 <= i < b for i in keep),
             "Invalid live-row indices")
        ix = torch.tensor(keep, dtype=torch.long, device=self.device)
        cache = select_hybrid_cache(state.cache, ix, self.types, preserve=preserve)
        need(cache_shape(cache) == (len(keep), w), "Physical cache was not compacted")
        return State(cache, state.mask.index_select(0, ix), state.logits.index_select(0, ix))


@dataclass(frozen=True)
class Readout:
    probs: torch.Tensor
    mass: torch.Tensor


def readout_option_distribution(logits, option_ids, temperature=1.0):
    """Normalize only the valid options. Raw vocabulary mass is never temperature-scaled."""
    if not math.isfinite(temperature) or temperature <= 0 or len(option_ids) < 2:
        raise ValueError("Need a positive finite temperature and at least two options")
    logits = logits.float()
    ix = torch.tensor(option_ids, dtype=torch.long, device=logits.device)
    opts = logits.index_select(-1, ix)
    mass = (opts.logsumexp(-1) - logits.logsumexp(-1)).exp()
    return Readout((opts / temperature).softmax(-1), mass)


def continue_from_state_fixed_suffix(runner, state, suffix, *, preserve=True):
    if preserve:
        state = replace(state, cache=clone_hybrid_cache(state.cache, runner.types))
    for token in suffix:
        state = runner.step(state, [token])
    return state


def finite(value):
    x = float(value)
    return x if math.isfinite(x) else None


def stats(values):
    values = list(values)
    keys = ("min", "p50", "p95", "p99", "max")
    if not values or any(x is None for x in values):
        return dict.fromkeys(keys)
    xs = sorted(values)

    def q(frac):
        j = (len(xs) - 1) * frac
        lo, hi = math.floor(j), math.ceil(j)
        return xs[lo] + (j - lo) * (xs[hi] - xs[lo])

    return dict(zip(keys, map(q, (0, .5, .95, .99, 1)), strict=True))


def canary(r, tokenizer, case, cfg, ctl, option_ids):
    _, suffix = fixed_pair(tokenizer, case, cfg["protocol"], ctl)
    state = r.prefill([case.ids])
    p1 = readout_option_distribution(state.logits, option_ids)
    state = continue_from_state_fixed_suffix(r, state, suffix, preserve=False)
    p15 = readout_option_distribution(state.logits, option_ids)
    return {"s1": finite(p1.mass.item()), "s15": finite(p15.mass.item())}


def probe1(tokenizer, cfg, cases, ctl, option_ids):
    proto = cfg["protocol"]
    expected = Counter({(l, k): 8 for l in (96, 256, 640, 1400) for k in (2, 4, 8, 16)})
    actual = Counter((len(c.ids), c.k) for c in cases)
    need(actual == expected and all(c.length == len(c.ids) for c in cases), "Unbalanced token grid")
    labels = proto["option_labels"]
    for c in cases:
        decoded = tokenizer.decode(list(c.ids), skip_special_tokens=False,
                                   clean_up_tokenization_spaces=False)
        choices = decoded.split("\nChoices: ", 1)[-1].split("<|im_end|>", 1)[0].split()
        need(choices == [f"{label}={i}" for i, label in enumerate(labels[:c.k])],
             f"Decoded K/options mismatch: case {c.uid}")
        audit = audit_option_tokens(tokenizer, labels, c, proto)
        need(audit["ok"] and tuple(audit["token_ids"].values()) == option_ids,
             f"Case {c.uid}: {audit}")
    # Render and tokenize the native thinking generation prompt independently.
    native = tokenizer.apply_chat_template(
        [c.messages for c in cases], tokenize=True, add_generation_prompt=True,
        enable_thinking=True, padding=True, return_tensors="pt", return_dict=True,
        tokenizer_kwargs={"return_attention_mask": True},
    )
    ids, mask = left_pad([c.ids for c in cases], tokenizer.pad_token_id, "cpu")
    opener = torch.tensor(ctl.opening, dtype=torch.long).expand(len(cases), -1)
    ids_ok = torch.equal(native["input_ids"], torch.cat((ids, opener), dim=1))
    mask_ok = torch.equal(native["attention_mask"],
                          torch.cat((mask, torch.ones_like(opener)), dim=1))
    return {"ok": ids_ok and mask_ok, "native_ids_equal": ids_ok,
            "native_mask_equal": mask_ok, "grid": {f"{l}x{k}": n for (l, k), n in actual.items()},
            "option_boundaries_ok": True}


@contextmanager
def fp32_compute(model):
    param_dtypes = {n: t.dtype for n, t in model.named_parameters() if t.is_floating_point()}
    buffer_dtypes = {n: t.dtype for n, t in model.named_buffers() if t.is_floating_point()}
    need(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,
         "TF32 must be disabled")
    with torch.no_grad():
        try:
            model.float()
            need(all(t.dtype == torch.float32 for t in (*model.parameters(), *model.buffers())
                     if t.is_floating_point()), "FP32 conversion incomplete")
            yield
        finally:
            for n, t in model.named_parameters():
                if n in param_dtypes and t.dtype != param_dtypes[n]:
                    t.data = t.detach().to(dtype=param_dtypes[n])
            for n, t in model.named_buffers():
                if n in buffer_dtypes and t.dtype != buffer_dtypes[n]:
                    path, _, name = n.rpartition(".")
                    owner = model.get_submodule(path) if path else model
                    setattr(owner, name, t.to(dtype=buffer_dtypes[n]))


def comparison(got, ref, gap):
    d = finite((got.probs - ref.probs).abs().max().item())
    top = ref.probs[0].topk(2).values
    high = bool((top[0] - top[1] >= gap).item())
    flip = bool((got.probs.argmax(-1) != ref.probs.argmax(-1)).item())
    return d, high, flip


def comparisons(pairs):
    return {"n": len(pairs), "abs_error": stats(p[0] for p in pairs),
            "high_margin_n": sum(p[1] for p in pairs),
            "high_margin_flips": sum(p[1] and p[2] for p in pairs)}


def _parity(r, tokenizer, cfg, cases, ctl, option_ids):
    pairs, mass = [], {"s1": [], "s15_cached": [], "s15_full": []}
    gap = cfg["probes"]["gates"]["high_margin_threshold"]
    for c in cases:
        ids = option_ids[:c.k]
        full, suffix = fixed_pair(tokenizer, c, cfg["protocol"], ctl)
        ref = readout_option_distribution(r.full(full).logits, ids)
        state = r.prefill([c.ids])
        s1 = readout_option_distribution(state.logits, ids)
        cached = continue_from_state_fixed_suffix(r, state, suffix, preserve=False)
        s15 = readout_option_distribution(cached.logits, ids)
        pairs.append(comparison(s15, ref, gap))
        for key, read in zip(mass, (s1, s15, ref), strict=True):
            mass[key].append(finite(read.mass.item()))
    return {**comparisons(pairs), "mass": {key: stats(v) for key, v in mass.items()}}


def _fp32_parity(r, tokenizer, cfg, cases, ctl, option_ids):
    first = {}
    for c in cases:
        first.setdefault((c.length, c.k), c)
    need(len(first) == cfg["model"]["fp32_parity_samples"] == 16, "Wrong FP32 strata")
    with fp32_compute(r.model):
        return _parity(r, tokenizer, cfg, list(first.values()), ctl, option_ids)


def probe2(r, tokenizer, cfg, cases, ctl, option_ids):
    fp = checked(_fp32_parity, r, tokenizer, cfg, cases, ctl, option_ids)
    bf = checked(_parity, r, tokenizer, cfg, cases, ctl, option_ids)
    g = cfg["probes"]["gates"]
    a = fp.get("abs_error", {}).get("max")
    b = bf.get("abs_error", {}).get("p99")
    fp["ok"] = fp.get("n") == 16 and a is not None and a < g["fp32_max_abs_prob_diff"]
    # Report mass as a diagnostic, without imposing a minimum on an untrained model.
    bf["ok"] = (bf.get("n") == 128 and b is not None and b <= g["bf16_p99_abs_prob_diff"]
                and bf["high_margin_flips"] == 0
                and all(s["min"] is not None for s in bf["mass"].values()))
    return {"ok": fp["ok"] and bf["ok"], "fp32": fp, "bf16": bf}


def probe3(r, tokenizer, cfg, cases, ctl, option_ids):
    results = []
    for length in cfg["probes"]["prompt_len_buckets"]:
        c = next(c for c in cases if c.length == length and c.k == 16)
        drafts = [fixed_pair(tokenizer, c, cfg["protocol"], ctl, text)[1]
                  for text in (DRAFT, "Find the matching number.\n")]
        need(drafts[0] != drafts[1], "Probe 3 drafts must differ")
        state = r.prefill([c.ids])
        snapshot = clone_hybrid_cache(state.cache, r.types)
        mask, logits = state.mask.clone(), state.logits.clone()
        unchanged, outputs = True, []
        for order in ((0, 1), (1, 0)):
            branch_reads = {}
            for j in order:
                branch = continue_from_state_fixed_suffix(r, state, drafts[j], preserve=True)
                read = readout_option_distribution(branch.logits, option_ids)
                branch_reads[j] = torch.cat((read.probs.flatten(), read.mass)).cpu()
                same = (_same_layout(_layout(state.cache, r.types), _layout(snapshot, r.types))
                        and torch.equal(state.mask, mask) and torch.equal(state.logits, logits))
                unchanged = unchanged and same
                del branch
            outputs.append(branch_reads)
        delta = [finite((outputs[0][j] - outputs[1][j]).abs().max().item()) for j in (0, 1)]
        results.append({"uid": c.uid, "source_unchanged": unchanged, "abs_diff_by_draft": delta,
                        "ok": unchanged and delta == [0.0, 0.0]})
    return {"ok": len(results) == 4 and all(x["ok"] for x in results), "cases": results}


@dataclass(frozen=True)
class Decoded:
    readout: Readout
    ids: tuple
    natural: bool


def _decode(r, state, ctl, option_ids, owners, *, probe4_policy=None):
    live = list(owners)
    need(bool(live) and len(set(live)) == len(live)
         and cache_shape(state.cache)[0] == len(live), "Invalid decode owners")
    original_mask = state.mask
    original_rows = {uid: i for i, uid in enumerate(live)}
    issued = {uid: list(ctl.opening) for uid in live}
    outputs, events = {}, []

    def aligned(st, uids):
        ix = torch.tensor([original_rows[u] for u in uids], device=r.device)
        base = original_mask.index_select(0, ix)
        w, n = base.shape[-1], len(issued[uids[0]])
        extra_mask = st.mask[:, w:]
        return (all(len(issued[u]) == n for u in uids)
                and cache_shape(st.cache) == st.mask.shape == (len(uids), w + n)
                and torch.equal(st.mask[:, :w], base)
                and torch.equal(extra_mask, torch.ones_like(extra_mask)))

    for token in ctl.opening:
        state = r.step(state, [token] * len(live))
    for body in range(ctl.last_body + 1):
        # At the last admissible step, still give greedy a chance to close naturally.
        proposed = (state.logits.argmax(dim=-1).tolist() if probe4_policy is None
                    else [probe4_policy(uid, body) for uid in live])
        natural = [token == ctl.end for token in proposed]
        done = [i for i, yes in enumerate(natural) if yes or body == ctl.last_body]
        keep = [i for i in range(len(live)) if i not in done]
        sent = [ctl.end if i in done else token for i, token in enumerate(proposed)]
        state = r.step(state, sent)
        for uid, token in zip(live, sent, strict=True):
            issued[uid].append(token)
        if not done:
            continue

        before = cache_shape(state.cache)
        ended, kept = [live[i] for i in done], [live[i] for i in keep]
        if keep:
            closed = r.take(state, done, preserve=True)
            remaining = r.take(state, keep)
        else:
            closed, remaining = state, None

        for token in ctl.tail:
            closed = r.step(closed, [token] * len(ended))
            for uid in ended:
                issued[uid].append(token)
        read = readout_option_distribution(closed.logits, option_ids)
        for j, i in enumerate(done):
            uid = live[i]
            outputs[uid] = Decoded(Readout(read.probs[j:j + 1], read.mass[j:j + 1]),
                                   tuple(issued[uid]), natural[i])
        if probe4_policy is not None:
            events.append({
                "body": body, "live": live, "done": ended, "kept": kept,
                "before": before, "after_tail": cache_shape(closed.cache),
                "after_keep": None if remaining is None else cache_shape(remaining.cache),
                "row_masks_ok": aligned(closed, ended) and (
                    remaining is None or aligned(remaining, kept)),
            })
        del closed
        if remaining is None:
            break
        live, state = kept, remaining

    need(set(outputs) == set(owners), "Decode did not return every owner")
    return outputs, events


@torch.no_grad()
def probe4(r, cfg, cases, ctl, option_ids):
    spec = cfg["probes"]
    gap = spec["gates"]["high_margin_threshold"]
    s1_pairs, s15_pairs, groups = [], [], []
    for k in spec["option_counts"]:
        lengths = spec["prompt_len_buckets"]
        group = [c for length in lengths
                 for c in [x for x in cases if (x.length, x.k) == (length, k)][:2]]
        need(len(group) == 8 and Counter(c.length for c in group) == {l: 2 for l in lengths},
             f"Probe 4 needs all four lengths in the same batch: K={k}")
        ids = option_ids[:k]
        batch = r.prefill([c.ids for c in group])
        b, w = cache_shape(batch.cache)
        p1 = readout_option_distribution(batch.logits, ids)

        take = [1, 2, 5, 6]
        owners = [group[i].uid for i in take]
        selected = r.take(batch, take)
        route_ok = (cache_shape(selected.cache) == (4, w)
                    and torch.equal(selected.mask, batch.mask[take]))
        stops = dict(zip(owners, (None, 1, ctl.last_body, 5), strict=True))
        body_ids = dict(zip(owners, option_ids[:4], strict=True))

        def policy(uid, body):
            return ctl.end if stops[uid] == body else body_ids[uid]

        decoded, events = _decode(r, selected, ctl, ids, owners, probe4_policy=policy)
        del selected, batch
        expected, live = [], owners
        for body in (1, 5, ctl.last_body):
            ended = [u for u in live if stops[u] == body or body == ctl.last_body]
            kept = [u for u in live if u not in ended]
            width = w + len(ctl.opening) + body + 1
            expected.append({
                "body": body, "live": live, "done": ended, "kept": kept,
                "before": (len(live), width),
                "after_tail": (len(ended), width + len(ctl.tail)),
                "after_keep": (len(kept), width) if kept else None, "row_masks_ok": True,
            })
            live = kept

        tokens_ok = True
        for i, c in enumerate(group):
            solo = r.prefill([c.ids])
            ref = readout_option_distribution(solo.logits, ids)
            s1_pairs.append(comparison(Readout(p1.probs[i:i + 1], p1.mass[i:i + 1]),
                                       ref, gap))
            if c.uid in stops:
                stop = stops[c.uid]
                n = ctl.last_body if stop is None else stop
                suffix = ctl.opening + (body_ids[c.uid],) * n + ctl.closing
                got = decoded[c.uid]
                tokens_ok &= got.ids == suffix and got.natural == (stop is not None)
                # Independent single-row execution with the known expected suffix.
                solo = continue_from_state_fixed_suffix(r, solo, suffix, preserve=False)
                s15_pairs.append(comparison(
                    got.readout, readout_option_distribution(solo.logits, ids), gap))
            del solo
        groups.append({
            "k": k, "lengths": [c.length for c in group], "prefill_cache": (b, w),
            "uids": [c.uid for c in group], "upgraded_uids": owners,
            "route_ok": route_ok, "tokens_ok": tokens_ok, "events": events,
            "ok": route_ok and tokens_ok and events == expected,
        })

    score = comparisons(s1_pairs + s15_pairs)
    p99 = score["abs_error"]["p99"]
    return {**score, "s1": comparisons(s1_pairs), "s15": comparisons(s15_pairs),
            "groups": groups,
            "ok": (len(s1_pairs) == 32 and len(s15_pairs) == 16
                   and all(g["ok"] for g in groups) and p99 is not None
                   and p99 <= spec["gates"]["bf16_p99_abs_prob_diff"]
                   and score["high_margin_flips"] == 0)}


@dataclass
class _ModelInput:
    packed: torch.Tensor
    query: int
    context: int
    cached: int
    cache_id: int | None
    start: torch.cuda.Event
    end: torch.cuda.Event
    out_id: int | None = None
    out_width: int = 0


class _ObservedRequest:
    """Capture native forward inputs without retaining cache or output tensors."""

    def __init__(self, r, prefix):
        self.r, self.prefix = r, tuple(prefix)
        self.calls = []

    def _before(self, _model, args, kw):
        ids, mask, pos = (kw[k] for k in ("input_ids", "attention_mask", "position_ids"))
        cache = kw["cache"]
        b, width = (1, 0) if cache is None else cache_shape(cache)
        q, w = ids.shape[-1], mask.shape[-1]
        need(not args and kw["use_cache"] and b == 1 and q > 0 and w >= q
             and ids.shape == pos.shape == (1, q) and mask.shape == (1, w),
             "Unexpected native input in the single-request trace")
        # Snapshot actual IDs, mask and positions before the model can use them.
        packed = torch.cat((ids[0], mask[0], pos[0]))
        call = _ModelInput(packed, q, w, width, None if cache is None else id(cache),
                           torch.cuda.Event(enable_timing=True),
                           torch.cuda.Event(enable_timing=True))
        self.calls.append(call)
        call.start.record(torch.cuda.current_stream(self.r.device))

    def _after(self, _model, _args, out):
        call = self.calls[-1]
        call.end.record(torch.cuda.current_stream(self.r.device))
        if out.cache is not None:
            call.out_id = id(out.cache)
            call.out_width = cache_shape(out.cache)[1]

    @contextmanager
    def capture(self):
        pre = self.r.model.register_forward_pre_hook(self._before, with_kwargs=True)
        post = self.r.model.register_forward_hook(self._after)
        try:
            torch.cuda.synchronize(self.r.device)
            self.started = time.perf_counter()
            yield self
        finally:
            pre.remove()
            post.remove()

    def mark_prefilled(self):
        torch.cuda.synchronize(self.r.device)
        self.prefilled = time.perf_counter()

    def finish(self, state, issued):
        finished = self.prefilled
        if issued:
            torch.cuda.synchronize(self.r.device)
            finished = time.perf_counter()

        # Unpack once, after the measured wall-clock interval.
        need(bool(self.calls), "No forwards observed")
        frames = torch.cat([c.packed for c in self.calls]).cpu().split(
            [c.packed.numel() for c in self.calls])
        parts = [f.split((c.query, c.context, c.query))
                 for c, f in zip(self.calls, frames, strict=True)]
        first = self.calls[0]
        n_prefix = int(parts[0][1][-first.query:].eq(1).sum().item())
        cache_id = id(state.cache)
        replayed, extra, width = 0, 0, 0
        suffix_ids, suffix_pos = [], []
        ok = n_prefix == len(self.prefix) and len(self.calls) == 1 + len(issued)
        for i, (call, (ids, mask, pos)) in enumerate(zip(self.calls, parts, strict=True)):
            q = call.query
            observed_ids = tuple(ids.tolist())
            if i:
                suffix_ids.extend(observed_ids)
                suffix_pos.extend(pos.tolist())
                active_pos = pos[mask[-q:].eq(1)]
                replayed += int(((active_pos >= 0) & (active_pos < n_prefix)).sum().item())
                extra += int((active_pos >= n_prefix).sum().item())
            expected_ids = issued[i - 1:i] if i else self.prefix
            ok &= (observed_ids == expected_ids
                   and call.cache_id == (cache_id if i else None)
                   and call.out_id == cache_id and call.cached == width
                   and call.context == call.out_width == width + q
                   and bool(mask.eq(1).all().item())
                   and torch.equal(pos, torch.arange(width, width + q, dtype=pos.dtype)))
            width += q

        gpu_ms = [finite(c.start.elapsed_time(c.end)) for c in self.calls]
        return {
            "prefill_tokens": n_prefix, "prefill_physical_width": first.query,
            "recomputed_prefix_tokens": replayed, "extra_decoded_tokens": extra,
            "input_evidence_ok": (ok and replayed == 0 and extra == len(issued)
                                  and cache_shape(state.cache) == (1, width)),
            "uncached_forwards": sum(c.cache_id is None for c in self.calls),
            "forward_query_widths": [c.query for c in self.calls],
            "cache_widths_before": [c.cached for c in self.calls],
            "final_cache_width": cache_shape(state.cache)[1],
            "observed_suffix_ids": suffix_ids, "observed_suffix_positions": suffix_pos,
            "prefill_ms": 1000 * (self.prefilled - self.started),
            "continuation_ms": 1000 * (finished - self.prefilled),
            "total_ms": 1000 * (finished - self.started),
            "prefill_forward_gpu_ms": gpu_ms[0], "step_gpu_ms": gpu_ms[1:],
        }


@torch.no_grad()
def online_escalate_from_state(r, state, ctl, option_ids, observation):
    """Consume the single-row state. Start observation before its original prefill."""
    need(observation.r is r and hasattr(observation, "prefilled")
         and cache_shape(state.cache)[0] == 1 and len(observation.calls) == 1
         and observation.calls[0].out_id == id(state.cache),
         "Online escalation needs exactly one observed prefill for this S_P")
    outputs, _ = _decode(r, state, ctl, option_ids, (0,))
    out = outputs[0]
    trace = observation.finish(state, out.ids)
    head, tail = len(ctl.opening), len(ctl.closing)
    controls_ok = (out.ids[:head] == ctl.opening and out.ids[-tail:] == ctl.closing
                   and ctl.end not in out.ids[head:-tail]
                   and head + tail <= len(out.ids) <= ctl.budget
                   and (out.natural or len(out.ids) == ctl.budget))
    return {**trace, "readout": out.readout, "closed_naturally": out.natural,
            "controls_ok": controls_ok}


def plan_escalations(cases, cfg):
    uids = [c.uid for c in cases]
    rates = tuple(cfg["probes"]["escalation_rates"])
    need(len(uids) == len(set(uids)) == 128 and rates == (0.0, 0.2, 1.0),
         "Unexpected Probe 5 inputs or rates")
    random.Random(cfg["seed"]).shuffle(uids)
    return [(rate, tuple(uids[:math.floor(rate * len(uids))])) for rate in rates]


@torch.no_grad()
def _online_request(r, case, ctl, option_ids, upgrade):
    ids = option_ids[:case.k]
    observation = _ObservedRequest(r, case.ids)
    with observation.capture():
        state = r.prefill([case.ids])
        p1 = readout_option_distribution(state.logits, ids)
        observation.mark_prefilled()
        if upgrade:
            row = online_escalate_from_state(r, state, ctl, ids, observation)
            p15 = row.pop("readout")
        else:
            row = observation.finish(state, ())
            row.update(closed_naturally=None, controls_ok=True)
            p15 = None
    return {**row, "uid": case.uid, "length": case.length, "k": case.k,
            "scheduled_upgrade": upgrade, "s1_mass": finite(p1.mass.item()),
            "s15_mass": None if p15 is None else finite(p15.mass.item())}


def _probe5_rate(r, tokenizer, cfg, cases, ctl, option_ids, rate, scheduled):
    selected = set(scheduled)
    n = len(cases)
    need(len(selected) == len(scheduled) == math.floor(n * rate)
         and selected <= {c.uid for c in cases}, "Wrong scheduled upgrade set")
    torch.cuda.empty_cache()
    warmups = []
    for i, upgrade in enumerate(sorted({c.uid in selected for c in cases})):
        length = max(c.length for c in cases if (c.uid in selected) == upgrade)
        warm = make_case(tokenizer, cfg["protocol"], length, 8,
                         10000 + len(selected) * 2 + i, cfg["seed"])
        row = _online_request(r, warm, ctl, option_ids, upgrade)
        warmups.append({"uid": warm.uid, "length": length, "upgraded": upgrade,
                        "input_evidence_ok": row["input_evidence_ok"]})

    torch.cuda.synchronize(r.device)
    torch.cuda.reset_peak_memory_stats(r.device)
    rows = [_online_request(r, c, ctl, option_ids, c.uid in selected) for c in cases]
    torch.cuda.synchronize(r.device)
    peak = torch.cuda.max_memory_allocated(r.device) / 2**30
    reserved = torch.cuda.max_memory_reserved(r.device) / 2**30

    def latency(records):
        return {f: stats(x[f] for x in records)
                for f in ("prefill_ms", "continuation_ms", "total_ms")}

    upgraded = [x for x in rows if x["extra_decoded_tokens"] > 0]
    natural = sum(x["closed_naturally"] is True for x in upgraded)
    mean_extra = sum(x["extra_decoded_tokens"] for x in rows) / n
    bad = [x["uid"] for x in rows if not (
        x["input_evidence_ok"] and x["uncached_forwards"] == 1 and x["controls_ok"]
        and x["recomputed_prefix_tokens"] == 0
        and x["s1_mass"] is not None and (not x["scheduled_upgrade"] or x["s15_mass"] is not None)
        and 0 <= x["extra_decoded_tokens"] <= ctl.budget
        and (x["extra_decoded_tokens"] > 0) == x["scheduled_upgrade"])]
    gates = cfg["probes"]["gates"]
    return {
        "ok": (n == 128 and not bad and len(upgraded) == len(selected)
               and peak <= gates["max_peak_vram_gib"]
               and (rate != 0.2 or mean_extra <= gates["max_mean_tokens_at_20pct"])),
        "n": n, "target_rate": rate, "actual_rate": len(upgraded) / n,
        "scheduled_uids": list(scheduled), "warmups": warmups,
        "upgraded_n": len(upgraded), "closed_naturally_n": natural,
        "natural_close_rate": natural / len(upgraded) if upgraded else None,
        "mean_extra_tokens": mean_extra, "max_extra_tokens": max(
            x["extra_decoded_tokens"] for x in rows),
        "recomputed_prefix_tokens_total": sum(x["recomputed_prefix_tokens"] for x in rows),
        "input_or_budget_failure_uids": bad,
        "peak_allocated_gib": peak, "peak_reserved_gib": reserved,
        "wall_ms": latency(rows), "upgraded_wall_ms": latency(upgraded),
        "by_length_wall_ms": {str(l): latency([x for x in rows if x["length"] == l])
                              for l in cfg["probes"]["prompt_len_buckets"]},
        "step_gpu_ms": stats(v for x in upgraded for v in x["step_gpu_ms"]),
        "requests": rows,
    }


def probe5(r, tokenizer, cfg, cases, ctl, option_ids, plan):
    rates = {f"{rate:.0%}": checked(_probe5_rate, r, tokenizer, cfg, cases, ctl,
                                   option_ids, rate, selected)
             for rate, selected in plan}
    return {"ok": set(rates) == {"0%", "20%", "100%"}
            and all(x["ok"] for x in rates.values()), "rates": rates}
