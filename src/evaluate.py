"""W1-02: fixed, no-cache S1 evaluation of the hot native BF16 model."""

from __future__ import annotations

import hashlib
import json
import math
import random
import unicodedata
from collections import Counter

import torch

from . import decision as d


_LETTERS = "ABCDEFGHIJKLMNOP"
_VIEWS = ("original", "shuffled", "canonical")
_MID = (0.2, 0.8)
_NLL_FLOOR = 1e-45


def _option_ids(tokenizer):
    encoded = [tuple(d.encode(tokenizer, letter)) for letter in _LETTERS]
    d.need(all(len(ids) == 1 for ids in encoded), "A–P must be single tokens")
    ids = [piece[0] for piece in encoded]
    d.need(len(set(ids)) == len(_LETTERS), "A–P token IDs must be distinct")
    return ids


def _prefix(tokenizer, state, question, descriptions, order):
    options = "\n".join(
        f"{_LETTERS[j]}. {descriptions[i]}" for j, i in enumerate(order)
    )
    messages = [
        {"role": "system", "content": "Choose the best option. Reply with its displayed letter only."},
        {"role": "user", "content": f"State:\n{state}\n\nQuestion:\n{question}\n\nOptions:\n{options}"},
    ]
    return d.build_shared_prefix(
        tokenizer, messages, {"assistant_prefix_suffix": "<|im_start|>assistant\n"}
    )


@torch.no_grad()
def check_base(model, tokenizer, cfg) -> dict:
    """Read-only preflight for the native instance retained by the smoke runner."""
    d.need(type(model).__name__ == "Qwen3_5ForConditionalGeneration", "Expected native r.model")
    tc = model.config.text_config
    layout = tuple(tc.layer_types)
    modules = dict(model.named_modules())
    params = tuple(model.parameters())
    head = model.lm_head
    d.need(layout == d.TEXT_LAYOUT and tc.num_hidden_layers == len(d.TEXT_LAYOUT)
           and not any(m.training for m in modules.values())
           and all(p.device == torch.device("cuda:0") for p in params),
           "Expected the smoke text layout in eval on cuda:0")
    d.need(isinstance(head, torch.nn.Linear)
           and model.get_input_embeddings().weight.dtype == head.weight.dtype == torch.bfloat16
           and (head.bias is None or head.bias.dtype == torch.bfloat16)
           and not getattr(model.config, "output_hidden_states", False)
           and not getattr(tc, "output_hidden_states", False),
           "Expected native BF16 embeddings/head without hidden-state outputs")

    tf32 = {
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
    }
    d.need(not any(tf32.values()), "Disable TF32 as in W1-01")

    expected = set()
    for i, kind in enumerate(layout):
        root = f"model.language_model.layers.{i}"
        attn, projections = (
            ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")) if kind == d.FULL
            else ("linear_attn", ("in_proj_qkv", "in_proj_z", "out_proj"))
        )
        expected.update(f"{root}.{attn}.{name}" for name in projections)
        expected.update(f"{root}.mlp.{name}" for name in ("gate_proj", "up_proj", "down_proj"))
    attached = {n: m for n, m in modules.items() if hasattr(m, "lora_A") or hasattr(m, "lora_B")}
    d.need(len(attached) == 200 and set(attached) == expected, "Smoke LoRA targets changed")
    nonzero_b = []
    for name, layer in attached.items():
        d.need(set(layer.lora_A) == set(layer.lora_B) == {"default"}
               and not layer.merged and not layer.disable_adapters
               and tuple(layer.active_adapters) == ("default",)
               and layer.get_base_layer().weight.dtype == torch.bfloat16,
               f"Expected an active, unmerged default adapter on the BF16 base: {name}")
        b = layer.lora_B["default"]
        d.need(b.bias is None, f"Unexpected LoRA B bias: {name}")
        nonzero_b.append(torch.count_nonzero(b.weight))
    d.need(torch.stack(nonzero_b).sum().item() == 0, "Default LoRA B weights are not all zero")

    ids = _option_ids(tokenizer)
    pad = tokenizer.pad_token_id
    d.need(pad is not None and all(0 <= i < head.out_features for i in [pad, *ids]),
           "Pad or option ID is outside the native vocabulary")
    probe = _prefix(tokenizer, "No additional state.", "Which integer is even?", ["2", "3"], [0, 1])
    prefix_ids = tuple(d.encode(tokenizer, probe))
    d.need(all(tuple(d.encode(tokenizer, probe + letter)) == prefix_ids + (tid,)
               for letter, tid in zip(_LETTERS, ids, strict=True)),
           "A–P are not stable at the direct assistant boundary")
    return {
        "ok": True,
        "model_class": type(model).__name__,
        "device": "cuda:0",
        "eval": True,
        "floating_parameter_dtypes": dict(Counter(
            str(p.dtype) for p in params if p.is_floating_point()
        )),
        "tf32_controls": tf32,
        "unmerged_default_zero_b": len(nonzero_b),
        "option_ids": dict(zip(_LETTERS, ids, strict=True)),
        "s1_boundary_ok": True,
    }


def encode_orders(tokenizer, row, cfg) -> dict[str, tuple[tuple[int, ...], list[int]]]:
    """Encode split views. order[j] is the original index of display slot j."""
    options = row["options"]
    k = len(options)
    d.need(2 <= k <= len(_LETTERS), f"Invalid option count for {row['id']}")
    descriptions = [option["description"] for option in options]
    state = row["state"]
    if row["state_is_json"]:
        state = json.dumps(json.loads(state), ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    original = list(range(k))
    shuffled = original.copy()
    digest = hashlib.sha256(f"{cfg['seed']}\0{row['id']}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    while shuffled == original:
        rng.shuffle(shuffled)

    # Normalize only the sort key, never the displayed descriptions or scores.
    canonical = sorted(original, key=lambda i: (
        " ".join(unicodedata.normalize("NFKC", descriptions[i]).casefold().split()),
        descriptions[i], options[i]["id"],
    ))
    return {
        name: (
            tuple(d.encode(tokenizer, _prefix(tokenizer, state, row["question"], descriptions, order))),
            order,
        )
        for name, order in zip(_VIEWS, (original, shuffled, canonical), strict=True)
    }


@torch.no_grad()
def predict_shard(model, tokenizer, rows, cfg) -> list[dict]:
    """Run the three S1 views, returning JSON-ready records in input row order."""
    limit, budget = cfg["max_tokens"], cfg["batch_tokens"]
    batch_size, max_pad = cfg["batch_size"], cfg["max_pad"]
    d.need(batch_size > 0 and max_pad >= 0, "Invalid batch limits")
    jobs, predictions = [], []
    for i, row in enumerate(rows):
        predictions.append({
            "id": row["id"],
            "label": int(row["label"]),
            "target_distribution": [float(x) for x in row["target_distribution"]],
            "views": dict.fromkeys(_VIEWS),
        })
        for name, (ids, order) in encode_orders(tokenizer, row, cfg).items():
            d.need(0 < len(ids) <= min(limit, budget),
                   f"S1 {name} exceeds context or singleton token budget: {row['id']}")
            jobs.append((ids, i, name, order))
    if not jobs:
        return predictions
    jobs.sort(key=lambda job: len(job[0]))

    runner = d.Runner(model, tokenizer, limit)
    head = model.lm_head
    ix = torch.tensor(_option_ids(tokenizer), dtype=torch.long, device=head.weight.device)
    weight = head.weight.index_select(0, ix).float()
    bias = None if head.bias is None else head.bias.index_select(0, ix).float()
    slots = torch.arange(len(_LETTERS), device=ix.device)
    last = []

    def capture(_head, args):
        h = args[0]
        d.need(h.ndim == 3 and h.shape[1] == 1, "Expected logits_to_keep=1 at lm_head")
        last.append(h[:, -1, :].detach().to(dtype=torch.float32, copy=True))

    hook = head.register_forward_pre_hook(capture)
    try:
        start = 0
        while start < len(jobs):
            lo = len(jobs[start][0])
            end = start + 1
            while end < len(jobs) and end - start < batch_size:
                hi = len(jobs[end][0])
                if hi - lo > max_pad or hi * (end - start + 1) > budget:
                    break
                end += 1
            batch = jobs[start:end]
            ids, mask = d.left_pad([job[0] for job in batch], runner.pad, runner.device)
            state = runner._call(ids, mask, None, False)
            d.need(len(last) == 1 and state.logits.dtype == torch.bfloat16,
                   "Expected one lm_head invocation and native BF16 logits")

            with torch.autocast(device_type="cuda", enabled=False):
                sizes = torch.tensor([len(job[3]) for job in batch], device=ix.device)
                valid = slots[None, :] < sizes[:, None]
                selected = torch.nn.functional.linear(last.pop(), weight, bias)
                probs = selected.masked_fill(~valid, -torch.inf).softmax(dim=-1)
                native = state.logits.float()
                native_options = native.index_select(-1, ix).masked_fill(~valid, -torch.inf)
                mass = (native_options.logsumexp(-1) - native.logsumexp(-1)).exp()
                packed = torch.cat((probs, mass[:, None]), dim=-1).cpu()
            d.need(bool(packed.isfinite().all()), "Non-finite S1 readout")
            for (_, i, name, order), values in zip(batch, packed.tolist(), strict=True):
                restored = [0.0] * len(order)
                for j, original_i in enumerate(order):
                    restored[original_i] = values[j]
                predictions[i]["views"][name] = {
                    "probs": restored, "mass": values[-1], "order": order,
                }
            start = end
    finally:
        hook.remove()
    return predictions


def _top1(probs):
    return max(range(len(probs)), key=probs.__getitem__)


def _calibration(observations, bins):
    if not observations:
        return None, None
    residuals = [0.0] * bins
    for confidence, correct in observations:
        residuals[min(int(bins * confidence), bins - 1)] += confidence - correct
    n = len(observations)
    return sum(map(abs, residuals)) / n, sum(residuals) / n


def summarize(predictions, cfg) -> dict:
    n, bins = len(predictions), cfg["ece_bins"]
    d.need(bins > 0, "ece_bins must be positive")

    def avg(total):
        return total / n if n else None

    views = {}
    for name in _VIEWS:
        observations, masses = [], []
        hard_brier = hard_nll = soft_brier = soft_nll = soft_hit = tvd = 0.0
        correct = flips = 0
        for row in predictions:
            view = row["views"][name]
            p, q = view["probs"], row["target_distribution"]
            original = row["views"]["original"]["probs"]
            label, top = row["label"], _top1(p)
            hit = int(top == label)
            logs = [math.log(max(x, _NLL_FLOOR)) for x in p]
            correct += hit
            observations.append((p[top], hit))
            hard_brier += 0.5 * sum((x - (j == label)) ** 2 for j, x in enumerate(p))
            hard_nll -= logs[label]
            soft_brier += 0.5 * sum((x - y) ** 2 for x, y in zip(p, q, strict=True))
            soft_nll -= sum(y * logp for y, logp in zip(q, logs, strict=True))
            soft_hit += q[top]
            masses.append(view["mass"])
            flips += int(top != _top1(original))
            tvd += 0.5 * sum(abs(x - y) for x, y in zip(p, original, strict=True))

        mid = [(c, hit) for c, hit in observations if _MID[0] <= c <= _MID[1]]
        ece, gap = _calibration(observations, bins)
        mid_ece, mid_gap = _calibration(mid, bins)
        views[name] = {
            "hard": {
                "accuracy": avg(correct), "brier": avg(hard_brier), "nll": avg(hard_nll),
                "ece": ece, "signed_calibration_gap": gap,
                "mid_ece": mid_ece, "mid_signed_calibration_gap": mid_gap,
                "mid_n": len(mid), "mid_fraction": avg(len(mid)),
            },
            "soft": {
                "brier": avg(soft_brier), "nll": avg(soft_nll),
                "expected_top1_hit": avg(soft_hit),
            },
            "raw_mass": {"mean": avg(sum(masses)), **d.stats(masses)},
            "flip_rate_vs_original": avg(flips),
            "mean_tvd_vs_original": avg(tvd),
        }
    return {
        "n": n, "ece_bins": bins, "mid_interval": list(_MID),
        "nll_probability_floor": _NLL_FLOOR, "views": views,
    }


def print_summary(split, metrics):
    def fmt(value, spec=".4f"):
        return "--" if value is None else format(value, spec)

    print(f"{split} S1 N={metrics['n']} | H=stored label, S=soft target | Flip/TVD vs original")
    columns = (
        "H_Acc", "H_Brier", "H_NLL", "H_ECE", "H_MidECE", "MidFrac", "H_Gap",
        "H_MidGap", "S_Brier", "S_NLL", "S_Top1Hit", "Mass_p50", "Flip", "TVD_mean",
    )
    print(f"{'view':10}" + "".join(f"{column:>11}" for column in columns))
    for name in _VIEWS:
        view = metrics["views"][name]
        h, s = view["hard"], view["soft"]
        values = (
            fmt(h["accuracy"]), fmt(h["brier"]), fmt(h["nll"]), fmt(h["ece"]),
            fmt(h["mid_ece"]), fmt(h["mid_fraction"]),
            fmt(h["signed_calibration_gap"], "+.4f"), fmt(h["mid_signed_calibration_gap"], "+.4f"),
            fmt(s["brier"]), fmt(s["nll"]), fmt(s["expected_top1_hit"]),
            fmt(view["raw_mass"]["p50"], ".2e"),
            fmt(view["flip_rate_vs_original"]), fmt(view["mean_tvd_vs_original"]),
        )
        print(f"{name:10}" + "".join(f"{value:>11}" for value in values))
