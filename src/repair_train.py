"""W1-06B Train-only mining, frozen example plan and the two Stage B updates."""

import hashlib
import random
import time
from collections import Counter
from statistics import fmean

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint

from . import checkpoint as ck, data, decision as d, drafts, evaluate as ev, routing, stage_b, train


def _prior(exp, rows, tok, cfg):
    # Reconstruct the exact W1-04 Train locators. Missing proposals must not trigger new draws.
    items = sorted(rows, key=lambda r: len(train._original(tok, r)[0]))
    traces, parts = [], []
    for i, block in enumerate(data._chunks(items, cfg["shard_size"])):
        ids = [r["id"] for r in block]
        part = data._Artifact(exp, f"proposals-{i:03d}", {"experiment": exp.name, "ids": ids})
        d.need(part.ref, f"Missing W1-04 proposals {i}")
        records = list(data._rows([part.file("traces.jsonl")]))
        d.need([t["id"] for t in records] == ids, "Train proposal IDs changed")
        traces.extend(records)
        parts.append(part.sha)
    saved = data._Artifact(exp, "drafts", {"parts": parts})
    d.need(saved.ref and saved.sha == cfg["drafts_manifest_sha256"], "Wrong W1-04 selection")
    winners = list(data._rows([saved.file("drafts.jsonl")]))
    d.need(len(winners) == len({g["id"] for g in winners}) == 1000 and
           all(g["eligible"] and g["correct"] and g["stop"] == "natural" and g["delta_b"] > 0
               for g in winners), "Expected 1,000 frozen successes")
    return traces, winners


def _distinct(items, index, excluded, limit):
    seen = set(excluded)
    chosen = []
    for item in items:
        group = index[item["id"]]["component"]
        if group not in seen:
            seen.add(group)
            chosen.append(item)
            if len(chosen) == limit:
                break
    return chosen


def _clean(rec, decoder):
    body = rec["body"]
    if not (rec["stop"] == "natural" and decoder.cfg["min_body"] <= len(body) <= decoder.ctl.last_body):
        return False
    text = decoder.tok.decode(body, skip_special_tokens=False).strip()
    return (len(set(body)) > 3 and Counter(body).most_common(1)[0][1] < .5 * len(body)
            and bool(text) and "\ufffd" not in text and "<think>" not in text and "</think>" not in text)


def _negative(rec, row, source, cfg):
    # Raw, Train-only B0 reference for BOTH origins. No fitted temperature or routing signal.
    p, end, q = rec["s1"], rec["p_closed"], row["target_distribution"]
    gain = drafts.brier(p, q) - drafts.brier(end, q)
    wrong = ev._top1(end) != row["label"]
    return {"id": row["id"], "source": source, "body": rec["body"], "stop": rec["stop"],
            "delta_b": gain, "wrong": wrong, "WW": wrong and ev._top1(p) != row["label"],
            "high_wrong": wrong and max(end) >= cfg["wrong_confidence"], "raw_top": max(end)}


def _priority(g):
    return (not g["high_wrong"], not g["WW"], not g["wrong"], g["delta_b"], g["id"])


def _rescore(run, old, index, decoder, cfg, needed):
    # Old natural bodies get a teacher-forced B0 score under the deployment prefix.
    # Use their A2 sign only to shortlist. Never treat that sign as a B0 label.
    ranked = sorted(old, key=lambda g: (g["correct"], g["delta_b"], g["id"]))
    pool, refs = [], []
    for i, part in enumerate(data._chunks(ranked, 128)):
        art = data._Artifact(run, f"rescore-{i:02d}", {"B0": cfg["b_adapter_sha256"],
                             "candidates": data._digest(part)})
        if not art.ref:
            records = []
            items = [(g, train._original(decoder.tok, index[g["id"]])[0]) for g in part]
            for block in drafts.batches(sorted(items, key=lambda t: len(t[1])), cfg):
                trials, ids = zip(*block)
                rows = [index[g["id"]] for g in trials]
                h, state = decoder.prefill(ids)
                s1 = decoder.read(h, rows)
                tail = [decoder.ctl.opening + tuple(g["body"]) + decoder.ctl.closing for g in trials]
                last, state = decoder.extend(state, tail)
                for g, p, end in zip(trials, s1, decoder.read(last, rows), strict=True):
                    records.append({**g, "s1": p, "p_closed": end})
                del state, h, last
            art.publish([("rescored.jsonl", data._jsonl(records))])
        refs.append(art.sha)
        records = list(data._rows([art.file("rescored.jsonl")]))
        d.need(Counter(g["id"] for g in records) == Counter(g["id"] for g in part),
               "Rescored Train IDs changed")
        for g in records:
            neg = _negative(g, index[g["id"]], "old_B0_rescored", cfg)
            if neg["delta_b"] <= 0:
                pool.append(neg)
        if len({index[g["id"]]["component"] for g in pool}) >= needed:
            break
    return _distinct(sorted(pool, key=_priority), index, set(), needed), refs


def _mine(run, exp, rows, decoder, cfg):
    index = {r["id"]: r for r in rows}
    d.need(len(index) == 4000 and all(r["split"] == "train" for r in rows), "Train only")
    traces, winners = _prior(exp, rows, decoder.tok, cfg)
    won = {g["id"] for g in winners}
    # Seeded subsample of B0 positives, independent of gain magnitude.
    order = sorted(winners, key=lambda g: data._digest((cfg["seed"], "positive", g["id"])))
    pos = _distinct(order, index, set(), 750)
    d.need(len(pos) == 750, "Too few distinct positive Train components")
    positives = [{"id": g["id"], "source": "success", "body": g["body"],
                  "stop": g["stop"], "delta_b": g["delta_b"]} for g in pos]
    used = {index[g["id"]]["component"] for g in pos}
    candidates = [t for t in traces if t["id"] not in won and t["trials"]]
    ranked = sorted(candidates, key=lambda t: (t["stratum"] != "hard",
                    -(t["brier"] + .25 * t["entropy"] + .08 * (not t["mapika"])), t["id"]))
    prompts = [index[t["id"]] for t in _distinct(ranked, index, used, cfg["on_policy_prompts"])]
    d.need(len(prompts) >= 500, "Insufficient nonselected Train candidates")
    pairs, refs = routing._paired(run, "train", prompts, decoder, cfg["b_adapter_sha256"])
    on = [_negative(p, row, "B0_greedy", cfg) for row, p in zip(prompts, pairs, strict=True)
          if _clean(p, decoder)]
    eligible = sorted((g for g in on if g["delta_b"] <= 0), key=_priority)
    chosen = eligible[:cfg["on_policy_target"]]
    used.update(index[g["id"]]["component"] for g in chosen)
    old = []
    for t in candidates:
        if index[t["id"]]["component"] in used:
            continue
        trials = [g for g in t["trials"] if g["delta_b"] <= 0 and _clean(g, decoder)]
        if trials:
            g = min(trials, key=lambda v: (v["correct"], v["delta_b"]))
            old.append({"id": t["id"], "body": g["body"], "stop": g["stop"],
                        "correct": g["correct"], "delta_b": g["delta_b"]})
    extra, parts = _rescore(run, old, index, decoder, cfg, 250 - len(chosen))
    # Only substitute another verified B0-negative if one source runs short.
    both = _distinct(chosen + extra + eligible, index, set(), 250)
    d.need(len(both) == 250 and all(g["delta_b"] <= 0 for g in both),
           "Need 250 clean distinct natural negatives. Mining saved, training stopped.")
    summary = {"on_policy_prompts": len(prompts), "on_policy_natural": sum(p["stop"] == "natural" for p in pairs),
               "on_policy_clean": len(on), "on_policy_eligible": len(eligible),
               "sources": dict(Counter(g["source"] for g in both)),
               "negative_WW": sum(g["WW"] for g in both), "high_wrong": sum(g["high_wrong"] for g in both),
               "mean_negative_soft_gain": fmean(g["delta_b"] for g in both),
               "negative_non_Mapika": sum(not train._mapika(index[g["id"]]["source_dataset"]) for g in both),
               "train_pairs": [r["manifest_sha256"] for r in refs], "rescored": parts}
    return positives, both, summary


def _steps(rows, selected, decoder, cfg, *, updates=250):
    rng = random.Random(cfg["seed"])
    index = {r["id"]: r for r in rows}
    chosen = {g["id"] for g in selected}
    d.need(len(selected) == len(chosen) == len({index[i]["component"] for i in chosen}) == 4 * updates,
           "One dual row per component required")
    anchors, pos, neg = [], [], []
    pool = [r for r in rows if r["id"] not in chosen]
    rng.shuffle(pool)
    for row in pool:
        if train._eligibility(row) == "eligible" and rng.random() < .5:
            ids, order = ev.encode_orders(decoder.tok, row, cfg)["shuffled"]
        else:
            ids, order = train._original(decoder.tok, row)
        anchors.append((ids, [row["target_distribution"][j] for j in order], 0, (), row["id"]))
    for g in selected:
        row = index[g["id"]]
        success = g["source"] == "success"
        target = tuple(g["body"]) + decoder.ctl.closing
        suffix = decoder.ctl.opening + target
        d.need(g["stop"] == "natural" and len(suffix) <= 64 and success == (g["delta_b"] > 0),
               "Invalid supervision mask")
        ids = train._original(decoder.tok, row)[0] + suffix
        # Offset and CE targets are separate. A masked negative still has a full suffix.
        (pos if success else neg).append((ids, row["target_distribution"], len(suffix),
                                          target if success else (), row["id"]))
    d.need((len(anchors), len(pos), len(neg)) == (12 * updates, 3 * updates, updates), "Invalid Train mix")
    for seq in (anchors, pos, neg):
        rng.shuffle(seq)
        seq.sort(key=lambda item: len(item[0]))
    a_blocks = list(data._chunks(anchors, 12))
    dual = [sorted([*triad, bad], key=lambda item: len(item[0]))
            for triad, bad in zip(data._chunks(pos, 3), neg, strict=True)]
    rng.shuffle(a_blocks)
    rng.shuffle(dual)
    steps = list(zip(a_blocks, dual, strict=True))
    d.need(len(steps) == updates and all(len(a) == 12 and len(b) == 4 and sum(bool(v[3]) for v in b) == 3
                                     for a, b in steps), "Each update requires 12 + 3 + 1 rows")
    d.need(Counter(v[4] for step in steps for task in step for v in task) == Counter(index.keys()),
           "Every Train ID must occur exactly once")
    return steps


@torch.no_grad()
def prepare(run, exp, rows, decoder, cfg, params, b0):
    art = data._Artifact(run, "selection", {"experiment": run.name})
    if not art.ref:
        train._copy(params, load_file(str(b0)))
        pos, neg, summary = _mine(run, exp, rows, decoder, cfg)
        art.publish([("selected.jsonl", data._jsonl(pos + neg)), ("mining.json", ck._json_bytes(summary))])
    summary = art.json("mining.json")
    print(f'[Train] 750 successes + {summary["sources"]} | WW={summary["negative_WW"]} '
          f'high wrong={summary["high_wrong"]} | mean ΔB={summary["mean_negative_soft_gain"]:+.5f}', flush=True)
    steps = _steps(rows, list(data._rows([art.file("selected.jsonl")])), decoder, cfg)
    plan = data._Artifact(run, "plan", {"selection": art.sha})
    schedule = [{"step": i, "ids": [v[4] for task in step for v in task],
                 "encoded_sha256": data._digest(step)} for i, step in enumerate(steps, 1)]
    if not plan.ref:
        plan.publish([("schedule.json", ck._json_bytes(schedule))])
    d.need(plan.json("schedule.json") == schedule, "Changed tokenization or update order")
    return steps, {"selection": art.ref, "mining": summary, "plan": plan.ref}


def _micro_loss(decoder, batch, lam, logp0=None):
    """Full-update denominators. Negative bodies are context only, including the close."""
    device, cfg = decoder.device, decoder.cfg
    ids, mask = d.left_pad([x[0] for x in batch], decoder.tok.pad_token_id, device)
    pos = (mask.cumsum(-1) - 1).clamp_min_(0)
    out = decoder.text(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
    d.need(out.cache is None, "Unexpected training cache")
    h = out.last_hidden_state
    q = torch.tensor([list(x[1]) + [0.] * (16 - len(x[1])) for x in batch],
                     dtype=torch.float32, device=device)
    sizes = torch.tensor([len(x[1]) for x in batch], device=device)
    valid = torch.arange(16, device=device)[None, :] < sizes[:, None]
    # All 16 prefixes, even the negative, predict an option at P[-1].
    boundary = torch.tensor([ids.size(1) - 1 - x[2] for x in batch], device=device)
    prefix = h[torch.arange(len(batch), device=device), boundary]
    if logp0 is None:
        l1 = stage_b._decisions(prefix, decoder.projection, q, valid) / 16
    else:
        # Same UID and actual prefix as the scheduled example. Mask BEFORE subtracting:
        # invalid options must never evaluate -inf - -inf or 0 * -inf.
        frozen = [logp0[x[4]] for x in batch]
        ref = torch.tensor([v + [0.] * (16 - len(v)) for v in frozen], dtype=torch.float32, device=device)
        logits = F.linear(prefix.float(), *decoder.projection).masked_fill(~valid, -torch.inf)
        logp = logits.log_softmax(-1).masked_fill(~valid, 0.)
        ce1 = -(q * logp).sum() / 16
        kl = (ref.exp().masked_fill(~valid, 0.) * (ref - logp)).sum() / 16
        l1 = (ce1 + cfg["s1_kl"] * kl) / (1. + cfg["s1_kl"])
    ld = l2 = brier = l1.new_zeros(())
    if batch[0][2]:
        logits = F.linear(h[:, -1].float(), *decoder.projection).masked_fill(~valid, -torch.inf)
        logp = logits.log_softmax(-1)
        l2 = -(q * logp.masked_fill(~valid, 0.)).sum() / 4
        brier = .5 * (logp.exp() - q).square().sum() / 4

        def draft_ce(x, labels):
            return F.cross_entropy(decoder.head(x).float(), labels, reduction="none")

        states, labels, weights = [], [], []
        for i, (_, _, _, target, _) in enumerate(batch):
            if not target:
                continue
            states.append(h[i, -len(target) - 1:-1])
            labels.extend(target)
            weights.extend([1. / (3 * len(target))] * len(target))
        if states:  # A microbatch can consist only of the negative.
            tokens = torch.tensor(labels, device=device)
            ce = [checkpoint(draft_ce, x, y, use_reentrant=False) for x, y in
                  zip(torch.cat(states).split(32), tokens.split(32), strict=True)]
            ld = torch.dot(torch.cat(ce), torch.tensor(weights, device=device, dtype=torch.float32))
    (cfg["w1"] * l1 + cfg["wd"] * ld + cfg["w2"] * (l2 + lam * brier)).backward()
    terms = (l1, ld, l2, brier) if logp0 is None else (l1, ld, l2, brier, ce1, kl)
    return torch.stack([v.detach() for v in terms])


def _record(folder, master, step, item):
    # One small, immutable receipt between full AdamW snapshots. Replay from the
    # preceding snapshot, never apply an update twice to the same optimizer state.
    journal = data._Artifact(folder, "steps", {"plan": folder.parent.name, "arm": folder.name, "step": step})
    vector = torch.cat([p.detach().flatten() for p in master.values()]).cpu().numpy()
    item["master_sha256"] = hashlib.sha256(vector).hexdigest()
    if journal.ref:
        old = journal.json("update.json")
        d.need(old["step"] == step and old["lr"] == item["lr"], "Replay schedule mismatch")
        item["replay_match"] = old["master_sha256"] == item["master_sha256"]
        if not item["replay_match"]:
            print(f"[{folder.name}] step {step}: replay differs in FP32, using recomputation from "
                  "the verified full snapshot. See replay_match in the report.", flush=True)
    else:
        journal.publish([("update.json", ck._json_bytes(item))])


def fit(folder, decoder, params, a2, steps, cfg, lam, *, logp0=None):
    """FP32 adapter initialization, BF16 execution and optional frozen S1 regularization."""
    d.need(("s1_kl" in cfg) == (logp0 is not None), "S1 reference and KL configuration must agree")
    start, ref, stats = train._latest(folder, len(steps))
    name = folder.name
    print(f"[{name}] full snapshot {start}/{len(steps)} | lambda={lam} | plan={folder.parent.name[:12]}", flush=True)
    if start == len(steps):
        return ref, stats
    saved = load_file(str(train._adapter_path(ref) if ref else a2))
    d.need(saved.keys() == params.keys() and all(v.dtype == torch.float32 for v in saved.values()),
           "Expected complete FP32 LoRA masters")
    master = {k: torch.nn.Parameter(saved[k].to(decoder.device)) for k in params}
    del saved
    train._copy(params, master)
    opt = torch.optim.AdamW(master.values(), lr=cfg["learning_rate"], weight_decay=0., fused=True)
    warm = cfg["warmup_updates"]

    def scale(i):
        return (i + 1) / warm if i < warm else (len(steps) - i) / (len(steps) - warm)

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, scale)
    if ref:
        state = torch.load(train._adapter_path(ref).with_name("resume.pt"), map_location="cpu", weights_only=True)
        d.need(state["step"] == start == state["scheduler"]["last_epoch"] == len(stats),
               "Optimizer step mismatch")
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        train._set_rng(state["rng"])
        del state
    else:
        random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])

    text = decoder.text
    text.train()
    torch.cuda.reset_peak_memory_stats(0)
    try:
        text.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        d.need(all(layer.gradient_checkpointing for layer in text.layers), "Missing activation checkpointing")
        begin = time.monotonic()
        for step in range(start + 1, len(steps) + 1):
            opt.zero_grad(set_to_none=True)
            losses = 0
            for task in steps[step - 1]:
                for batch in stage_b._microbatches(task, cfg):
                    losses = losses + _micro_loss(decoder, batch, lam, logp0)
                    for key, p in params.items():
                        d.need(p.grad is not None, f"Disconnected LoRA: {key}")
                        dst = master[key]
                        if dst.grad is None:
                            dst.grad = p.grad.to(dtype=torch.float32, copy=True)
                        else:
                            dst.grad.add_(p.grad)
                        p.grad = None
            norm = torch.nn.utils.clip_grad_norm_(list(master.values()), cfg["max_grad_norm"],
                                                   error_if_nonfinite=True)
            lr = opt.param_groups[0]["lr"]
            opt.step()
            scheduler.step()
            train._copy(params, master)
            s1, draft, s15, brier, *regularization = losses.tolist()
            item = {"step": step, "s1": s1, "draft": draft, "s15_ce": s15, "s15_brier": brier,
                    "grad_norm": norm.item(), "lr": lr, "peak_GiB": torch.cuda.max_memory_allocated(0) / 2**30}
            if regularization:
                item["s1_ce"], item["s1_kl"] = regularization
            stats.append(item)
            if step % cfg["checkpoint_every"] == 0 or step == len(steps):
                ref = train._checkpoint(folder, step, master, opt, scheduler, stats)
                print(f"[{name}] verified full step {step} | {ref['manifest_sha256'][:12]}", flush=True)
            else:
                _record(folder, master, step, item)
            if step == start + 1 or step % 20 == 0 or step == len(steps):
                eta = (time.monotonic() - begin) * (len(steps) - step) / (step - start) / 60
                print(f"[{name}] {step}/{len(steps)} S1={s1:.4f} draft={draft:.4f} S15={s15:.4f} "
                      f"Brier={brier:.4f} peak={item['peak_GiB']:.2f} GiB ETA={eta:.1f} min", flush=True)
    finally:
        text.eval()
        text.activation_checkpointing_disable()
        text.disable_input_require_grads()
        decoder.model.zero_grad(set_to_none=True)
    return ref, stats
