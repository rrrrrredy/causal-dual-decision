"""Colab W1-04. Train-only draft mining, joint SFT and post-training Dev prechecks."""

from __future__ import annotations

import gc
import hashlib
import random
import time
from collections import Counter
from pathlib import Path
from statistics import fmean

import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint

from . import checkpoint as ck, data, decision as d, drafts, evaluate as ev, train


def _reference(root, cfg):
    # Only best.json and the selected checkpoint are needed before mining.
    exp = root / "w1_03" / cfg["experiment"]
    report = exp / "report" / cfg["report_dir"]
    raw = (report / "best.json").read_bytes()
    d.need(data._sha(raw) == cfg["best_sha256"], "Wrong W1-03 best.json")
    best = data._loads(raw)
    ref = best["checkpoint"]
    marker = Path(ref["path"])
    d.need(best["arm"] == "A2" and marker.resolve().parent.parent == exp / "A2"
           and ck.verify_manifest(marker, cfg["a2_manifest_sha256"]) == ref
           and best["adapter"] == str(train._adapter_path(ref))
           and ref["files"]["adapter.safetensors"] == best["adapter_sha256"] == cfg["adapter_sha256"],
           "Wrong Stage A checkpoint")
    meta = data._loads(marker.read_bytes())
    d.need(meta["step"] == 250 and meta["arm"] == "A2" and meta["experiment"] == exp.name,
           "Expected A2 step 250")
    return train._adapter_path(ref), report


def _work(root, split, cfg):
    """Read one W1-02 work plan, authenticated by its ordered W1-03 row digest."""
    size = {"train": 4000, "dev": 512}[split]
    expected = cfg[f"{split}_sha256"]
    store = root / "data_w1" / "w1_02"
    for marker in sorted((store / f"plan-{split}").glob("*/manifest.json")):
        selection = data._loads((marker.parent / "selection.json").read_bytes())
        if selection["rows_sha256"] != expected:
            continue
        ref = ck.verify_manifest(marker)
        rows, digest = [], hashlib.sha256()
        for i, spec in enumerate(selection["shards"]):
            part = data._Artifact(store, f"work-{split}", {
                "plan": ref["manifest_sha256"], "index": i, "input_sha256": spec["input_sha256"],
            })
            d.need(part.ref and part.ref["files"]["rows.jsonl"] == spec["input_sha256"],
                   f"Missing or changed {split} work shard {i}")
            raw = part.file("rows.jsonl").read_bytes()
            digest.update(raw)
            rows.extend(data._loads(line) for line in raw.splitlines())
        ids = [r["id"] for r in rows]
        d.need(digest.hexdigest() == expected and selection["split"] == split
               and len(rows) == len(set(ids)) == size and all(r["split"] == split for r in rows)
               and data._digest(ids) == selection["ordered_ids_sha256"], f"Invalid {split} work set")
        print(f"[W1-04] {split} {len(rows)} verified | {expected[:12]}", flush=True)
        return rows
    raise ValueError(f"Missing pinned W1-02 {split} plan on Drive")


def _plan(rows, kept, decoder, cfg):
    rng = random.Random(cfg["seed"])
    by_id = {row["id"]: row for row in rows}
    selected = {g["id"] for g in kept}
    d.need(len(kept) == len(selected) and selected <= by_id.keys() and len(kept) % 4 == 0,
           "Invalid draft selection")
    pool = [r for r in rows if r["id"] not in selected]
    rng.shuffle(pool)
    anchors, dual = [], []
    for row in pool[:3 * len(kept)]:
        if train._eligibility(row) == "eligible" and rng.random() < .5:
            ids, order = ev.encode_orders(decoder.tok, row, cfg)["shuffled"]
        else:
            ids, order = train._original(decoder.tok, row)
        anchors.append((ids, [row["target_distribution"][i] for i in order], ()))
    for g in kept:
        d.need(g["eligible"] and g["stop"] == "natural" and g["delta_b"] > 0,
               "Rejected draft entered training")
        row = by_id[g["id"]]
        prefix = train._original(decoder.tok, row)[0]
        target = tuple(g["body"]) + decoder.ctl.closing
        ids = prefix + decoder.ctl.opening + target
        d.need(len(ids) - len(prefix) <= 64, "Draft exceeds budget")
        dual.append((ids, row["target_distribution"], target))

    def groups(examples, size):
        rng.shuffle(examples)
        examples.sort(key=lambda x: len(x[0]))
        blocks = list(data._chunks(examples, size))
        rng.shuffle(blocks)
        return blocks

    steps = list(zip(groups(anchors, 12), groups(dual, 4), strict=True))
    d.need(all(len(a) == 12 and len(b) == 4 for a, b in steps), "Incomplete Stage B update")
    print(f"[Stage B] {len(steps)} updates | {len(anchors)} S1 only + {len(dual)} dual", flush=True)
    return steps


def _microbatches(examples, cfg):
    batch = []
    for x in examples:
        length = len(x[0])
        if batch and ((len(batch) + 1) * length > cfg["train_batch_tokens"]
                      or length - len(batch[0][0]) > cfg["decode_pad"]):
            yield batch
            batch = []
        batch.append(x)
    if batch:
        yield batch


def _decisions(hidden, projection, q, valid):
    logits = F.linear(hidden.float(), *projection).masked_fill(~valid, -torch.inf)
    logp = logits.log_softmax(-1).masked_fill(~valid, 0.0)
    return -(logp * q).sum()


def _micro_loss(decoder, batch):
    """Sums per example. Denominators are the full update's 16, 4, 4, never microbatch sizes."""
    device, cfg = decoder.device, decoder.cfg
    ids, mask = d.left_pad([x[0] for x in batch], decoder.tok.pad_token_id, device)
    pos = (mask.cumsum(-1) - 1).clamp_min_(0)
    out = decoder.text(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
    d.need(out.cache is None, "Unexpected training cache")
    h = out.last_hidden_state
    q = torch.tensor([list(q) + [0.] * (16 - len(q)) for _, q, _ in batch],
                     dtype=torch.float32, device=device)
    sizes = torch.tensor([len(x[1]) for x in batch], device=device)
    valid = torch.arange(16, device=device)[None, :] < sizes[:, None]
    # In both tasks, P[-1] predicts an option only. Opening tokens are never CE targets.
    boundary = [len(ids[0]) - 1 - (len(decoder.ctl.opening) + len(t) if t else 0)
                for _, _, t in batch]
    prefix_h = h[torch.arange(len(batch), device=device), torch.tensor(boundary, device=device)]
    l1 = _decisions(prefix_h, decoder.projection, q, valid) / 16
    ld = l2 = l1.new_zeros(())
    if batch[0][2]:
        # All dual rows end with </think>\n. For each label use exactly its preceding hidden state.
        l2 = _decisions(h[:, -1], decoder.projection, q, valid) / 4
        states, targets, weights = [], [], []
        for i, (_, _, target) in enumerate(batch):
            states.append(h[i, -len(target) - 1:-1])
            targets.extend(target)
            weights.extend([1. / (4 * len(target))] * len(target))

        def draft_ce(x, labels):
            return F.cross_entropy(decoder.head(x).float(), labels, reduction="none")

        # Recompute small head tiles in backward. No prefix or full-sequence vocabulary tensor.
        tokens = torch.tensor(targets, device=device)
        values = [checkpoint(draft_ce, x, y, use_reentrant=False) for x, y in
                  zip(torch.cat(states).split(32), tokens.split(32), strict=True)]
        ld = torch.dot(torch.cat(values), torch.tensor(weights, device=device, dtype=torch.float32))
    (cfg["w1"] * l1 + cfg["wd"] * ld + cfg["w2"] * l2).backward()
    return torch.stack((l1.detach(), ld.detach(), l2.detach()))


def _fit(run, decoder, params, initial_path, steps, cfg):
    folder = run / "B"
    start, ref, stats = train._latest(folder, len(steps))
    if ref:
        print(f"[B] verified recovery {start}/{len(steps)}", flush=True)
    if start == len(steps):
        return ref, stats
    # Preserve full precision A2 or B masters. The resident PEFT weights themselves remain BF16.
    saved = load_file(str(train._adapter_path(ref) if ref else initial_path))
    d.need(saved.keys() == params.keys() and all(v.dtype == torch.float32 for v in saved.values()),
           "Expected the complete FP32 adapter")
    master = {k: torch.nn.Parameter(saved[k].to(decoder.device)) for k in params}
    del saved
    train._copy(params, master)
    opt = torch.optim.AdamW(master.values(), lr=cfg["learning_rate"], weight_decay=0., fused=True)
    warm = cfg["warmup_updates"]

    def scale(i):
        return (i + 1) / warm if i < warm else (len(steps) - i) / (len(steps) - warm)

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, scale)
    if ref:
        saved = torch.load(train._adapter_path(ref).with_name("resume.pt"), map_location="cpu", weights_only=True)
        d.need(saved["step"] == start == saved["scheduler"]["last_epoch"], "Stage B resume mismatch")
        opt.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        train._set_rng(saved["rng"])
        del saved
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
                for batch in _microbatches(task, cfg):
                    losses = losses + _micro_loss(decoder, batch)
                    for name, p in params.items():
                        d.need(p.grad is not None, f"Disconnected LoRA: {name}")
                        dst = master[name]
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
            if step == start + 1 or step % 20 == 0 or step == len(steps):
                a, b, c = losses.tolist()
                stats.append({"step": step, "s1": a, "draft": b, "s15": c, "grad_norm": norm.item(),
                              "lr": lr, "peak_GiB": torch.cuda.max_memory_allocated(0) / 2**30})
                eta = (time.monotonic() - begin) * (len(steps) - step) / (step - start) / 60
                print(f"[B] {step}/{len(steps)} S1={a:.4f} draft={b:.4f} S1.5={c:.4f} "
                      f"peak={stats[-1]['peak_GiB']:.2f} GiB ETA={eta:.1f} min", flush=True)
            if step % cfg["checkpoint_every"] == 0 or step == len(steps):
                ref = train._checkpoint(folder, step, master, opt, scheduler, stats)
                print(f"[B] verified step {step} | {ref['manifest_sha256'][:12]}", flush=True)
    finally:
        text.eval()
        text.activation_checkpointing_disable()
        text.disable_input_require_grads()
        decoder.model.zero_grad(set_to_none=True)
    return ref, stats


def _g5(baseline, current):
    comparison = {}
    for group in ("all", "Mapika", "other"):
        def values(table):
            v = table[group]["views"]["original"]
            s = table[group]["eligible_shuffle"]
            return {"accuracy": v["hard"]["accuracy"], "brier": v["hard"]["brier"],
                    "mass_p50": v["raw_mass"]["p50"], "eligible_flip": s["flip"], "eligible_tvd": s["tvd"]}
        a, b = values(baseline), values(current)
        delta = {k: b[k] - a[k] if None not in (a[k], b[k]) else None for k in a}
        comparison[group] = {"A2": a, "B": b, "delta": delta}
    diff = comparison["all"]["delta"]
    return {"s1_limits_met": diff["accuracy"] >= -.01 and diff["brier"] <= .005,
            "raw_original": comparison, "mass_and_symmetry": "Inspect changes, no preregistered cutoffs"}


def _g2(rows, predictions):
    by_id = {p["id"]: p for p in predictions}
    d.need(len(by_id) == len(rows) == len(predictions), "G2 prediction count mismatch")
    natural = 0
    for row in rows:
        p = by_id[row["id"]]
        closed = p["stop"] == "natural"
        natural += int(closed)
        p["s15"] = p["p_closed"] if closed else p["s1"]
    table = {}
    for mode in ("s1", "empty", "s15", "p_closed"):
        correct, hard, soft = [], [], []
        for row in rows:
            p = by_id[row["id"]][mode]
            correct.append(ev._top1(p) == row["label"])
            hard.append(drafts.brier(p, drafts.hard(row)))
            soft.append(drafts.brier(p, row["target_distribution"]))
        counts = {}
        for other in ("s1", "empty"):
            paired = [ev._top1(by_id[r["id"]][other]) == r["label"] for r in rows]
            counts[other] = {"wrong_to_right": sum(b and not a for a, b in zip(paired, correct, strict=True)),
                             "right_to_wrong": sum(a and not b for a, b in zip(paired, correct, strict=True))}
        table[mode] = {"accuracy": fmean(correct), "hard_brier": fmean(hard), "soft_brier": fmean(soft),
                       "changes_vs": counts}
    gains = {key: table[key]["hard_brier"] - table["s15"]["hard_brier"] for key in ("s1", "empty")}
    changes = table["s15"]["changes_vs"]["s1"]
    return {"n": len(rows), "natural": natural, "natural_rate": natural / len(rows),
            "natural_rate_met": natural / len(rows) >= .95, "hard_brier_gains": gains,
            "more_corrections": changes["wrong_to_right"] > changes["right_to_wrong"],
            "stops": dict(Counter(p["stop"] for p in predictions)),
            "policy": "s15 falls back to S1 on nonclosure. p_closed includes forced closes.",
            "views": table}


def _validate(run, train_rows, decoder, cfg, ref, report):
    # First Dev access, only after the final Stage B checkpoint is committed.
    raw = (report / "w1_03_report.json").read_bytes()
    d.need(data._sha(raw) == cfg["report_sha256"], "W1-03 report mismatch")
    prior = data._loads(raw)
    d.need(prior["work_sha256"]["dev"] == cfg["dev_sha256"]
           and prior["work_sha256"]["train"] == cfg["train_sha256"]
           and prior["selection"]["adapter_sha256"] == cfg["adapter_sha256"], "Wrong A2 comparison")
    dev = _work(Path(cfg["root"]).resolve(), "dev", cfg)
    for key in ("id", "component"):
        d.need({r[key] for r in train_rows}.isdisjoint(r[key] for r in dev), f"Dev {key} overlap")
    stage = data._Artifact(run, "validation", {"B": ref["manifest_sha256"], "dev": cfg["dev_sha256"]})
    if not stage.ref:
        print("[Dev] evaluating S1 on 512 original / shuffled / canonical", flush=True)
        preds = train._predict(decoder.model, decoder.tok, dev, cfg)
        metrics = train._metrics(preds, cfg)
        g5 = _g5(prior["arms"]["A2"]["dev"]["raw"], metrics)
        subset = dev[:cfg["g2_rows"]]
        items = sorted(((r, train._original(decoder.tok, r)[0]) for r in subset), key=lambda v: len(v[1]))
        generated = []
        for block in drafts.batches(items, cfg):
            generated.extend(decoder.dev(block))
        g2 = _g2(subset, generated)
        stage.publish([("s1.jsonl", data._jsonl(preds)), ("dual.jsonl", data._jsonl(generated)),
                       ("dev.json", ck._json_bytes({"s1": metrics, "g5": g5, "g2": g2}))])
    return {**stage.json("dev.json"), "artifact": stage.ref}


def _show(validation):
    g5, g2 = validation["g5"], validation["g2"]
    print(f"\n[G5 Dev] accuracy/Brier limits met={g5['s1_limits_met']} | eligible Flip/TVD")
    print("group     arm       H_Acc    H_Brier   Mass_p50       Flip        TVD")
    for group in ("all", "Mapika", "other"):
        rows = g5["raw_original"][group]
        for name in ("A2", "B", "delta"):
            cols = ""
            for key in ("accuracy", "brier", "mass_p50", "eligible_flip", "eligible_tvd"):
                x = rows[name][key]
                cols += f"{x:11.5f}" if x is not None else "         --"
            print(f"{group:9} {name:5}{cols}")
    print(f"\n[G2 Dev] natural={g2['natural']}/{g2['n']} ({g2['natural_rate']:.2%}) "
          f"≥95%={g2['natural_rate_met']} | {g2['stops']}")
    print("mode        H_Acc    H_Brier    S_Brier    W→R    R→W  (vs S1)")
    for mode in ("s1", "empty", "s15", "p_closed"):
        v = g2["views"][mode]
        counts = v["changes_vs"]["s1"]
        print(f"{mode:9} {v['accuracy']:.5f}    {v['hard_brier']:.5f}    {v['soft_brier']:.5f} "
              f"{counts['wrong_to_right']:6} {counts['right_to_wrong']:6}")
    print(f"S1.5 H_Brier gain vs {g2['hard_brier_gains']} | W→R > R→W={g2['more_corrections']}")
    print(g2["policy"])


def run_w1_04(model, tokenizer, cfg_path="configs/w1_04.yaml", *, model_revision=None):
    """Hot or cold entry. The caller supplies the untrained resident W1-01 model."""
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    d.need(512 <= cfg["min_drafts"] <= cfg["target_drafts"] <= 1000
           and cfg["g2_rows"] in (128, 256, 512) and cfg["attempts"] >= 1
           and cfg["train_batch_tokens"] >= cfg["max_tokens"] + 64, "Invalid W1-04 budget")
    store = data._drive(Path(cfg["root"]) / "w1_04")
    checkpoint, prior_report = _reference(store.parent, cfg)
    ev.check_base(model, tokenizer, cfg)
    identity = data._model_identity(model, tokenizer, model_revision)
    d.need(identity["model_revision"] == cfg["model_revision"]
           and identity["tokenizer_sha256"] == cfg["tokenizer_sha256"], "Expected pinned W1-03 model")
    params = train._adapters(model)
    decoder = drafts.Decoder(model, tokenizer, cfg)
    d.need(not torch.is_inference_mode_enabled() and not decoder.text.is_activation_checkpointing
           and not getattr(decoder.text, "_require_grads_hooks", None)
           and all(p.dtype == torch.bfloat16 for p in params.values()), "Expected a clean W1-01 base")
    code = {name: ck.sha256_file(Path(__file__).with_name(name)) for name in (
        "stage_b.py", "drafts.py", "train.py", "objectives.py", "data.py", "decision.py",
        "diagnostics.py", "evaluate.py", "checkpoint.py")}
    binding = {"config": cfg, "model": identity, "source_sha256": code}
    run = store / data._digest(binding)
    print(f"[W1-04] verified A2 step 250 | {run}", flush=True)
    rows = _work(store.parent, "train", cfg)
    original = {k: p.detach().cpu().contiguous() for k, p in params.items()}
    rng = train._rng()
    result = {"schema": 1, **binding}
    try:
        train._copy(params, load_file(str(checkpoint)))
        for p in params.values():
            p.requires_grad_(False)
        torch.cuda.reset_peak_memory_stats(0)
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
            kept, sampling = drafts.collect(run, decoder, rows, cfg)
        result["sampling"] = sampling
        if len(kept) < cfg["min_drafts"]:
            result["status"] = "insufficient_natural_positive_drafts"
            print(f"[STOP] {len(kept)} < {cfg['min_drafts']}. Sampling preserved. No Stage B or Dev.")
        else:
            for p in params.values():
                p.requires_grad_(True)
            gc.collect()
            torch.cuda.empty_cache()
            steps = _plan(rows, kept, decoder, cfg)
            with torch.enable_grad(), torch.autocast(device_type="cuda", enabled=False):
                ref, stats = _fit(run, decoder, params, checkpoint, steps, cfg)
            train._copy(params, load_file(str(train._adapter_path(ref))))
            gc.collect()
            torch.cuda.empty_cache()
            with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
                validation = _validate(run, rows, decoder, cfg, ref, prior_report)
            result.update(status="dev_prechecks_complete", checkpoint=ref, training=stats,
                          updates=len(steps), anchors=12 * len(steps), dual=4 * len(steps),
                          validation=validation)
            _show(validation)
    finally:
        model.eval()
        model.zero_grad(set_to_none=True)
        for p in params.values():
            p.requires_grad_(True)
        train._copy(params, original)
        train._set_rng(rng)
        gc.collect()
        torch.cuda.empty_cache()
    d.need(all(torch.equal(p.detach().cpu(), original[k]) for k, p in params.items()),
           "Failed to restore the original adapter")
    stage = data._Artifact(run, "report", {"sha256": data._digest(result)})
    if not stage.ref:
        stage.publish([("w1_04_report.json", ck._json_bytes(result))])
    print(f"[W1-04] {result['status']} | {stage.file('w1_04_report.json')}\n"
          f"SHA-256={stage.ref['files']['w1_04_report.json']}\nmanifest={stage.marker}", flush=True)
    return result
