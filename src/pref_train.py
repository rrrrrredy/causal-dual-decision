"""64 updates. Each preference pair shares one forward graph and one backward call."""

import random
import time
from statistics import fmean

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint

from . import checkpoint as ck, data, decision as d, repair_train, stage_b, train


def schedule(decoder, selected):
    cfg = decoder.cfg
    examples = []
    for item in selected:
        row = item["row"]
        prefix = train._original(decoder.tok, row)[0]
        bodies = [tuple(g["body"]) for g in item["drafts"]]
        if bodies:
            d.need(data._digest(prefix) == item["prefix_sha256"]
                   and all(repair_train._clean(g, decoder) for g in item["drafts"]),
                   "Expected original native prefix and clean natural drafts")
        examples.append((prefix, row["target_distribution"], row["id"], bodies))
    anchors = list(data._chunks(sorted(examples[:704], key=lambda x: len(x[0])), 11))
    random.Random(cfg["plan_seed"]).shuffle(anchors)
    steps = []
    for i, group in enumerate(anchors):
        batches = list(stage_b._microbatches(group, cfg))
        batches += [[examples[j]] for j in (704+2*i, 705+2*i, 832+i)]
        d.need(sum(map(len, batches)) == 14 and [len(b[0][3]) for b in batches[-3:]] == [2, 2, 1],
               "Each update must have 14 originals and 16 sequences")
        steps.append(batches)
    d.need(len(steps) == 64, "Changed update budget")
    return steps


def _forward(decoder, batch):
    """S1 once per UID. Pair likelihoods include natural end but exclude the controller newline."""
    device, ctl = decoder.device, decoder.ctl
    prefix, _, _, bodies = batch[0]
    if bodies:
        d.need(len(batch) == 1, "A dual microbatch contains one complete question")
        seqs = [prefix + ctl.opening + body + ctl.closing for body in bodies]
        ends = torch.tensor([len(seq)-1 for seq in seqs], device=device)
        width = max(map(len, seqs))
        # Identical unpadded prefixes. Causal filler strictly after the last supervised state.
        ids = torch.tensor([seq + (decoder.tok.pad_token_id,) * (width-len(seq)) for seq in seqs],
                           device=device)
        mask = torch.ones_like(ids)
    else:
        ids, mask = d.left_pad([x[0] for x in batch], decoder.tok.pad_token_id, device)
    out = decoder.text(input_ids=ids, attention_mask=mask,
                       position_ids=(mask.cumsum(-1)-1).clamp_min_(0), use_cache=False)
    d.need(out.cache is None, "Unexpected training cache")
    h = out.last_hidden_state
    valid = torch.arange(16, device=device)[None, :] < torch.tensor([len(x[1]) for x in batch], device=device)[:, None]

    def options(x):
        z = F.linear(x.float(), *decoder.projection).masked_fill(~valid, -torch.inf)
        return z.log_softmax(-1).masked_fill(~valid, 0.)

    # Only the chosen sequence contributes S1 for a pair. Its twin has the exact same P.
    s1 = options(h[:1, len(prefix)-1] if bodies else h[:, -1])
    s15 = options(h[torch.arange(len(bodies), device=device), ends]) if bodies else None
    ell = None
    if len(bodies) == 2:
        start = len(prefix) + len(ctl.opening) - 1
        lengths = [len(body)+1 for body in bodies]
        labels = torch.tensor([t for body in bodies for t in body + (ctl.end,)], device=device)
        states = torch.cat([h[i, start:start+n] for i, n in enumerate(lengths)])

        def token_lp(x, target):
            return -F.cross_entropy(decoder.head(x).float(), target, reduction="none")

        pieces = [checkpoint(token_lp, x, y, use_reentrant=False) if torch.is_grad_enabled() else token_lp(x, y)
                  for x, y in zip(states.split(32), labels.split(32), strict=True)]
        ell = torch.stack([lp.mean() for lp in torch.cat(pieces).split(lengths)])
    return valid, s1, s15, ell


@torch.no_grad()
def references(run, decoder, steps, selection):
    """Freeze T=1 log probabilities using exactly the training padding, prefix, end and reduction."""
    plan = data._Artifact(run, "plan", {"selection": selection["artifact"]["manifest_sha256"],
                                      "schedule": data._digest(steps)})
    if not plan.ref:
        plan.publish([("steps.json", ck._json_bytes([[[x[2] for x in b] for b in step] for step in steps]))])
    frozen, parts = {}, []
    for i, block in enumerate(data._chunks(steps, 8)):
        part = data._Artifact(run, f"reference-{i:02d}", {"plan": plan.sha,
                              "parent": decoder.cfg["parent_adapter_sha256"]})
        if not part.ref:
            records = []
            for step in block:
                for batch in step:
                    _, logp, _, ell = _forward(decoder, batch)
                    for x, lp in zip(batch, logp.tolist(), strict=True):
                        records.append({"id": x[2], "s1_logp": lp[:len(x[1])],
                                        "ell_ref": ell.tolist() if ell is not None else None})
            part.publish([("reference.jsonl", data._jsonl(records))])
        for row in data._rows([part.file("reference.jsonl")]):
            d.need(row["id"] not in frozen, "Duplicate reference")
            frozen[row["id"]] = row
        parts.append(part.ref)
        print(f"[reference] {len(frozen)}/896", flush=True)
    d.need(len(frozen) == 896 and all(len(frozen[uid]["s1_logp"]) == len(q)
           and (frozen[uid]["ell_ref"] is not None) == (len(bodies) == 2)
           for step in steps for batch in step for _, q, uid, bodies in batch), "Incomplete reference")
    selection.update(plan=plan.ref, references=parts,
                     training_id=data._digest([plan.sha, [p["manifest_sha256"] for p in parts]]))
    return frozen


def _backward(decoder, batch, frozen):
    cfg = decoder.cfg
    valid, s1, s15, ell = _forward(decoder, batch)

    def padded(rows):
        return s1.new_tensor([list(v) + [0.] * (16-len(v)) for v in rows])

    q = padded(x[1] for x in batch)
    ref = padded(frozen[x[2]]["s1_logp"] for x in batch)
    ce1 = -(q*s1).sum() / 14
    kl = (ref.exp().masked_fill(~valid, 0.) * (ref-s1)).sum() / 14
    l1 = (ce1 + cfg["s1_kl"]*kl) / (1. + cfg["s1_kl"])
    ce15 = brier = pref = pos = s1.new_zeros(())
    delta = None
    if s15 is not None:
        # 2 winners, 2 losers, 1 independent WW. The latter has no generation loss.
        ce15 = -(q*s15).sum() / 5
        brier = .5 * (s15.exp().masked_fill(~valid, 0.)-q).square().sum() / 5
    if ell is not None:
        delta = ell - ell.new_tensor(frozen[batch[0][2]]["ell_ref"])
        pref = F.softplus(-cfg["beta"] * (delta[0]-delta[1])) / 2
        pos = -ell[0] / 2
    total = (cfg["w1"]*l1 + cfg["w2"]*(ce15 + cfg["lambda_brier"]*brier)
             + cfg["w_pref"]*pref + cfg["w_pos"]*pos)
    total.backward()
    return torch.stack([total, l1, ce1, kl, ce15, brier, pref, pos]).detach(), (
        None if delta is None else delta.detach())


def displacement(pairs):
    return {"n": len(pairs), "delta_plus": fmean(a for a, _ in pairs), "delta_minus": fmean(b for _, b in pairs),
            "delta_margin": fmean(a-b for a, b in pairs), "winner_down": fmean(a < 0 for a, _ in pairs),
            "paired_changes": pairs}


@torch.no_grad()
def monitoring(run, decoder, ref, steps, frozen, stats):
    final = data._Artifact(run, "monitor", {"checkpoint": ref["manifest_sha256"]})
    if not final.ref:
        changes = []
        for step in steps:
            for batch in step[-3:-1]:
                ell = _forward(decoder, batch)[-1]
                changes.append((ell - ell.new_tensor(frozen[batch[0][2]]["ell_ref"])).tolist())
        d.need(len(changes) == 128, "Final training pair audit incomplete")
        result = {"final_vs_parent": displacement(changes),
                  "online_pre_update": displacement([p for s in stats for p in s["pre_update"]["paired_changes"]]),
                  "grad_norm_mean": fmean(s["grad_norm"] for s in stats),
                  "grad_norm_max": max(s["grad_norm"] for s in stats),
                  "peak_GiB": max(s["peak_GiB"] for s in stats)}
        final.publish([("displacement.json", ck._json_bytes(result))])
    return final.json("displacement.json")


def fit(folder, decoder, params, parent, steps, cfg, frozen):
    start, ref, stats = train._latest(folder, len(steps))
    name = folder.name
    print(f"[{name}] full snapshot {start}/{len(steps)} | beta={cfg['beta']} | plan={folder.parent.name[:12]}", flush=True)
    if start == len(steps):
        return ref, stats
    saved = load_file(str(train._adapter_path(ref) if ref else parent))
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
        random.seed(cfg["plan_seed"])
        torch.manual_seed(cfg["plan_seed"])

    text = decoder.text
    text.train()
    torch.cuda.reset_peak_memory_stats(0)
    try:
        text.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        d.need(all(layer.gradient_checkpointing for layer in text.layers), "Missing activation checkpointing")
        begin = time.monotonic()
        for step in range(start + 1, len(steps) + 1):
            opt.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats(0)
            losses, changes = 0, []
            for batch in steps[step - 1]:
                parts, delta = _backward(decoder, batch, frozen)
                losses = losses + parts
                if delta is not None:
                    changes.append(delta)
                for key, p in params.items():
                    d.need(p.grad is not None, f"Disconnected LoRA: {key}")
                    dst = master[key]
                    if dst.grad is None:
                        dst.grad = p.grad.to(dtype=torch.float32, copy=True)
                    else:
                        dst.grad.add_(p.grad)
                    p.grad = None
            d.need(len(changes) == 2, "Two joint preference pairs required")
            norm = torch.nn.utils.clip_grad_norm_(list(master.values()), cfg["max_grad_norm"],
                                                   error_if_nonfinite=True)
            lr = opt.param_groups[0]["lr"]
            opt.step()
            scheduler.step()
            train._copy(params, master)
            total, s1, ce1, kl, s15, brier, pref, pos = losses.tolist()
            item = {"step": step, "total": total, "s1": s1, "s1_ce": ce1, "s1_kl": kl,
                    "s15_ce": s15, "s15_brier": brier, "pref": pref, "positive_nll": pos,
                    "grad_norm": norm.item(), "lr": lr, "peak_GiB": torch.cuda.max_memory_allocated(0) / 2**30,
                    "pre_update": displacement(torch.stack(changes).tolist())}
            stats.append(item)
            if step % cfg["checkpoint_every"] == 0 or step == len(steps):
                ref = train._checkpoint(folder, step, master, opt, scheduler, stats)
                print(f"[{name}] verified full step {step} | {ref['manifest_sha256'][:12]}", flush=True)
            else:
                repair_train._record(folder, master, step, item)
            if step == start + 1 or step % 16 == 0 or step == len(steps):
                eta = (time.monotonic() - begin) * (len(steps) - step) / (step - start) / 60
                print(f"[{name}] {step}/{len(steps)} S1={s1:.4f} pref={pref:.4f} S15={s15:.4f} "
                      f"Brier={brier:.4f} peak={item['peak_GiB']:.2f} GiB ETA={eta:.1f} min", flush=True)
    finally:
        text.eval()
        text.activation_checkpointing_disable()
        text.disable_input_require_grads()
        decoder.model.zero_grad(set_to_none=True)
    return ref, stats
