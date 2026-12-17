"""W1-03. Three paired Stage A controls on the resident W1-01 model in Colab."""

from __future__ import annotations

import gc
import hashlib
import io
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

import torch
import yaml
from safetensors.torch import load_file, save

from . import checkpoint as ck, data, decision as d, evaluate as ev, objectives as obj

SIZES = {"train": 4000, "dev": 512, "calibration": 512}
ARMS = ("A1", "A2", "A3")
MAPIKA = "github.com/mapika/decider"


def _read_work(cfg, identity):
    """Verify the receipt as bytes. Decode only three work references, never baseline results."""
    report = Path(cfg["report_path"])
    raw = report.read_bytes()
    d.need(data._sha(raw) == cfg["report_sha256"], "Wrong W1-02 receipt SHA-256")
    # W1-02 publishes compact sorted JSON. Restrict decoding to these work members.
    _, marker, tail = raw.rpartition(b'"work":{')
    work = tail.decode("utf-8")
    d.need(bool(marker), "Missing W1-02 work index")
    store = (report.parent / "w1_02").resolve()
    splits, hashes, ids, components = {}, {}, set(), set()
    for split, size in SIZES.items():
        key = f'"{split}":'
        ref, _ = json.JSONDecoder().raw_decode(work, work.index(key) + len(key))
        plan = ref["plan"]
        marker = Path(plan["path"])
        d.need(marker.resolve().parent.parent == store / f"plan-{split}"
               and ck.verify_manifest(marker, plan["manifest_sha256"]) == plan,
               f"Invalid plan for {split}")
        info = data._loads(marker.read_bytes())
        d.need(info["stage"] == f"plan-{split}"
               and info["inputs"]["model_and_code"]["identity"] == identity,
               "Use the W1-02 model revision, tokenizer and runtime versions")
        selection = data._loads((marker.parent / "selection.json").read_bytes())
        rows, digest = [], hashlib.sha256()
        for i, (spec, receipt) in enumerate(zip(selection["shards"], ref["shards"], strict=True)):
            part = data._Artifact(store, f"work-{split}", {
                "plan": plan["manifest_sha256"], "index": i, "input_sha256": spec["input_sha256"],
            })
            d.need(part.ref == receipt and i == spec["index"], f"Wrong work shard {split}/{i}")
            blob = part.file("rows.jsonl").read_bytes()
            chunk = [data._loads(line) for line in blob.splitlines()]
            d.need(data._sha(blob) == spec["input_sha256"] and [r["id"] for r in chunk] == spec["ids"]
                   and all(r["split"] == split for r in chunk), f"Wrong rows {split}/{i}")
            digest.update(blob)
            rows.extend(chunk)
        ordered = [r["id"] for r in rows]
        groups = {r["component"] for r in rows}
        d.need(selection["split"] == split and len(rows) == len(set(ordered)) == size == ref["rows"]
               and digest.hexdigest() == selection["rows_sha256"] == ref["rows_sha256"]
               and data._digest(ordered) == selection["ordered_ids_sha256"] == ref["ordered_ids_sha256"]
               and ids.isdisjoint(ordered) and components.isdisjoint(groups), f"Work mismatch {split}")
        ids.update(ordered)
        components.update(groups)
        splits[split], hashes[split] = rows, digest.hexdigest()
        print(f"[W1-03] {split} {size} verified | {hashes[split][:12]}", flush=True)
    print("[W1-03] Train/Dev/Calibration ID and component intersections all zero", flush=True)
    return splits, hashes


# Reject obvious references to displayed positions. Never negate or rewrite a question.
_POSITION = re.compile(
    r"\b(?:above|below|former|latter|preceding|following (?:answers|options) in order|"
    r"(?:first|second|third|fourth|last|previous|next) (?:answer|option|choice|statement)|"
    r"(?:option|answer|choice|letter|response|statement)s? [(\[]?[a-p0-9]\b|"
    r"[a-p]\s*(?:and|or|&|/|,)\s*[a-p]\b|(?:both|either|neither|only) [a-p]\b)|"
    r"(?:以上|上述|下列选项中第|前者|后者|选项\s*[a-p0-9]|第[一二三四五六七八九十\d]+个?选项)"
)
_LABEL = re.compile(r"^(?:\(?[a-p0-9][.):、]|[a-p]$|\[[a-p0-9]\])(?:\s|$)")


def _eligibility(row):
    kind = row["qtype"]
    if kind not in ("choice", "noul"):
        return "ordered_or_other"
    options = row["options"]
    descriptions = [data._norm(o["description"]) for o in options]
    if not all(descriptions) or len(set(descriptions)) != len(options):
        return "ambiguous"
    if any(_LABEL.search(s) for s in descriptions) or any(
        _POSITION.search(s) for s in [data._norm(row["state"]), data._norm(row["question"]), *descriptions]
    ):
        return "positional"
    if kind == "noul":
        ids = {data._norm(o["id"]) for o in options}
        binary = ({"yes", "no"}, {"true", "false"})
        if len(options) != 2 or (ids not in binary and set(descriptions) not in binary):
            return "unverified_binary"
    return "eligible"


def _original(tokenizer, row):
    state = row["state"]
    if row["state_is_json"]:
        state = json.dumps(json.loads(state), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    descriptions = [o["description"] for o in row["options"]]
    order = list(range(len(descriptions)))
    return d.encode(tokenizer, ev._prefix(tokenizer, state, row["question"], descriptions, order)), order


def _plan(tokenizer, rows, cfg):
    groups, counts = [], Counter()
    for row in rows:
        reason = _eligibility(row)
        counts[(row["qtype"], reason)] += 1
        if reason == "eligible":
            views = ev.encode_orders(tokenizer, row, cfg)
            a, identity = views["original"]
            b, order = views["shuffled"]
        else:
            a, identity = _original(tokenizer, row)
            b, order = a, identity
        width = max(len(a), len(b))
        d.need(width <= cfg["max_tokens"] and sorted(order) == identity
               and (order != identity) == (reason == "eligible"), "Invalid training pair")
        groups.append((width, row["id"], a, b, order, row["target_distribution"]))
    # One seeded order of updates and one shared microbatch layout across all arms.
    rng = random.Random(cfg["seed"])
    rng.shuffle(groups)
    groups.sort(key=lambda g: g[0])
    updates = list(data._chunks(groups, cfg["groups_per_update"]))
    rng.shuffle(updates)
    plan, tokens = [], 0
    for update in updates:
        micros, start = [], 0
        while start < len(update):
            end = start + 1
            while end < len(update):
                width = update[end][0]
                if (2 * (end - start + 1) * width > cfg["train_batch_tokens"]
                        or width - update[start][0] > cfg["max_pad"]):
                    break
                end += 1
            batch = update[start:end]
            micros.append(batch)
            tokens += 2 * len(batch) * batch[-1][0]
            start = end
        plan.append(micros)
    legal = sum(v for (_, why), v in counts.items() if why == "eligible")
    budget = {
        "groups": len(groups), "sequences": 2 * len(groups), "optimizer_steps": len(plan),
        "microbatches": sum(map(len, plan)), "padded_tokens": tokens,
        "nonidentity_pairs_A2_A3": legal, "identity_fraction_A2_A3": 1 - legal / len(groups),
        "eligibility": {f"{k}/{why}": v for (k, why), v in sorted(counts.items())},
        "plan_sha256": data._digest([[[[g[1], g[0], g[4]] for g in b] for b in u] for u in plan]),
    }
    print(f"[W1-03] shared budget {budget}", flush=True)
    return plan, budget


def _backward(text, projection, batch, pad, arm, divisor, cfg):
    sequences, orders, targets, sizes, paired = [], [], [], [], []
    for _, _, a, b, order, q in batch:
        k = len(q)
        permute = arm != "A1" and order != list(range(k))
        sequences.extend((a, b if permute else a))
        identity = list(range(16))
        orders.append([identity, order + identity[k:] if permute else identity])
        targets.append(q + [0.0] * (16 - k))
        sizes.append(k)
        paired.append(permute)
    # Include the same padding in A1 even when its second original is shorter.
    device = projection[0].device
    width = batch[-1][0]
    ids = torch.tensor([[pad] * (width - len(s)) + list(s) for s in sequences], device=device)
    lengths = torch.tensor([len(s) for s in sequences], device=device)
    mask = (torch.arange(width, device=device)[None, :] >= width - lengths[:, None]).long()
    pos = (mask.cumsum(-1) - 1).clamp_min_(0)
    output = text(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
    d.need(output.cache is None, "Cache enabled during Stage A")
    valid = torch.arange(16, device=device)[None, :] < torch.tensor(sizes, device=device)[:, None]
    loss = obj.s1_loss(output.last_hidden_state[:, -1, :], projection,
                       torch.tensor(orders, device=device), torch.tensor(targets, device=device, dtype=torch.float32),
                       valid, torch.tensor(paired, device=device), arm, cfg) / divisor
    loss.backward()
    return loss.detach()


def _adapters(model):
    paths = {name: layer for name, layer in model.named_modules() if hasattr(layer, "lora_A")}
    expected = {f"{path}.lora_{side}.default.weight" for path in paths for side in ("A", "B")}
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    d.need(len(paths) == 200 and set(params) == expected
           and sum(p.numel() for p in params.values()) == 60_948_480
           and all(layer.r["default"] == 32 and layer.scaling["default"] == 2
                   and getattr(layer.lora_dropout["default"], "p", 0) == 0 for layer in paths.values())
           and all(p.grad is None and not p.is_inference() for p in params.values()),
           "Expected clean W1-01 r32/alpha64/dropout0 adapters only")
    return dict(sorted(params.items()))


@torch.no_grad()
def _copy(params, state):
    d.need(params.keys() == state.keys(), "Adapter keys changed")
    for name, p in params.items():
        d.need(state[name].shape == p.shape, f"Wrong shape {name}")
        p.copy_(state[name])


def _rng():
    return {"python": random.getstate(), "cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(0)}


def _set_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"], 0)


def _checkpoint(folder, step, master, optimizer, scheduler, stats):
    # A new attempt never reuses files left by a disconnect before manifest publication.
    path = folder / f"{step:04d}-{uuid4().hex}"
    path.mkdir(parents=True)
    weights = save({n: p.detach().cpu().contiguous() for n, p in master.items()})
    files = {"adapter.safetensors": ck._publish_bytes(path / "adapter.safetensors", weights)}
    del weights
    buffer = io.BytesIO()
    torch.save({"step": step, "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "rng": _rng()}, buffer)
    files["resume.pt"] = ck._publish_bytes(path / "resume.pt", buffer.getvalue())
    buffer.close()
    marker = path / ck.MANIFEST
    meta = {"schema": 1, "run_id": path.name, "files": files, "step": step,
            "experiment": folder.parent.name, "arm": folder.name, "training": stats}
    digest = ck._publish_bytes(marker, ck._json_bytes(meta))
    return ck.verify_manifest(marker, digest)


def _latest(folder, total):
    markers = sorted(folder.glob("????-*/manifest.json"))
    if not markers:
        return 0, None, []
    path = markers[-1]
    ref = ck.verify_manifest(path)
    meta = data._loads(path.read_bytes())
    step = meta["step"]
    d.need(meta["experiment"] == folder.parent.name and meta["arm"] == folder.name
           and 0 < step <= total and path.parent.name.startswith(f"{step:04d}-")
           and set(ref["files"]) == {"adapter.safetensors", "resume.pt"}, "Wrong recovery point")
    return step, ref, meta["training"]


def _adapter_path(ref):
    return Path(ref["path"]).with_name("adapter.safetensors")


def _train(model, tokenizer, params, plan, cfg, folder, start, ref, stats):
    arm, total = folder.name, len(plan)
    if ref:
        print(f"[{arm}] verified recovery at update {start}/{total}", flush=True)
        saved = load_file(str(_adapter_path(ref)))
        _copy(params, saved)
    if start == total:
        return ref, stats
    text = model.model.language_model
    projection = obj.option_projection(model.lm_head, ev._option_ids(tokenizer))
    # Native adapters stay at their smoke dtype. Accumulate and optimize FP32 masters only.
    master = {n: torch.nn.Parameter(p.detach().to(dtype=torch.float32, copy=True))
              for n, p in params.items()}
    if ref:
        _copy(master, saved)  # never round the recovered optimizer parameters through BF16
        del saved
    opt = torch.optim.AdamW(master.values(), lr=cfg["learning_rate"], weight_decay=0.0, fused=True)
    warm = cfg["warmup_updates"]

    def scale(index):
        if index < warm:
            return (index + 1) / warm
        return (total - index) / (total - warm)

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, scale)
    if ref:
        resume = torch.load(_adapter_path(ref).with_name("resume.pt"), map_location="cpu", weights_only=True)
        d.need(resume["step"] == start == resume["scheduler"]["last_epoch"], "Resume cursor mismatch")
        opt.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        _set_rng(resume["rng"])
        del resume
    else:
        random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
    text.train()
    try:
        text.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        d.need(all(layer.gradient_checkpointing for layer in text.layers), "Missing layer checkpointing")
        started = time.monotonic()
        for step in range(start + 1, total + 1):
            opt.zero_grad(set_to_none=True)
            update = plan[step - 1]
            divisor = sum(map(len, update))
            loss = 0
            for batch in update:
                loss = loss + _backward(text, projection, batch, tokenizer.pad_token_id, arm, divisor, cfg)
                for name, p in params.items():
                    d.need(p.grad is not None, f"Disconnected LoRA {name}")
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
            _copy(params, master)
            if step in (start + 1, start + 10, total) or step % 25 == 0:
                stats.append({"step": step, "loss": loss.item(), "grad_norm": norm.item(), "lr": lr,
                              "peak_GiB": torch.cuda.max_memory_allocated(0) / 2**30})
                seconds = (time.monotonic() - started) / (step - start)
                print(f"[{arm}] {step}/{total} loss={stats[-1]['loss']:.4f} grad={norm.item():.3f} "
                      f"peak={stats[-1]['peak_GiB']:.2f} GiB | arm train ETA {seconds*(total-step)/60:.1f} min",
                      flush=True)
            if step % cfg["checkpoint_every"] == 0 or step == total:
                ref = _checkpoint(folder, step, master, opt, scheduler, stats)
                print(f"[{arm}] G8 {step} verified {ref['manifest_sha256'][:12]}", flush=True)
    finally:
        text.eval()
        text.activation_checkpointing_disable()
        text.disable_input_require_grads()
        model.zero_grad(set_to_none=True)
    return ref, stats


def _think_inputs(tokenizer, rows, cfg):
    opening = d.encode(tokenizer, "<think>\n")
    cases = []
    # W1-02 randomized the work order by ID. Never select by correctness or arm.
    for row in rows:
        ids = _original(tokenizer, row)[0] + opening
        if len(ids) + cfg["think_tokens"] <= cfg["max_tokens"]:
            cases.append((row["id"], ids))
        if len(cases) == cfg["think_samples"]:
            break
    d.need(len(cases) == cfg["think_samples"], "Too few Dev prompts for the think check")
    return sorted(cases, key=lambda case: len(case[1]))


@torch.no_grad()
def _think(model, tokenizer, cases, cfg):
    runner = d.Runner(model, tokenizer, cfg["max_tokens"])
    close, = d.encode(tokenizer, "</think>")
    stops = set(tokenizer.all_special_ids) | {close}
    records, start = [], 0
    while start < len(cases):
        end = start + 1
        while end < len(cases):
            width = len(cases[end][1])
            if (width - len(cases[start][1]) > cfg["max_pad"]
                    or width * (end - start + 1) > cfg["batch_tokens"]):
                break
            end += 1
        batch = cases[start:end]
        state = runner.prefill([ids for _, ids in batch])
        generated = []
        for i in range(cfg["think_tokens"]):
            tokens = state.logits.argmax(-1).tolist()
            generated.append(tokens)
            if i + 1 < cfg["think_tokens"]:
                state = runner.step(state, tokens)
        del state
        for (uid, _), seq in zip(batch, zip(*generated, strict=True), strict=True):
            cut = next((j for j, tok in enumerate(seq) if tok in stops), len(seq))
            body = seq[:cut]
            text = tokenizer.decode(body, skip_special_tokens=False)
            flags = []
            if not text.strip():
                flags.append("empty")
            if "\ufffd" in text or any(ord(c) < 32 and c not in "\t\n\r" for c in text):
                flags.append("encoding")
            if len(body) >= 6 and (len(set(body)) <= 2 or Counter(body).most_common(1)[0][1] >= .75*len(body)):
                flags.append("repetition")
            if cut < len(seq) and seq[cut] != close:
                flags.append("unexpected_special")
            records.append({"id": uid, "text": text, "tokens": len(body), "flags": flags,
                            "closed": cut < len(seq) and seq[cut] == close})
        start = end
    distinct = Counter(r["text"].strip() for r in records)
    return {
        "n": len(records), "flagged": sum(bool(r["flags"]) for r in records),
        "by_flag": dict(Counter(f for r in records for f in r["flags"])),
        "closed": sum(r["closed"] for r in records), "distinct": len(distinct),
        "largest_identical": max(distinct.values()), "examples": records,
    }


def _mapika(source):
    return source.casefold().removeprefix("https://").removeprefix("http://").rstrip("/") == MAPIKA


def _predict(model, tokenizer, rows, cfg):
    predictions = []
    for chunk in data._chunks(rows, 128):
        part = ev.predict_shard(model, tokenizer, chunk, cfg)
        data._check_predictions(chunk, part)
        for row, pred in zip(chunk, part, strict=True):
            pred["source_dataset"] = row["source_dataset"]
            pred["eligibility"] = _eligibility(row)
        predictions.extend(part)
    return predictions


def _metrics(preds, cfg):
    result = {}
    for name, rows in (
        ("all", preds),
        ("Mapika", [p for p in preds if _mapika(p["source_dataset"])]),
        ("other", [p for p in preds if not _mapika(p["source_dataset"])]),
    ):
        table = ev.summarize(rows, cfg)
        table["sources"] = len({p["source_dataset"] for p in rows})
        legal = [p for p in rows if p["eligibility"] == "eligible"]
        # Full three-view table is the W1-02 order stress test. Also isolate eligible pairs.
        shuffle = ev.summarize(legal, cfg)["views"]["shuffled"]
        table["eligible_shuffle"] = {"n": len(legal), "flip": shuffle["flip_rate_vs_original"],
                                     "tvd": shuffle["mean_tvd_vs_original"]}
        result[name] = table
    return result


def _show(arm, summary):
    h = summary["think"]
    print(f"\n{arm} | Calibration T1={summary['T1']:.5f} | think flags={h['flagged']}/{h['n']} "
          f"{h['by_flag']} distinct={h['distinct']} largest identical={h['largest_identical']} "
          f"closed={h['closed']}")
    print("Dev     group      n  view          H_Acc H_Brier   H_NLL   H_ECE  MidECE MidFrac  MidGap "
          "S_Brier   S_NLL  Mass_p50    Flip     TVD")
    for temp in ("raw", "T1"):
        metrics = summary["dev"][temp]
        for group in ("all", "Mapika", "other"):
            table = metrics[group]
            for name in data.ORDERS:
                view = table["views"][name]
                hard, soft = view["hard"], view["soft"]
                numbers = [hard[k] for k in ("accuracy", "brier", "nll", "ece", "mid_ece",
                                             "mid_fraction", "mid_signed_calibration_gap")]
                numbers += [soft["brier"], soft["nll"]]
                values = "".join("      --" if v is None else f"{v:8.4f}" for v in numbers)
                mass = view["raw_mass"]["p50"]
                values += "        --" if mass is None else f"{mass:10.2e}"
                for key in ("flip_rate_vs_original", "mean_tvd_vs_original"):
                    values += "      --" if view[key] is None else f"{view[key]:8.4f}"
                print(f"{temp:7} {group:7} {table['n']:4d}  {name:9}{values}")
        legal = metrics["all"]["eligible_shuffle"]
        print(f"{temp} eligible shuffle only {legal} | other sources={metrics['other']['sources']}", flush=True)


def _evaluate(model, tokenizer, splits, cases, cfg, artifact):
    health = _think(model, tokenizer, cases, cfg)
    print(f"[W1-03] think {health['flagged']}/{health['n']} flagged | running Calibration and Dev",
          flush=True)
    cal = _predict(model, tokenizer, splits["calibration"], cfg)
    temperature = obj.fit_temperature(cal)
    dev = _predict(model, tokenizer, splits["dev"], cfg)
    tables = {"raw": _metrics(dev, cfg)}
    for name, preds in (("calibration", cal), ("dev", dev)):
        scaled = [obj.calibrated(p, temperature) for p in preds]
        data._check_predictions(splits[name], scaled)
        if name == "dev":
            tables["T1"] = _metrics(scaled, cfg)
        for p, s in zip(preds, scaled, strict=True):
            for view in data.ORDERS:
                p["views"][view]["probs_T1"] = s["views"][view]["probs"]
    summary = {"T1": temperature, "dev": tables, "think": health}
    artifact.publish([("dev.jsonl", data._jsonl(dev)), ("calibration.jsonl", data._jsonl(cal)),
                      ("metrics.json", ck._json_bytes(summary))])


def _compare(arms):
    comparisons = {}
    print("\nDev original minus Base reference | lower ΔBrier/ΔNLL is better")
    print("temp  arm  Base view    ΔAcc   ΔBrier     ΔNLL  ΔMidECE  ΔMass_p50  Δthink_flags")
    for temp in ("raw", "T1"):
        base = arms["Base"]["dev"][temp]["all"]["views"]
        comparisons[temp] = {}
        for arm in ARMS:
            view = arms[arm]["dev"][temp]["all"]["views"]["original"]
            comparisons[temp][arm] = {}
            for name in ("original", "canonical"):
                ref = base[name]
                delta = {}
                for key in ("accuracy", "brier", "nll", "mid_ece"):
                    a, b = view["hard"][key], ref["hard"][key]
                    delta[key] = None if a is None or b is None else a - b
                delta["mass_p50"] = view["raw_mass"]["p50"] - ref["raw_mass"]["p50"]
                delta["think_flags"] = arms[arm]["think"]["flagged"] - arms["Base"]["think"]["flagged"]
                comparisons[temp][arm][name] = delta
                mid = "      --" if delta["mid_ece"] is None else f"{delta['mid_ece']:+8.4f}"
                print(f"{temp:5} {arm:4} {name:9} {delta['accuracy']:+7.4f} {delta['brier']:+8.4f} "
                      f"{delta['nll']:+8.4f} {mid} {delta['mass_p50']:+11.2e} {delta['think_flags']:+5d}")

    def rank(arm):
        table = arms[arm]["dev"]["raw"]["all"]
        h = table["views"]["original"]["hard"]
        return h["brier"], table["eligible_shuffle"]["flip"], h["nll"]

    best = min(ARMS, key=rank)
    checkpoint = arms[best]["checkpoint"]
    health = arms[best]["think"]
    selection = {
        "arm": best, "rule": "Dev raw original H_Brier, then eligible shuffle Flip, then H_NLL (min)",
        "checkpoint": checkpoint, "adapter": str(_adapter_path(checkpoint)),
        "adapter_sha256": checkpoint["files"]["adapter.safetensors"],
        "beats_base_brier": {v: diff["brier"] < 0 for v, diff in comparisons["raw"][best].items()},
        "think_review": health["flagged"] > arms["Base"]["think"]["flagged"]
                        or health["largest_identical"] * 2 >= health["n"],
    }
    print(f"[Dev candidate] {best} | beats Base Brier {selection['beats_base_brier']} "
          f"| think review={selection['think_review']}\n{selection['adapter']}")
    return comparisons, selection


def run_w1_03(model, tokenizer, cfg_path="configs/w1_03.yaml", *, model_revision=None):
    """Run or resume all arms. Leave the shared native model in its initial eval state."""
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    d.need(cfg["groups_per_update"] == 16 and cfg["train_batch_tokens"] >= 2 * cfg["max_tokens"]
           and 16 <= cfg["think_samples"] <= 32 and cfg["think_tokens"] > 0
           and 0 < cfg["warmup_updates"] < 250 and cfg["checkpoint_every"] > 0,
           "Invalid W1-03 budget")
    root = data._drive(cfg["drive_root"])
    check = ev.check_base(model, tokenizer, cfg)
    text = model.model.language_model
    d.need(not torch.is_inference_mode_enabled() and not text.is_activation_checkpointing
           and not getattr(text, "_require_grads_hooks", None), "Expected clean W1-01 eval state")
    params = _adapters(model)
    identity = data._model_identity(model, tokenizer, model_revision)
    splits, hashes = _read_work(cfg, identity)
    plan, budget = _plan(tokenizer, splits["train"], cfg)
    cases = _think_inputs(tokenizer, splits["dev"], cfg)
    sources = ("train.py", "objectives.py", "data.py", "decision.py", "evaluate.py", "checkpoint.py")
    binding = {"config": cfg, "model": identity, "work_sha256": hashes, "budget": budget,
               "implementation_sha256": {n: ck.sha256_file(Path(__file__).with_name(n)) for n in sources},
               "adapter_dtypes": dict(Counter(str(p.dtype) for p in params.values()))}
    run = root / data._digest(binding)
    init = data._Artifact(run, "initial", {"experiment": run.name})
    original = {n: p.detach().cpu().contiguous() for n, p in params.items()}
    if not init.ref:
        init.publish([("initial.safetensors", save(original))])
    initial = load_file(str(init.file("initial.safetensors")))
    d.need(all(not p.count_nonzero().item() for n, p in initial.items() if ".lora_B." in n),
           "Stored initialization has a nonzero B")
    rng, arms = _rng(), {}
    try:
        for arm in ("Base", *ARMS):
            _copy(params, initial)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)
            ref, stats = None, []
            if arm != "Base":
                folder = run / arm
                step, ref, stats = _latest(folder, len(plan))
                with torch.enable_grad(), torch.autocast(device_type="cuda", enabled=False):
                    ref, stats = _train(model, tokenizer, params, plan, cfg, folder, step, ref, stats)
                # Evaluate the round-tripped checkpoint, with the original native adapter dtype.
                if step < len(plan):
                    _copy(params, load_file(str(_adapter_path(ref))))
                gc.collect()
                torch.cuda.empty_cache()
            artifact = data._Artifact(run, f"eval-{arm}", {
                "experiment": run.name, "init": init.sha, "checkpoint": ref and ref["manifest_sha256"],
            })
            if arm != "Base":
                d.need(torch.stack([p.detach().count_nonzero() for n, p in params.items()
                                    if ".lora_B." in n]).sum().item() > 0, "No LoRA B updates")
            if not artifact.ref:
                _evaluate(model, tokenizer, splits, cases, cfg, artifact)
            summary = artifact.json("metrics.json")
            arms[arm] = {**summary, "checkpoint": ref, "training": stats, "predictions": artifact.ref}
            _show(arm, summary)
    finally:
        model.eval()
        model.zero_grad(set_to_none=True)
        _copy(params, original)
        _set_rng(rng)
        gc.collect()
        torch.cuda.empty_cache()
    d.need(all(torch.equal(p.detach().cpu(), original[n]) for n, p in params.items()),
           "Original adapters were not restored")
    comparison, selection = _compare(arms)
    report = {"schema": 1, **binding, "base_check": check, "initial": init.ref, "arms": arms,
              "temperature_fit": "Calibration original hard NLL, T in [0.1, 10]",
              "comparisons": comparison, "selection": selection}
    result = data._Artifact(run, "report", {"experiment": run.name, "content": data._digest(report)})
    if not result.ref:
        result.publish([("w1_03_report.json", ck._json_bytes(report)), ("best.json", ck._json_bytes(selection))])
    print(f"[W1-03] {result.file('w1_03_report.json')} "
          f"sha256={result.ref['files']['w1_03_report.json']}\nBest reference {result.file('best.json')}",
          flush=True)
    return report
