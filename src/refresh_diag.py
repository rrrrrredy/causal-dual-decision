"""W1-06B-Refresh-Diag. Frozen Train-only collection on one Colab GPU."""

import time
from collections import Counter
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

from . import checkpoint as ck, data, decision as d, diagnostics, diag_inputs, drafts
from . import evaluate as ev, refresh_metrics as metrics, repair_train, scale_train, stage_b, train

REPORT = "w1_06b_refresh_diag_report.json"


def _config(path):
    def read(name):
        return yaml.safe_load(path.with_name(name).read_text(encoding="utf-8"))

    old = read("w1_04.yaml")
    cfg = {k: old[k] for k in (
        "root", "model_revision", "tokenizer_sha256", "experiment", "train_sha256", "seed",
        "a2_manifest_sha256", "adapter_sha256", "max_tokens", "min_body", "top_k", "temperature",
        "decode_pad", "decode_batch", "decode_tokens")}
    cfg["pool"] = read("w1_06b_scale.yaml")["pool"]
    cfg.update(read(path.name))
    d.need((cfg["questions"], cfg["part_size"], cfg["draws"], cfg["token_limit"],
            cfg["seed"], cfg["max_tokens"], cfg["top_k"], cfg["temperature"], cfg["teacher_style"])
           == (1024, 128, 4, 64, 42, 2048, 32, .7, 0), "Frozen draw protocol changed")
    return cfg


def _adapter(folder, arm, step, pin):
    # Read only the authenticated adapter. No optimizer, report or best.json.
    run_id, sha = pin
    marker = folder / arm / run_id / ck.MANIFEST
    raw = marker.read_bytes()
    meta = data._loads(raw)
    d.need(data._sha(raw) == sha and meta["arm"] == arm and meta["step"] == step
           and meta["experiment"] == folder.name and meta["run_id"] == run_id, "Adapter pin mismatch")
    path = ck._member(marker.parent, "adapter.safetensors")
    expected = meta["files"][path.name]
    d.need(ck.sha256_file(path) == expected, "Adapter SHA-256 mismatch")
    return path, expected


def _sample(root, scale, decoder, cfg):
    # W1-04 proposals and every W1-06B rescore / greedy prompt came from these 4,000.
    old = stage_b._work(root, "train", cfg)
    pool = scale_train._pool(root, cfg, old)  # one representative per remaining Train component
    ext, em = diag_inputs._manifest(scale, "extension", cfg["extension"])
    _, plan = diag_inputs._manifest(scale, "plan", cfg["plan"])
    d.need(plan["inputs"] == {"extension": cfg["extension"][1], "train": cfg["train_sha256"]}
           and em["inputs"]["experiment"] == scale.name, "Disconnected Train plan")
    mining = data._loads(diag_inputs._read(ext, em, "mining.json"))
    refs = mining["shards"]
    excluded = {r["component"] for r in old}
    screened = set()
    # Use every input ID, including rejected and unconsumed rows of the last length shard.
    # Only the manifest is needed to authenticate its ID list.
    for kind, prefix in (("screen", "screen"), ("A2", "proposals"), ("B0", "negative")):
        seen = set()
        for i, sha in enumerate(refs[kind]):
            stage = f"{prefix}-{i:03d}"
            markers = list((scale / stage).glob("*/manifest.json"))
            matches = [m for m in markers if ck.sha256_file(m) == sha]
            d.need(len(matches) == 1, f"Missing pinned Train screening manifest {stage}")
            _, info = diag_inputs._manifest(scale, stage, [matches[0].parent.name, sha])
            ids = info["inputs"]["ids"]
            d.need(0 < len(ids) <= 160 and len(set(ids)) == len(ids) and not seen.intersection(ids)
                   and all(u in pool for u in ids), "Unknown Train screening IDs")
            seen.update(ids)
        if kind == "screen":
            screened = seen
        else:
            d.need(seen <= screened, f"{kind} candidates outside screened components")
    extra = [data._loads(line) for line in diag_inputs._read(ext, em, "extra.jsonl").splitlines()]
    d.need(len(refs["screen"]) == 56 and len(extra) == len({r["id"] for r in extra}) == 8800
           and all(r["id"] in screened and pool[r["id"]] == r for r in extra),
           "Scale training rows not covered by exclusions")
    excluded.update(pool[u]["component"] for u in screened)
    # Randomize components, not rows. Length is the only additional eligibility filter.
    order = sorted(pool, key=lambda u: data._digest([cfg["sample_seed"], pool[u]["component"]]))
    picked, overlength = [], 0
    for uid in order:
        row = pool[uid]
        if row["component"] in excluded:
            continue
        views = ev.encode_orders(decoder.tok, row, cfg)
        lengths = {k: len(x[0]) for k, x in views.items()}
        if max(lengths.values()) > cfg["max_tokens"]:
            overlength += 1
            continue
        picked.append({"row": row, "lengths": lengths})
        if len(picked) == cfg["questions"]:
            break
    groups = {e["row"]["component"] for e in picked}
    d.need(len(groups) == len(picked) == 1024 and groups.isdisjoint(excluded)
           and all(e["row"]["split"] == "train" for e in picked), "Fresh Train cohort unavailable")
    return picked, {"old_ids": len(old), "scale_input_ids": len(screened), "extra": len(extra),
                    "exclusions": len(excluded), "excluded_sha256": data._digest(sorted(excluded)),
                    "overlength": overlength, "overlap": len(groups & excluded), "components": len(groups),
                    "sources": dict(Counter(x["row"]["source_dataset"] for x in picked)),
                    "K": dict(Counter(str(len(x["row"]["options"])) for x in picked)),
                    "lengths": drafts._distribution([x["lengths"]["original"] for x in picked])}


def _sample_four(decoder, rows, seed):
    # The same label-free prompt, order, batch geometry and RNG stream for A and B.
    # Repeat rows before batching to keep four independent categorical draws per UID.
    cfg = decoder.cfg
    sequence = [(r, drafts._teacher_prompt(decoder.tok, r, cfg["teacher_style"]) + decoder.ctl.opening)
                for r in rows]
    sequence.sort(key=lambda x: len(x[1]))
    items = [item for item in sequence for _ in range(cfg["draws"])]
    rng = torch.Generator(device=decoder.device)
    by_id = {r["id"]: [] for r in rows}
    for j, block in enumerate(drafts.batches(items, cfg)):
        # Re-align after every batch, even if the other generator stopped earlier.
        rng.manual_seed(seed + j)
        batch, prompts = zip(*block, strict=True)
        h, state = decoder.prefill(prompts)
        result = decoder.generate(h, state, batch, rng)
        for row, g in zip(batch, result, strict=True):
            by_id[row["id"]].append({**g, "batch_seed": seed + j})
        del h, state
    d.need(all(len(v) == 4 for v in by_id.values()), "Incomplete draw grid")
    return by_id


def _generate(decoder, rows, origin, seed):
    four = _sample_four(decoder, rows, seed)
    if origin == "B":
        # Native P, no teacher note. Retain recurrent readouts separately from chunk rescoring.
        items = [(r, train._original(decoder.tok, r)[0]) for r in rows]
        for block in drafts.batches(items, decoder.cfg):
            for rec in decoder.dev(block):
                four[rec["id"]].extend([
                    {"body": rec["body"], "stop": rec["stop"], "native_closed": rec["p_closed"],
                     "native_s1": rec["s1"]},
                    {"body": [], "stop": "empty", "native_closed": rec["empty"], "native_s1": rec["s1"]}])
    return [{"id": row["id"], "drafts": four[row["id"]]} for row in rows]


def _score(decoder, records, ref):
    # New P cache per frozen reference. Never reuse a generator's state across adapters.
    items = [(rec, train._original(decoder.tok, rec["row"])[0]) for rec in records]
    for block in drafts.batches(items, decoder.cfg):
        group, ids = zip(*block, strict=True)
        rows = [item["row"] for item in group]
        h, (cache, mask) = decoder.prefill(ids)
        for item, p in zip(group, decoder.read(h, rows), strict=True):
            item["s1"][ref] = p
        for j in range(10):
            suffixes = [item["candidates"][j]["suffix"] for item in group]
            branch = (d.clone_hybrid_cache(cache), mask)
            last, updated = decoder.extend(branch, suffixes)
            for item, p in zip(group, decoder.read(last, rows), strict=True):
                item["candidates"][j]["p_closed"][ref] = p
            del last, branch, updated
        del h, cache, mask


def _join(subset, parts, decoder):
    records = []
    for item, a, b in zip(subset, *parts, strict=True):
        uid = item["row"]["id"]
        d.need(uid == a["id"] == b["id"] and len(a["drafts"]) == 4 and len(b["drafts"]) == 6,
               "Unpaired generator rows")
        candidates = []
        for tag, g in zip(metrics.TAGS, a["drafts"] + b["drafts"], strict=True):
            suffix = decoder.ctl.opening + tuple(g["body"]) + decoder.ctl.closing
            d.need(len(suffix) <= 64 and (g["stop"] == "empty") == (tag == "empty"), "Bad suffix")
            candidates.append({**g, "tag": tag, "suffix": list(suffix), "clean": repair_train._clean(g, decoder),
                               "p_closed": {}})
        records.append({**item, "id": uid, "s1": {}, "candidates": candidates})
    return records


def _collect(run, cohort, decoder, params, adapters):
    cfg = decoder.cfg
    records, refs = [], []
    items = sorted(cohort, key=lambda item: item["lengths"]["original"])
    for i, subset in enumerate(data._chunks(items, cfg["part_size"])):
        rows = [e["row"] for e in subset]
        ids = [r["id"] for r in rows]
        seed = cfg["sample_seed"] + i * 1000
        prefix = f"part-{i:02d}"
        parts, parents = [], {}
        for source in ("A", "B"):
            part = data._Artifact(run, f"{prefix}/{source}", {"seed": seed, "ids": ids})
            if not part.ref:
                print(f"[{prefix}] generator {source}", flush=True)
                if source == "A":
                    with diagnostics._without_lora(decoder.layers, {}):
                        payload = _generate(decoder, rows, source, seed)
                else:
                    train._copy(params, adapters["scale"])
                    payload = _generate(decoder, rows, source, seed)
                part.publish([("draws.jsonl", data._jsonl(payload))])
            parents[source] = part.sha
            parts.append(list(data._rows([part.file("draws.jsonl")])))
        paired = data._Artifact(run, f"{prefix}/paired", {"draws": parents, "ids": ids})
        if not paired.ref:
            block = _join(subset, parts, decoder)
            for key in ("scale", "A2"):
                train._copy(params, adapters[key])
                _score(decoder, block, key)
            for item in block:
                metrics.annotate(item)
            paired.publish([("candidates.jsonl", data._jsonl(block))])
        block = list(data._rows([paired.file("candidates.jsonl")]))
        d.need([e["id"] for e in block] == ids and all(e["row"] == r for e, r in zip(block, rows)),
               "Committed Train cohort changed")
        refs.append(paired.ref)
        records.extend(block)
        print(f"[{prefix}] verified {len(records)}/1024 | {paired.sha[:12]}", flush=True)
    return records, refs


@torch.no_grad()
def run_w1_06b_refresh_diag(model, tokenizer, cfg_path=None, *, model_revision=None):
    """One live native model, no gradient updates. Only Train artifacts and adapter weights."""
    here = Path(__file__).resolve().parent
    path = Path(cfg_path) if cfg_path else here.parent / "configs" / "w1_06b_refresh_diag.yaml"
    cfg = _config(path)
    root = data._drive(Path(cfg["root"]))
    scale = root / "w1_06b_scale" / cfg["scale_experiment"]
    ev.check_base(model, tokenizer, cfg)
    identity = data._model_identity(model, tokenizer, model_revision)
    d.need(all(identity[k] == cfg[k] for k in ("model_revision", "tokenizer_sha256")), "Wrong base")
    decoder = drafts.Decoder(model, tokenizer, cfg)
    params = train._adapters(model)
    d.need(len(params) == 400 and all(p.dtype == torch.bfloat16 for p in params.values()),
           "Expected 400 BF16 LoRA tensors")
    code = {name: ck.sha256_file(here / name) for name in (
        "refresh_diag.py", "refresh_metrics.py", "drafts.py", "decision.py", "evaluate.py", "data.py",
        "scale_train.py", "stage_b.py", "train.py", "repair_train.py", "diagnostics.py", "objectives.py",
        "checkpoint.py", "diag_inputs.py")}
    binding = {"config": cfg, "source_sha256": code}
    final = data._Artifact(root, "w1_06b_refresh_diag", binding)
    run = final.base
    print("[Refresh-Diag]", run, flush=True)
    if final.ref:
        result = final.json(REPORT)
        metrics.show(result, final)
        return result

    start = time.monotonic()
    files = {"A2": _adapter(root / "w1_03" / cfg["experiment"], "A2", 250,
                            [cfg["a2_run"], cfg["a2_manifest_sha256"]]),
             "scale": _adapter(scale / cfg["plan"][1], "B2-scale", 800, cfg["scale_checkpoint"])}
    d.need(files["A2"][1] == cfg["adapter_sha256"], "Wrong A2 adapter")
    plan = data._Artifact(run, "cohort", {"experiment": run.name})
    if not plan.ref:
        picked, audit = _sample(root, scale, decoder, cfg)
        plan.publish([("cohort.jsonl", data._jsonl(picked)), ("audit.json", ck._json_bytes(audit))])
    cohort = list(data._rows([plan.file("cohort.jsonl")]))
    audit = plan.json("audit.json")
    d.need(len(cohort) == len({x["row"]["component"] for x in cohort}) == 1024
           and len({x["row"]["id"] for x in cohort}) == 1024 and audit["overlap"] == 0
           and all(x["row"]["split"] == "train" and max(x["lengths"].values()) <= 2048 for x in cohort),
           "Invalid committed Train selection")
    print(f'[Train] excluded {audit["exclusions"]} components | kept 1024 | overlap=0', flush=True)

    # Only adapter tensors are staged on CPU. All layers share the same GPU model.
    adapters = {k: load_file(str(file), device="cpu") for k, (file, _) in files.items()}
    saved = {k: p.detach().cpu().contiguous() for k, p in params.items()}
    rng = train._rng()
    try:
        with torch.autocast(device_type="cuda", enabled=False):
            records, parts = _collect(run, cohort, decoder, params, adapters)
    finally:
        model.eval()
        train._copy(params, saved)
        train._set_rng(rng)
        d.need(all(p.requires_grad and p.grad is None and torch.equal(p.detach().cpu(), saved[k])
                   for k, p in params.items()), "Adapter restoration failed")
        ev.check_base(model, tokenizer, cfg)
        print("[restore] 400/400 adapter tensors verified", flush=True)

    report = {"stage": "W1-06B-Refresh-Diag", "scope": "Train-only, frozen, advisory only",
              "run_id": run.name, "model": identity, **binding, "restored_tensors": len(saved),
              "adapters": {k: sha for k, (_, sha) in files.items()},
              "cohort": plan.ref, "audit": audit, "paired_shards": parts,
              **metrics.summarize(records, cfg["decision"])}
    final.publish([(REPORT, ck._json_bytes(report))])
    print(f"[session] {(time.monotonic()-start)/60:.1f} min")
    metrics.show(report, final)
    return report
