"""Native P only. One frozen B2-scale adapter, one prefill per Train question."""

import time
from collections import Counter
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

from . import checkpoint as ck, data, decision as d, diag_inputs, drafts, evaluate as ev
from . import native_p_metrics as metrics, refresh_diag, repair_train, scale_train, stage_b, train

REPORT = "w1_06b_native_p_diag_report.json"


def _config(path):
    def read(name):
        return yaml.safe_load(path.with_name(name).read_text(encoding="utf-8"))

    # Whitelist pins. Do not inherit either the old teacher prompt or development paths.
    old = read("w1_04.yaml")
    cfg = {k: old[k] for k in ("root", "model_revision", "tokenizer_sha256", "train_sha256",
                               "seed", "max_tokens", "min_body", "decode_batch", "decode_tokens", "decode_pad")}
    cfg["pool"] = read("w1_06b_scale.yaml")["pool"]
    for name, keys in (("w1_06b_refresh_diag.yaml", ("scale_experiment", "plan", "scale_checkpoint")),
                       ("w1_06b_refresh_sft.yaml", ("diagnostic", "diagnostic_sha256", "parent_adapter_sha256"))):
        old = read(name)
        cfg.update({k: old[k] for k in keys})
    cfg.update(read(path.name))
    d.need((cfg["seed"], cfg["max_tokens"], cfg["min_body"], cfg["questions"], cfg["part_size"],
            cfg["sample_seed"], cfg["draws"], cfg["temperature"], cfg["top_k"], cfg["token_limit"],
            cfg["high_duel_fraction"]) == (42, 2048, 12, 256, 128, 62021, 4, .7, 32, 64, .2)
           and cfg["decision"] == {"seed": 62022, "bootstrap": 2000, "min_natural_coverage": .8,
                                   "preference_gap": .005, "empty_gap": 0., "pair_win_margin": .01,
                                   "min_pair_rate": .0625, "material_gain": .002, "queue": ["A1", "A2", "A3"]},
           "Native-P protocol changed")
    return cfg


def _cohort(root, decoder):
    cfg = decoder.cfg
    old = stage_b._work(root, "train", cfg)
    pool = scale_train._pool(root, cfg, old)
    folder, meta = diag_inputs._manifest(root, "w1_06b_refresh_diag", cfg["diagnostic"])
    raw = diag_inputs._read(folder, meta, refresh_diag.REPORT)
    report = data._loads(raw)
    d.need(data._sha(raw) == cfg["diagnostic_sha256"] and report["run_id"] == folder.name
           and report["scope"].startswith("Train-only") and report["adapters"]["scale"] == cfg["parent_adapter_sha256"]
           and all(cfg[k] == report["config"][k] for k in ("pool", "seed", "train_sha256", "scale_experiment",
                                                           "plan", "scale_checkpoint", "model_revision", "tokenizer_sha256")),
           "Disconnected Train diagnostic")
    # Same ordered Train representatives as Refresh-SFT, including the last unused screening tail.
    audit = report["audit"]
    historical = {r["component"] for r in old}
    historical.update(pool[u]["component"] for u in list(pool)[:audit["scale_input_ids"]])
    d.need(len(historical) == audit["exclusions"] == 12856 and audit["scale_input_ids"] == 8960
           and data._digest(sorted(historical)) == audit["excluded_sha256"], "Prior screening digest mismatch")

    ref = report["cohort"]
    base, cm = diag_inputs._manifest(folder, "cohort", [Path(ref["path"]).parent.name, ref["manifest_sha256"]])
    prior = [data._loads(line)["row"] for line in diag_inputs._read(base, cm, "cohort.jsonl").splitlines()]
    prior_ids = {r["id"] for r in prior}
    diag = {r["component"] for r in prior}
    d.need(len(prior) == len(diag) == len(prior_ids) == 1024 and historical.isdisjoint(diag)
           and all(pool.get(r["id"]) == r for r in prior), "Changed diagnostic cohort")

    # The authenticated rows are 1200 fresh anchors followed by 400 reuses of the diagnostic.
    base, sm = diag_inputs._manifest(root / "w1_06b_refresh_sft" / cfg["sft_run"], "selection", cfg["selection"])
    rows = [data._loads(line) for line in diag_inputs._read(base, sm, "rows.jsonl").splitlines()]
    anchors = {r["component"] for r in rows[:1200]}
    excluded = historical | diag | anchors
    d.need(sm["inputs"]["diagnostic"] == cfg["diagnostic"] and len(rows) == len({r["id"] for r in rows}) == 1600
           and all(pool.get(r["id"]) == r for r in rows) and all(r["id"] in prior_ids for r in rows[1200:])
           and len(anchors) == 1200 and len(excluded) == 15080, "Refresh-SFT Train exclusions changed")

    picks, skipped = [], 0
    for row in sorted(pool.values(), key=lambda r: data._digest([cfg["sample_seed"], r["component"]])):
        if row["component"] in excluded:
            continue
        lengths = {k: len(v[0]) for k, v in ev.encode_orders(decoder.tok, row, cfg).items()}
        if max(lengths.values()) > cfg["max_tokens"]:
            skipped += 1
            continue
        picks.append({"row": row, "lengths": lengths})
        if len(picks) == cfg["questions"]:
            break
    chosen = {item["row"]["component"] for item in picks}
    d.need(len(chosen) == 256 and chosen.isdisjoint(excluded), "Insufficient independent Train components")
    return picks, {"historical": len(historical), "refresh_diag": len(diag), "refresh_anchors": len(anchors),
                   "excluded": len(excluded), "excluded_sha256": data._digest(sorted(excluded)),
                   "components": len(chosen), "overlap": len(chosen & excluded), "overlength": skipped,
                   "sources": dict(Counter(x["row"]["source_dataset"] for x in picks)),
                   "K": dict(Counter(str(len(x["row"]["options"])) for x in picks)),
                   "lengths": drafts._distribution([x["lengths"]["original"] for x in picks])}


def _decode(decoder, rows, h, state, rng):
    """Six aligned blocks. Read each row immediately after the closing newline."""
    ctl, n = decoder.ctl, len(rows)
    d.need(len(ctl.tail) == 1 and ctl.budget == decoder.cfg["token_limit"], "Changed controller")
    traces = [{"tag": tag, "body": [], "stop": None, "sum_logp": 0.} for tag in metrics.TAGS for _ in rows]
    terminal = torch.empty_like(h)
    pending, done = [], 0
    for t in range(ctl.last_body + 2):
        # Only one position of the vocabulary is resident. Score sampled tokens under the
        # untruncated native policy (T=1), never under the top-k proposal distribution.
        logits = decoder.head(h[:5*n])
        values, indices = logits[n:].topk(decoder.cfg["top_k"], dim=-1)
        proposal = (values.float() / decoder.cfg["temperature"]).softmax(-1)
        draws = indices.gather(1, torch.multinomial(proposal, 1, generator=rng)).squeeze(1)
        ids = torch.cat((logits[:n].argmax(-1), draws))
        logp = logits.float().log_softmax(-1).gather(1, ids[:, None]).squeeze(1).tolist()
        proposed = ids.tolist() + [ctl.end] * n
        sent = [decoder.tok.pad_token_id] * len(traces)
        for i in pending:
            sent[i] = ctl.tail[0]
        ending = []
        for i, (g, token) in enumerate(zip(traces, proposed, strict=True)):
            if g["stop"] is not None:
                continue
            if g["tag"] == "empty":
                g["stop"] = "empty"
            elif token == ctl.end:
                g["stop"] = "natural"
            elif token in decoder.stops:
                g["stop"] = "special"
            elif t == ctl.last_body:
                g["stop"] = "limit"
            else:
                sent[i] = token
                g["body"].append(token)
                g["sum_logp"] += logp[i]
                continue
            sent[i] = ctl.end
            ending.append(i)
        h, state = decoder.extend(state, [(tok,) for tok in sent])
        if pending:
            terminal[pending] = h[pending]
            done += len(pending)
        pending = ending
        if done == len(traces):
            break
    d.need(done == len(traces), "Missing terminal readout")
    for g, p in zip(traces, decoder.read(terminal, list(rows) * len(metrics.TAGS)), strict=True):
        g["p_closed"] = p
        g["clean"] = repair_train._clean(g, decoder)
        g["mean_logp"] = g["sum_logp"] / len(g["body"]) if g["body"] else None
    return traces


def _block(decoder, items, seed):
    rows, ids = zip(*items, strict=True)
    n = len(rows)
    h, (cache, mask) = decoder.prefill(ids)
    s1 = decoder.read(h, rows)
    # Fork the pristine P for independent whole-suffix replay. Controls, positions and
    # all prefix KV/conv/recurrent tensors are identical for greedy, four draws and empty.
    opened, (live, opened_mask) = decoder.extend((d.clone_hybrid_cache(cache), mask), [decoder.ctl.opening] * n)
    ix = torch.arange(n, device=decoder.device).repeat(len(metrics.TAGS))
    state = (d.select_hybrid_cache(live, ix, preserve=False), opened_mask.index_select(0, ix))
    rng = torch.Generator(device=decoder.device).manual_seed(seed)
    traces = _decode(decoder, rows, opened.index_select(0, ix), state, rng)
    del state, live
    suffixes = [decoder.ctl.opening + tuple(g["body"]) + decoder.ctl.closing for g in traces]
    d.need(max(map(len, suffixes)) <= 64, "Exceeded 64 tokens including delimiters")
    replay = (d.select_hybrid_cache(cache, ix, preserve=False), mask.index_select(0, ix))
    last, _ = decoder.extend(replay, suffixes)
    probs = decoder.read(last, list(rows) * len(metrics.TAGS))
    for g, p, suffix in zip(traces, probs, suffixes, strict=True):
        g.update(p_replay=p, suffix=list(suffix))
    result = []
    for i, row in enumerate(rows):
        record = {"id": row["id"], "component": row["component"], "batch_seed": seed,
                  "prefix_sha256": data._digest(ids[i]), "prompt_tokens": len(ids[i]),
                  "s1": s1[i], "candidates": traces[i::n]}
        metrics.annotate(record, row)
        result.append(record)
    return result


def _collect(run, plan, cohort, decoder):
    cfg = decoder.cfg
    # Account for all six rows per prompt in the existing token and sequence limits.
    limits = {**cfg, "decode_batch": cfg["decode_batch"] // len(metrics.TAGS),
              "decode_tokens": cfg["decode_tokens"] // len(metrics.TAGS)}
    items = sorted(cohort, key=lambda x: x["lengths"]["original"])
    records, receipts = [], []
    for i, part in enumerate(data._chunks(items, cfg["part_size"])):
        seed = cfg["sample_seed"] + i * 1000
        rows = [item["row"] for item in part]
        ids = [row["id"] for row in rows]
        artifact = data._Artifact(run, f"part-{i:02d}", {"cohort": plan.sha, "ids": ids, "seed": seed})
        if not artifact.ref:
            samples = []
            prompts = [(r, train._original(decoder.tok, r)[0]) for r in rows]
            d.need(all(len(p) == x["lengths"]["original"] for (_, p), x in zip(prompts, part, strict=True)),
                   "Native prompt lengths changed")
            for j, block in enumerate(drafts.batches(prompts, limits)):
                samples.extend(_block(decoder, block, seed + j))
            artifact.publish([("trajectories.jsonl", data._jsonl(samples))])
        block = list(data._rows([artifact.file("trajectories.jsonl")]))
        d.need([x["id"] for x in block] == ids and len(block) == 128
               and all(x["component"] == r["component"] for x, r in zip(block, rows, strict=True)),
               "Unpaired Train shard")
        records.extend(block)
        receipts.append(artifact.ref)
        print(f"[Native-P] verified {len(records)}/256 | {artifact.sha[:12]}", flush=True)
    return records, receipts


@torch.no_grad()
def run_w1_06b_native_p_diag(model, tokenizer, cfg_path=None, *, model_revision=None):
    """Colab only. No updates, fitted gates, development predictions or automatic next stage."""
    here = Path(__file__).resolve().parent
    cfg = _config(Path(cfg_path) if cfg_path else here.parent / "configs" / "w1_06b_native_p_diag.yaml")
    root = data._drive(Path(cfg["root"]))
    ev.check_base(model, tokenizer, cfg)
    identity = data._model_identity(model, tokenizer, model_revision)
    d.need(all(identity[k] == cfg[k] for k in ("model_revision", "tokenizer_sha256")), "Wrong base")
    decoder = drafts.Decoder(model, tokenizer, cfg)
    params = train._adapters(model)
    d.need(len(params) == 400 and all(p.dtype == torch.bfloat16 for p in params.values()),
           "Expected clean BF16 smoke adapters")
    code = {name: ck.sha256_file(here / name) for name in (
        "native_p_diag.py", "native_p_metrics.py", "refresh_diag.py", "refresh_metrics.py",
        "drafts.py", "diagnostics.py", "decision.py", "evaluate.py", "data.py", "scale_train.py",
        "stage_b.py", "train.py", "repair_train.py", "objectives.py", "checkpoint.py", "diag_inputs.py")}
    binding = {"config": cfg, "model": identity, "source_sha256": code}
    final = data._Artifact(root, "w1_06b_native_p_diag", binding)
    run = final.base
    print("[Native-P]", run, flush=True)
    if final.ref:
        report = final.json(REPORT)
        metrics.show(report, final)
        return report

    start = time.monotonic()
    scale = root / "w1_06b_scale" / cfg["scale_experiment"]
    path, digest = refresh_diag._adapter(scale / cfg["plan"][1], "B2-scale", 800, cfg["scale_checkpoint"])
    d.need(digest == cfg["parent_adapter_sha256"], "Wrong frozen step-800 adapter")
    plan = data._Artifact(run, "cohort", {"experiment": run.name})
    if not plan.ref:
        cohort, audit = _cohort(root, decoder)
        plan.publish([("cohort.jsonl", data._jsonl(cohort)), ("audit.json", ck._json_bytes(audit))])
    cohort = list(data._rows([plan.file("cohort.jsonl")]))
    audit = plan.json("audit.json")
    d.need(audit["excluded"] == 15080 and audit["overlap"] == 0
           and len(cohort) == len({x["row"]["component"] for x in cohort}) == 256
           and len({x["row"]["id"] for x in cohort}) == 256
           and all(x["row"]["split"] == "train" and set(x["lengths"]) == {"original", "shuffled", "canonical"}
                   and max(x["lengths"].values()) <= 2048 for x in cohort), "Invalid frozen cohort")
    print("[Train] 15,080 excluded | 256 new components | overlap=0", flush=True)
    saved = {k: p.detach().cpu().contiguous() for k, p in params.items()}
    rng = train._rng()
    try:
        train._copy(params, load_file(str(path), device="cpu"))
        with torch.autocast(device_type="cuda", enabled=False):
            records, parts = _collect(run, plan, cohort, decoder)
    finally:
        train._copy(params, saved)
        train._set_rng(rng)
        d.need(all(p.grad is None and torch.equal(p.detach().cpu(), saved[k]) for k, p in params.items()),
               "Adapter restoration failed")
        ev.check_base(model, tokenizer, cfg)
        print("[restore] 400/400 adapter tensors verified", flush=True)

    report = {"stage": "W1-06B-Native-P-Diag", "scope": "Train-only, frozen B2-scale step 800",
              "run_id": run.name, **binding, "restored_tensors": len(saved), "adapter_sha256": digest,
              "cohort": plan.ref, "audit": audit, "shards": parts, **metrics.summarize(records, cfg)}
    final.publish([(REPORT, ck._json_bytes(report))])
    print(f"[session] {(time.monotonic()-start)/60:.1f} min")
    metrics.show(report, final)
    return report
