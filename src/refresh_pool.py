"""Frozen Refresh-Diag draws, component-exclusive roles and prefix-matched S1 targets."""

from collections import Counter
from pathlib import Path
from statistics import fmean

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from . import checkpoint as ck, data, diag_inputs, drafts, evaluate as ev, refresh_diag
from . import refresh_metrics, repair_train, scale_train, stage_b, train
from .decision import need


PRIORITY = ("RW", "moderate_wrong_up_WW", "other_high_entropy_WW", "other_WW", "other")
ORIGINS = ("greedy", "B_sample")


def _candidates(root, cfg):
    folder, meta = diag_inputs._manifest(root, "w1_06b_refresh_diag", cfg["diagnostic"])
    need(meta["files"][refresh_diag.REPORT] == cfg["diagnostic_sha256"], "Unexpected diagnostic report")
    report = data._loads(diag_inputs._read(folder, meta, refresh_diag.REPORT))
    need(report["run_id"] == folder.name and report["scope"].startswith("Train-only")
         and report["decision"]["suggestion"] == "REFRESH_SFT"
         and report["adapters"]["scale"] == cfg["parent_adapter_sha256"]
         and all(report["config"][k] == cfg[k] for k in (
             "train_sha256", "pool", "model_revision", "tokenizer_sha256", "scale_experiment",
             "plan", "scale_checkpoint", "seed", "max_tokens"))
         and len(report["paired_shards"]) == 8, "Disconnected diagnostic inputs")
    grid = {}
    for i, receipt in enumerate(report["paired_shards"]):
        # Only take the digest locator from the pinned receipt, never follow its path.
        pin = [Path(receipt["path"]).parent.name, receipt["manifest_sha256"]]
        base, marker = diag_inputs._manifest(folder, f"part-{i:02d}/paired", pin)
        rows = [data._loads(line) for line in diag_inputs._read(base, marker, "candidates.jsonl").splitlines()]
        need(marker["files"] == receipt["files"] and len(rows) == 128
             and [x["id"] for x in rows] == marker["inputs"]["ids"], "Wrong paired shard")
        for item in rows:
            uid, row = item["id"], item["row"]
            need(uid == row["id"] and uid not in grid and row["split"] == "train"
                 and tuple(x["tag"] for x in item["candidates"]) == refresh_metrics.TAGS,
                 "Incomplete Train grid")
            grid[uid] = item
    need(len(grid) == len({x["row"]["component"] for x in grid.values()}) == 1024, "Repeated component")
    return grid, report


def _risk(item, score):
    if score["quadrant"] == "RW":
        return "RW"
    if score["quadrant"] == "WW":
        if score["wrong_up"] and .45 <= score["confidence"] <= .90:
            return "moderate_wrong_up_WW"
        return "other_high_entropy_WW" if item["h_raw"] >= .6 else "other_WW"
    return "other"


def _pools(grid):
    positive, negative = {}, []
    eligible = {"A": set(), "B": set()}
    for uid, item in grid.items():
        options = []
        for g in item["candidates"]:
            tag = g["tag"]
            if tag == "empty" or g["stop"] != "natural" or not g["clean"]:
                continue
            greedy = tag == "greedy"
            s = g["scores"]["native" if greedy else "scale"]
            row = {"id": uid, "tag": tag, "body": g["body"], "stop": g["stop"],
                   "delta_b": s["q"], "hard_gain": s["y"], "quadrant": s["quadrant"],
                   "K": len(item["row"]["options"]), "h": item["h_raw"]}
            if not greedy and s["correct"] and min(s["q"], s["y"]) > 0:
                eligible[tag[0]].add(uid)
                empty = item["candidates"][-1]["scores"]["scale"]
                options.append(dict(row, source="success", origin=tag[0],
                                    vs_empty=s["y"] - empty["y"]))
            if (greedy or tag.startswith("B")) and max(s["q"], s["y"]) <= 0:
                negative.append(dict(row, source="negative", origin="greedy" if greedy else "B_sample",
                                     risk=_risk(item, s)))
        if options:
            # Frozen draw order breaks exact ties. Never rank different UIDs by their gain.
            positive[uid] = max(options, key=lambda x: (x["delta_b"], x["hard_gain"]))
    return positive, negative, eligible


def _priority(g):
    risk = PRIORITY.index(g["risk"])
    # Target errors first, native before sampled, then larger losses within group.
    outside = risk == 2 and not 5 <= g["K"] <= 7
    return (risk >= 3, ORIGINS.index(g["origin"]), risk, outside,
            g["hard_gain"], g["delta_b"], g["id"], g["tag"])


def _reserve(ranked, targets, locked, banned):
    """Fill unmet targets first, then redistribute unused places without replacing locks."""
    counts = Counter(g["risk"] for g in locked.values())
    for enforce in (True, False):
        for g in ranked:
            if len(locked) == 100:
                return
            uid, risk = g["id"], g["risk"]
            if uid in locked or uid in banned or (enforce and counts[risk] >= targets.get(risk, 0)):
                continue
            locked[uid] = g
            counts[risk] += 1
    need(len(locked) == 100, "Insufficient unique B2-scale negatives")


def _negative_counts(rows):
    return {source: {risk: sum(g["risk"] == risk and g["origin"] == source for g in rows)
                     for risk in PRIORITY} for source in ORIGINS}


def _select(grid, report, cfg):
    pos, neg, eligible = _pools(grid)
    for origin, uids in eligible.items():
        need(len(uids) == report["generators"][origin]["joint_positive_questions"],
             "Joint-positive eligibility changed")
    p = set(pos)
    need(len(p) >= 300, "Insufficient independent positives")
    ranked, targets = sorted(neg, key=_priority), cfg["negative_targets"]
    locked = {}
    _reserve(ranked, targets, locked, set())
    initial = dict(locked)
    shared = p & initial.keys()
    shortage = max(0, 300 - len(p - initial.keys()))
    # Reverse the same priority: release the least protected shared UIDs only.
    release = sorted(shared, key=lambda uid: _priority(initial[uid]), reverse=True)[:shortage]
    for uid in release:
        del locked[uid]
    if shortage:
        # Exactly 300 positives are now free. No replacement may take one of them.
        _reserve(ranked, targets, locked, p)
    free = p - locked.keys()
    order = sorted(free, key=lambda u: data._digest([cfg["selection_seed"], "positive", u]))
    chosen = [pos[u] for u in order[:300]]
    bad = list(locked.values())
    need(len(chosen) == 300 and len(locked) == 100 and set(release) <= set(order[:300])
         and len(initial.keys() - locked.keys()) == shortage, "Non-minimal release or quota mismatch")
    sources = {s: sum(g["origin"] == s for g in chosen) for s in eligible}
    audit = {"P_A": len(eligible["A"]), "P_B": len(eligible["B"]), "P_union": len(p),
             "P_intersection": len(eligible["A"] & eligible["B"]), "P_in_N100": len(shared),
             "free_before": len(p) - len(shared), "free_after": len(free), "shortage": shortage,
             "released": release, "final_P_in_negatives": len(p & locked.keys()),
             "refilled": sorted(locked.keys() - initial.keys()), "N100": _negative_counts(initial.values()),
             "positive_sources": sources, "positive_shares": {s: n/300 for s, n in sources.items()},
             "negative_sources": dict(Counter(g["origin"] for g in bad)),
             "negative_risks": dict(Counter(g["risk"] for g in bad)), "negative_by_source": _negative_counts(bad),
             "positive_mean_vs_empty_hard": fmean(g["vs_empty"] for g in chosen)}
    for role, group in (("positive", chosen), ("negative", bad)):
        audit[role] = {"n": len(group), "soft": fmean(g["delta_b"] for g in group),
                       "hard": fmean(g["hard_gain"] for g in group),
                       "other": sum(not train._mapika(grid[g["id"]]["row"]["source_dataset"]) for g in group),
                       "K": dict(Counter(str(g["K"]) for g in group)),
                       "mean_h": fmean(g["h"] for g in group),
                       "mean_length": fmean(grid[g["id"]]["lengths"]["original"] for g in group)}
    return chosen + bad, list(initial.values()), audit


def _anchors(root, decoder, grid, report):
    cfg, audit = decoder.cfg, report["audit"]
    old = stage_b._work(root, "train", cfg)
    pool = scale_train._pool(root, cfg, old)
    # Scale screened a contiguous prefix of this seed-42 order, including the unused tail.
    # Reconstruct it and require the exact exclusion digest from the audited diagnostic.
    excluded = {r["component"] for r in old}
    excluded.update(pool[u]["component"] for u in list(pool)[:audit["scale_input_ids"]])
    need(len(excluded) == audit["exclusions"] == 12856
         and data._digest(sorted(excluded)) == audit["excluded_sha256"]
         and all(pool.get(u) == x["row"] and x["row"]["component"] not in excluded
                 for u, x in grid.items()), "Historical Train exclusions changed")
    excluded.update(x["row"]["component"] for x in grid.values())
    ordered = sorted(pool, key=lambda u: data._digest([cfg["selection_seed"], "anchor", pool[u]["component"]]))
    anchors = []
    for uid in ordered:
        row = pool[uid]
        if row["component"] in excluded:
            continue
        if max(len(v[0]) for v in ev.encode_orders(decoder.tok, row, cfg).values()) <= cfg["max_tokens"]:
            anchors.append(row)
            if len(anchors) == 1200:
                break
    overlap = excluded.intersection(r["component"] for r in anchors)
    need(len(anchors) == 1200 and len(excluded) == 13880 and not overlap, "Insufficient fresh Train anchors")
    return anchors, {"anchors": len(anchors), "excluded_components": len(excluded), "anchor_overlap": len(overlap)}


def _targets(run, decoder, params, parent, plan, steps):
    """Score the exact scheduled prefix, including any shuffled anchor, with no draft tokens."""
    examples = {}
    for step in steps:
        for task in step:
            for ids, q, offset, _, uid in task:
                examples[uid] = (ids[:len(ids)-offset], len(q))
    need(len(examples) == 1600, "Prefix UID collision")
    items = sorted(((uid, x[0]) for uid, x in examples.items()), key=lambda x: len(x[1]))
    refs, logp0 = [], {}
    loaded = False
    for i, block in enumerate(data._chunks(items, 128)):
        part = data._Artifact(run, f"s1-reference-{i:02d}", {
            "plan": plan.sha, "parent": decoder.cfg["parent_adapter_sha256"], "prefixes": data._digest(block)})
        if not part.ref:
            if not loaded:
                train._copy(params, load_file(str(parent), device="cpu"))
                loaded = True
            records = []
            for batch in drafts.batches(block, decoder.cfg):
                uids, prefixes = zip(*batch, strict=True)
                hidden, cache = decoder.prefill(prefixes)
                logits = F.linear(hidden.float(), *decoder.projection)
                del hidden, cache
                sizes = [examples[u][1] for u in uids]
                valid = torch.arange(16, device=logits.device)[None] < torch.tensor(sizes, device=logits.device)[:, None]
                logp = logits.masked_fill(~valid, -torch.inf).log_softmax(-1)
                need(bool(logp[valid].isfinite().all()), "Nonfinite frozen reference")
                for u, k, lp, p in zip(uids, sizes, logp.tolist(), logp.exp().tolist(), strict=True):
                    records.append({"id": u, "prefix_sha256": data._digest(examples[u][0]),
                                    "logp0": lp[:k], "p0": p[:k]})
            part.publish([("reference.jsonl", data._jsonl(records))])
        for (uid, prefix), rec in zip(block, data._rows([part.file("reference.jsonl")]), strict=True):
            need(rec["id"] == uid and rec["prefix_sha256"] == data._digest(prefix)
                 and len(rec["logp0"]) == len(rec["p0"]) == examples[uid][1]
                 and abs(sum(rec["p0"]) - 1.) < 2e-5, "Reference prefix or support mismatch")
            logp0[uid] = rec["logp0"]
        refs.append(part.ref)
    need(logp0.keys() == examples.keys(), "Incomplete S1 targets")
    return logp0, refs


@torch.no_grad()
def prepare(run, root, decoder, params, parent):
    cfg = decoder.cfg
    selection = data._Artifact(run, "selection", {"diagnostic": cfg["diagnostic"], "seed": cfg["selection_seed"]})
    if not selection.ref:
        grid, report = _candidates(root, cfg)
        selected, initial, audit = _select(grid, report, cfg)
        anchors, exclusions = _anchors(root, decoder, grid, report)
        rows = anchors + [grid[g["id"]]["row"] for g in selected]
        audit.update(exclusions)
        selection.publish([("rows.jsonl", data._jsonl(rows)), ("selected.jsonl", data._jsonl(selected)),
                           ("N100.jsonl", data._jsonl(initial)), ("audit.json", ck._json_bytes(audit))])
    rows = list(data._rows([selection.file("rows.jsonl")]))
    selected = list(data._rows([selection.file("selected.jsonl")]))
    need(len(rows) == len({r["id"] for r in rows}) == len({r["component"] for r in rows}) == 1600
         and all(r["split"] == "train" for r in rows), "Invalid Train membership")
    audit = selection.json("audit.json")
    print(f'[Train] A={audit["P_A"]} B={audit["P_B"]} union={audit["P_union"]} '
          f'intersection with initial negatives={audit["P_in_N100"]} released={len(audit["released"])}')
    print("[Train] positives", audit["positive_sources"], "negatives", audit["negative_by_source"], flush=True)
    steps = repair_train._steps(rows, selected, decoder, cfg, updates=cfg["updates"])
    plan = data._Artifact(run, "plan", {"selection": selection.sha})
    schedule = [{"step": i, "ids": [x[4] for task in step for x in task], "sha256": data._digest(step)}
                for i, step in enumerate(steps, 1)]
    if not plan.ref:
        plan.publish([("schedule.json", ck._json_bytes(schedule))])
    need(plan.json("schedule.json") == schedule, "Changed scheduled views")
    logp0, refs = _targets(run, decoder, params, parent, plan, steps)
    binding = {"plan": plan.sha, "references": [r["manifest_sha256"] for r in refs]}
    print(f"[Train] {len(logp0)} frozen prefixes verified, 100 × (12+3+1)", flush=True)
    return rows, steps, logp0, {"selection": selection.ref, "audit": audit, "plan": plan.ref,
                                "reference_shards": refs, "training_id": data._digest(binding)}
