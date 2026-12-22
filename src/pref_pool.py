"""Train-only native screening. No teacher prompts, fitted gates or suffix replay."""

import math
from collections import Counter
from pathlib import Path

import torch

from . import checkpoint as ck, data, decision as d, diag_inputs, drafts, evaluate as ev
from . import native_p_diag as native, native_p_metrics as metrics, refresh_diag, refresh_metrics
from . import scale_train, stage_b, train


def pinned_native(root, cfg):
    folder, meta = diag_inputs._manifest(root, "w1_06b_native_p_diag", cfg["native_pin"])
    raw = diag_inputs._read(folder, meta, native.REPORT)
    report = data._loads(raw)
    checks = report["decision"]["checks"]["A1"]
    d.need(data._sha(raw) == cfg["native_report_sha256"] and folder.name == report["run_id"]
           and report["adapter_sha256"] == cfg["parent_adapter_sha256"]
           and report["decision"]["branch"] == "A1" and len(checks) == 13 and all(checks.values())
           and all(cfg[k] == v for k, v in report["config"].items()), "Native-P evidence changed")
    return folder, report


def _population(root, decoder, native_report):
    # Reconstruct the frozen exclusion chain from Train files, without reopening old dev results.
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

    held = native_report["support"]["by_question"]
    reserved = {r["component"] for r in held}
    d.need(native_report["audit"]["excluded_sha256"] == data._digest(sorted(excluded))
           and len(held) == len(reserved) == 256 and excluded.isdisjoint(reserved)
           and all(pool[r["id"]]["component"] == r["component"] for r in held), "Native-P isolation failed")
    excluded.update(reserved)
    d.need(len(excluded) == 15336, "Wrong exposure count")
    ranked = sorted(pool.values(), key=lambda r: data._digest([cfg["mining_seed"], r["component"]]))
    picks, skipped = [], 0
    for row in ranked:
        if row["component"] in excluded:
            continue
        lengths = {k: len(v[0]) for k, v in ev.encode_orders(decoder.tok, row, cfg).items()}
        if max(lengths.values()) > cfg["max_tokens"]:
            skipped += 1
            continue
        picks.append({"row": row, "lengths": lengths})
        if len(picks) == cfg["mining_counts"][-1] + cfg["anchors"]:
            break
    chosen = {x["row"]["component"] for x in picks}
    d.need(len(chosen) == 3776 and chosen.isdisjoint(excluded), "Train reservoir exhausted or contaminated")
    return picks, {"excluded": len(excluded), "excluded_sha256": data._digest(sorted(excluded)),
                   "overlap": len(chosen & excluded), "overlength": skipped, "reserved": len(picks),
                   "prior": [12856, 1024, 1200, 256]}


def limits(cfg):
    n = len(metrics.TAGS)
    return {**cfg, "decode_batch": cfg["decode_batch"] // n, "decode_tokens": cfg["decode_tokens"] // n}


def _mine(decoder, items, seed):
    rows, ids = zip(*items, strict=True)
    h, cache = decoder.prefill(ids)
    s1 = decoder.read(h, rows)
    opened, (live, mask) = decoder.extend(cache, [decoder.ctl.opening] * len(rows))
    ix = torch.arange(len(rows), device=decoder.device).repeat(len(metrics.TAGS))
    state = (d.select_hybrid_cache(live, ix, preserve=False), mask.index_select(0, ix))
    rng = torch.Generator(device=decoder.device).manual_seed(seed)
    traces = native._decode(decoder, rows, opened.index_select(0, ix), state, rng)
    for i, row in enumerate(rows):
        candidates = traces[i::len(rows)]
        for g in candidates:
            g["score"] = refresh_metrics._score(row, s1[i], g["p_closed"], g["stop"] in ("natural", "empty"))
        yield {"id": row["id"], "component": row["component"], "s1": s1[i], "candidates": candidates,
               "prefix_sha256": data._digest(ids[i]), "batch_seed": seed}


def _eligible(record, margin):
    greedy, *draws, _ = record["candidates"]

    def negative(g):
        return g["clean"] and max(g["score"]["q"], g["score"]["y"]) <= 0

    good = [g for g in draws if g["clean"] and g["score"]["correct"]
            and min(g["score"]["q"], g["score"]["y"]) >= margin]
    if good:
        # Same strict two channels as Native-P. Prefer deployment failures on overlap.
        bad = sorted((g for g in [greedy, *draws] if negative(g)),
                     key=lambda g: (g["tag"] != "greedy", g["score"]["q"], g["score"]["y"]))
        for win in sorted(good, key=lambda g: (-g["score"]["q"], -g["score"]["y"])):
            for lose in bad:
                if win["body"] != lose["body"]:
                    return "pair", [win, lose]
        return None
    s = greedy["score"]
    if negative(greedy) and s["quadrant"] == "WW":
        if s["wrong_up"] and .45 <= s["confidence"] <= .9:
            return "moderate_wrong_up_WW", [greedy]
        p = record["s1"]
        if -sum(v * math.log(max(v, 1e-45)) for v in p) / math.log(len(p)) >= .6:
            return "high_entropy_WW", [greedy]
    return None


def _screen(run, plan, picks, decoder):
    cfg = decoder.cfg
    pairs, guards, shards, rounds = [], [], [], []
    start = 0
    for stop in cfg["mining_counts"]:
        # Sort only within each predeclared tranche. An extension cannot change an earlier batch.
        ordered = sorted(picks[start:stop], key=lambda x: x["lengths"]["original"])
        for part in data._chunks(ordered, cfg["part_size"]):
            i = len(shards)
            seed = cfg["mining_seed"] + 1000*i
            rows = [x["row"] for x in part]
            artifact = data._Artifact(run, f"screen-{i:02d}", {"reservoir": plan.sha, "seed": seed,
                                       "ids": [r["id"] for r in rows]})
            if not artifact.ref:
                prompts = [(r, train._original(decoder.tok, r)[0]) for r in rows]
                records = [g for j, block in enumerate(drafts.batches(prompts, limits(cfg)))
                           for g in _mine(decoder, block, seed+j)]
                artifact.publish([("candidates.jsonl", data._jsonl(records))])
            for row, rec in zip(rows, data._rows([artifact.file("candidates.jsonl")]), strict=True):
                d.need(row["id"] == rec["id"] and row["component"] == rec["component"]
                       and tuple(g["tag"] for g in rec["candidates"]) == metrics.TAGS, "Corrupt screen")
                eligible = _eligible(rec, cfg["decision"]["pair_win_margin"])
                if eligible:
                    role, drafts_ = eligible
                    target = pairs if role == "pair" else guards
                    target.append({"row": row, "role": role, "drafts": drafts_,
                                   "prefix_sha256": rec["prefix_sha256"]})
            shards.append(artifact.ref)
            print(f"[screen] {128*len(shards)}/{stop} pairs={len(pairs)} WW={len(guards)}", flush=True)
        rounds.append({"screened": stop, "pairs": len(pairs), "guards": len(guards)})
        if len(pairs) >= cfg["pairs"] and len(guards) >= cfg["guards"]:
            break
        start = stop
    audit = {"rounds": rounds, "shards": shards, "whole_suffix_replay": False}
    return pairs, guards, audit


def prepare(run, root, decoder, prior):
    cfg = decoder.cfg
    reservoir = data._Artifact(run, "population", {"experiment": run.name})
    if not reservoir.ref:
        picks, audit = _population(root, decoder, prior)
        reservoir.publish([("rows.jsonl", data._jsonl(picks)), ("audit.json", ck._json_bytes(audit))])
    picks = list(data._rows([reservoir.file("rows.jsonl")]))
    audit = reservoir.json("audit.json")
    d.need(audit["excluded"] == 15336 and audit["overlap"] == 0
           and len(picks) == len({x["row"]["component"] for x in picks}) == 3776
           and all(x["row"]["split"] == "train" and set(x["lengths"]) == {"original", "canonical", "shuffled"}
                   and max(x["lengths"].values()) <= 2048 for x in picks), "Invalid Train reservoir")
    pairs, guards, screen = _screen(run, reservoir, picks, decoder)
    selection = data._Artifact(run, "selection", {"population": reservoir.sha,
                               "shards": [x["manifest_sha256"] for x in screen["shards"]]})
    if not selection.ref:
        def key(item):
            return data._digest([cfg["plan_seed"], item["row"]["component"]])

        pairs = sorted(pairs, key=key)[:128]
        guards = sorted(guards, key=lambda x: (x["role"] != "moderate_wrong_up_WW", key(x)))[:64]
        anchors = [{"row": x["row"], "role": "anchor", "drafts": []} for x in picks[3072:]]
        selected = anchors + pairs + sorted(guards, key=key)
        audit.update(screen, population=reservoir.ref, roles=dict(Counter(x["role"] for x in selected)),
                     rejected=dict(Counter(x["drafts"][1]["tag"] for x in pairs)),
                     enough=len(pairs) == 128 and len(guards) == 64)
        selection.publish([("rows.jsonl", data._jsonl(selected)), ("audit.json", ck._json_bytes(audit))])
    audit = selection.json("audit.json")
    d.need(audit["enough"], f"STOP: insufficient strict support at 3072, see {selection.base}")
    selected = list(data._rows([selection.file("rows.jsonl")]))
    ids = {x["row"]["component"] for x in selected}
    d.need(len(selected) == len(ids) == len({x["row"]["id"] for x in selected}) == 896
           and ids.isdisjoint(r["component"] for r in prior["support"]["by_question"])
           and [len(x["drafts"]) for x in selected] == [0]*704 + [2]*128 + [1]*64,
           "Expected 896 distinct fresh components")
    return selected, {"audit": audit, "artifact": selection.ref}
