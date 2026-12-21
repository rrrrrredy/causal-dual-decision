"""Nested Train-only extension of the W1-06B selection. All work runs in Colab."""

import re
from collections import Counter
from itertools import islice
from statistics import fmean

import torch
from safetensors.torch import load_file

from . import checkpoint as ck, data, decision as d, diag_inputs, drafts, evaluate as ev
from . import repair_train as repair, stage_b, train


def _original(root, cfg, rows):
    store = root / "w1_06b" / cfg["old_experiment"]
    base, meta = diag_inputs._manifest(store, "selection", cfg["old_selection"])
    records = diag_inputs._read(base, meta, "selected.jsonl")
    old = [data._loads(line) for line in records.splitlines()]
    index = {r["id"]: r["component"] for r in rows}
    ids = {g["id"] for g in old}
    d.need(len(index) == 4000 and ids <= index.keys()
           and len(old) == len(ids) == len({index[i] for i in ids}) == 1000
           and Counter(g["source"] for g in old) == {"success": 750, "B0_greedy": 200,
                                                      "old_B0_rescored": 50},
           "Expected original 3,000 anchors and 750/250 dual rows")
    return old


def _pool(root, cfg, old):
    # The manifest spans five splits. Never call verify_manifest on the whole pool.
    base, meta = diag_inputs._manifest(root / "data_w1" / "w1_02", "clean-pool", cfg["pool"])
    index = {}
    for name in sorted(meta["files"]):
        if re.fullmatch(r"train-[0-9]{6}\.jsonl", name):
            for line in diag_inputs._read(base, meta, name).splitlines():
                row = data._loads(line)
                d.need(row["split"] == "train" and row["component"] and row["id"] not in index,
                       "Invalid clean Train member")
                index[row["id"]] = row
    d.need(len(index) == 53122 and all(index.get(r["id"]) == r for r in old),
           "Train manifest does not contain the exact original work set")
    seen = {r["component"] for r in old}
    fresh = {}
    for uid in sorted(index, key=lambda i: data._digest([cfg["seed"], "scale", i])):
        row = index[uid]
        if row["component"] not in seen:
            seen.add(row["component"])
            fresh[uid] = row
    return fresh


def _screen(run, index, tok, cfg, refs):
    for i, ids in enumerate(data._chunks(index, cfg["shard_size"])):
        part = data._Artifact(run, f"screen-{i:03d}", {"pool": cfg["pool"], "ids": ids})
        if not part.ref:
            sizes = {}
            for uid in ids:
                views = ev.encode_orders(tok, index[uid], cfg)
                if max(len(v[0]) for v in views.values()) <= cfg["max_tokens"]:
                    sizes[uid] = len(views["original"][0])
            part.publish([("lengths.json", ck._json_bytes(sizes))])
        refs.append(part.sha)
        sizes = part.json("lengths.json")
        for uid in ids:  # Preserve seeded order even though JSON keys are sorted.
            if uid in sizes:
                yield uid, sizes[uid]


def _propose(run, index, decoder, cfg, refs):
    """Fixed A2 prefixes and scores, bare teacher only inside Decoder.sample."""
    stream = _screen(run, index, decoder.tok, cfg, refs["screen"])
    traces, winners = [], []
    while len(winners) < 1650:
        # Extra full shards only if hard-correct natural successes are scarce.
        target = 8800 if not traces else 800
        group = list(islice(stream, target))
        d.need(len(group) == target, "Independent Train candidates exhausted")
        for shard in data._chunks(sorted(group, key=lambda pair: pair[1]), cfg["shard_size"]):
            i = len(refs["A2"])
            ids = [uid for uid, _ in shard]
            part = data._Artifact(run, f"proposals-{i:03d}", {"A2": cfg["adapter_sha256"], "ids": ids})
            if not part.ref:
                items = [(index[u], train._original(decoder.tok, index[u])[0]) for u in ids]
                records = []
                for j, block in enumerate(drafts.batches(items, cfg)):
                    records.extend(decoder.sample(block, cfg["seed"] + i * 10000 + j * 10))
                eligible = [g for g in drafts._ranked(records) if g["correct"]]
                part.publish([("traces.jsonl", data._jsonl(records)),
                              ("eligible.json", ck._json_bytes(eligible))])
            refs["A2"].append(part.sha)
            records = list(data._rows([part.file("traces.jsonl")]))
            d.need([t["id"] for t in records] == ids, "Changed A2 shard")
            traces.extend(records)
            winners.extend(part.json("eligible.json"))
            print(f"[A2] {len(traces)} screened | {len(winners)} qualified", flush=True)

    ranked = sorted(winners, key=lambda g: (-g["delta_b"], g["id"]))
    chosen = {}
    for quota, match in ((412, lambda g: g["stratum"] == "medium"),
                         (1100, lambda g: not g["mapika"]), (1650, lambda g: True)):
        need = quota - sum(match(g) for g in chosen.values())
        for g in ranked:
            if need <= 0 or len(chosen) == 1650:
                break
            if g["id"] not in chosen and match(g):
                chosen[g["id"]] = dict(g, source="success")
                need -= 1
    pos = list(chosen.values())
    d.need(len(pos) == 1650 and all(g["correct"] and g["eligible"] and g["delta_b"] > 0
                                   and repair._clean(g, decoder) for g in pos), "Invalid A2 success")
    trials = [g for t in traces for g in t["trials"]]
    generated = sum(bool(t["trials"]) for t in traces)
    report = {"screened": len(traces), "prompts": generated,
              "fixed_draws": drafts._raw([g for g in trials if g["attempt"] < cfg["attempts"]]),
              "all_draws": drafts._raw(trials), "qualified_ids": len(winners),
              "pass_per_prompt": len(winners) / generated, "selected": len(pos),
              "medium": sum(g["stratum"] == "medium" for g in pos),
              "other": sum(not g["mapika"] for g in pos)}
    # Unselected hard cases first, then the remaining Train candidates. No routing feature.
    remaining = sorted((t for t in traces if t["id"] not in chosen),
                       key=lambda t: (t.get("stratum") != "hard",
                                      -(t["brier"] + .25*t["entropy"] + .08*(not t["mapika"])), t["id"]))
    return pos, [t["id"] for t in remaining], report


def _negatives(run, index, ranked, decoder, cfg, refs):
    """Frozen B0 deploy-time trajectory supplies both raw distributions."""
    eligible, total, natural, clean = [], 0, 0, 0
    for group in data._chunks(ranked, cfg["negative_prompts"]):
        items = [(index[u], train._original(decoder.tok, index[u])[0]) for u in group]
        items.sort(key=lambda pair: len(pair[1]))
        for shard in data._chunks(items, cfg["shard_size"]):
            i = len(refs["B0"])
            ids = [r["id"] for r, _ in shard]
            part = data._Artifact(run, f"negative-{i:03d}", {"B0": cfg["b_adapter_sha256"], "ids": ids})
            if not part.ref:
                pairs = [p for block in drafts.batches(shard, cfg) for p in decoder.trajectory(block, None)]
                d.need([p["id"] for p in pairs] == ids, "Changed B0 shard")
                scored = [repair._negative(p, index[p["id"]], "B0_greedy", cfg)
                          for p in pairs if repair._clean(p, decoder)]
                summary = {"natural": sum(p["stop"] == "natural" for p in pairs), "clean": len(scored),
                           "eligible": [g for g in scored if g["delta_b"] <= 0]}
                part.publish([("pairs.jsonl", data._jsonl(pairs)), ("filter.json", ck._json_bytes(summary))])
            refs["B0"].append(part.sha)
            summary = part.json("filter.json")
            eligible.extend(summary["eligible"])
            total += len(ids)
            natural += summary["natural"]
            clean += summary["clean"]
            print(f"[B0] {total} generated | {len(eligible)} qualified", flush=True)
        if len(eligible) >= 550:
            break
    neg = sorted(eligible, key=repair._priority)[:550]
    d.need(len(neg) == 550, "Insufficient independent B0 negatives")
    return neg, {"prompts": total, "natural": natural, "clean": clean, "qualified_ids": len(eligible),
                 "pass_per_prompt": len(eligible)/total, "selected": len(neg),
                 "WW": sum(g["WW"] for g in neg), "high_wrong": sum(g["high_wrong"] for g in neg),
                 "mean_delta_b": fmean(g["delta_b"] for g in neg)}


@torch.no_grad()
def prepare(run, root, decoder, params, a2, b0):
    cfg = decoder.cfg
    old = stage_b._work(root, "train", cfg)
    original = _original(root, cfg, old)
    art = data._Artifact(run, "extension", {"experiment": run.name, "parent": cfg["old_selection"]})
    if not art.ref:
        index = _pool(root, cfg, old)
        refs = {"screen": [], "A2": [], "B0": []}
        train._copy(params, load_file(str(a2)))
        pos, ranked, success = _propose(run, index, decoder, cfg, refs)
        train._copy(params, load_file(str(b0)))
        neg, negative = _negatives(run, index, ranked, decoder, cfg, refs)
        chosen = {g["id"] for g in pos + neg}
        available = set(ranked) - chosen
        # Seeded Train order, never the A2 or B0 score order, for the 6,600 anchors.
        anchors = list(islice((u for u in index if u in available), 6600))
        extra = [index[u] for u in anchors + [g["id"] for g in pos + neg]]
        summary = {"shards": refs, "bare_A2": success, "B0_greedy": negative,
                   "old": [3000, 750, 250], "added": [6600, 1650, 550], "total": [9600, 2400, 800]}
        art.publish([("extra.jsonl", data._jsonl(extra)), ("dual.jsonl", data._jsonl(pos + neg)),
                     ("mining.json", ck._json_bytes(summary))])

    extra = list(data._rows([art.file("extra.jsonl")]))
    dual = list(data._rows([art.file("dual.jsonl")]))
    rows = old + extra
    ids = {r["id"] for r in extra}
    components = {r["component"] for r in extra}
    d.need(len(rows) == len({r["id"] for r in rows}) == 12800
           and len(components) == len(ids) == 8800 and components.isdisjoint(r["component"] for r in old)
           and all(r["split"] == "train" for r in rows)
           and all(g["id"] in ids and repair._clean(g, decoder) for g in dual)
           and Counter(g["source"] for g in dual) == {"success": 1650, "B0_greedy": 550},
           "Train extension failed UID, component or role checks")
    selected = original + dual
    steps = repair._steps(rows, selected, decoder, cfg, updates=cfg["updates"])
    plan = data._Artifact(run, "plan", {"extension": art.sha, "train": cfg["train_sha256"]})
    schedule = [{"step": i, "ids": [v[4] for task in step for v in task],
                 "encoded_sha256": data._digest(step)} for i, step in enumerate(steps, 1)]
    if not plan.ref:
        plan.publish([("schedule.json", ck._json_bytes(schedule))])
    d.need(plan.json("schedule.json") == schedule, "Training schedule or encoded tokens changed")
    mining = art.json("mining.json")
    for source in ("bare_A2", "B0_greedy"):
        s = mining[source]
        print(f'[{source}] eligible {s["qualified_ids"]}/{s["prompts"]} '
              f'({s["pass_per_prompt"]:.2%}), selected {s["selected"]}', flush=True)
    print(f"[Train] 12,800 unique | 3,200 dual components | 800 x (12+3+1) | {plan.sha[:12]}", flush=True)
    return rows, steps, {"extension": art.ref, "mining": mining, "plan": plan.ref}
