"""Fixed 256-component mechanism review after the only eligible checkpoint."""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.stats import binomtest

from . import checkpoint as ck, data, decision as d, diag_inputs, drafts, native_p_diag as native
from . import native_p_metrics as metrics, pref_pool, pref_train, refresh_metrics, train


def _held(folder, prior):
    def read(stage, ref, name):
        pin = [Path(ref["path"]).parent.name, ref["manifest_sha256"]]
        base, meta = diag_inputs._manifest(folder, stage, pin)
        return [data._loads(line) for line in diag_inputs._read(base, meta, name).splitlines()]

    cohort = read("cohort", prior["cohort"], "cohort.jsonl")
    old = [r for i, ref in enumerate(prior["shards"])
           for r in read(f"part-{i:02d}", ref, "trajectories.jsonl")]
    expected = [(r["id"], r["component"]) for r in prior["support"]["by_question"]]
    d.need(len(expected) == 256 and [(r["id"], r["component"]) for r in old] == expected
           and all(x["row"]["split"] == "train" for x in cohort)
           and sorted(expected) == sorted((x["row"]["id"], x["row"]["component"]) for x in cohort),
           "Frozen mechanism review changed")
    return cohort, old


def _force(decoder, block, old, new):
    """Match Native-P's six parallel rows. Force five old bodies and the new greedy body."""
    rows, ids = zip(*block, strict=True)
    n, ctl = len(rows), decoder.ctl
    current = [r["id"] for r in rows]
    d.need(all(data._digest(p) == old[u]["prefix_sha256"] == new[u]["prefix_sha256"]
               for p, u in zip(ids, current, strict=True)), "Wrong fixed P")
    candidates = [old[u]["candidates"][j] for j in range(5) for u in current]
    candidates += [new[u]["candidates"][0] for u in current]
    h, cache = decoder.prefill(ids)
    s1 = decoder.read(h, rows)
    h, (live, mask) = decoder.extend(cache, [ctl.opening]*n)
    ix = torch.arange(n, device=decoder.device).repeat(6)
    state = (d.select_hybrid_cache(live, ix, preserve=False), mask.index_select(0, ix))
    h = h.index_select(0, ix)
    terminal = torch.empty_like(h)
    suffixes = [tuple(g["body"]) + ctl.closing for g in candidates]
    lp = [0.] * (5*n)
    for t in range(max(map(len, suffixes))):
        tokens = [s[t] if t < len(s) else decoder.tok.pad_token_id for s in suffixes]
        # Scores at T=1 over the whole vocabulary. Original ranking excluded both control tokens.
        y = torch.tensor(tokens[:5*n], device=decoder.device)
        values = decoder.head(h[:5*n]).float().log_softmax(-1).gather(1, y[:, None])
        for i, v in enumerate(values.flatten().tolist()):
            if t < len(candidates[i]["body"]):
                lp[i] += v
        h, state = decoder.extend(state, [(v,) for v in tokens])
        done = [i for i, s in enumerate(suffixes) if t+1 == len(s)]
        if done:
            terminal[done] = h[done]
    probs = decoder.read(terminal, list(rows)*6)
    for i, u in enumerate(current):
        out = {"id": u, "s1": s1[i], "body_logp": {}}
        for j in range(i, 5*n, n):
            g = candidates[j]
            out["body_logp"][g["tag"]] = lp[j]/len(g["body"]) if g["body"] else None
        for gen, j in enumerate((i, i+5*n)):
            # Nonclosure falls back to the current READER's S1, not the generator's.
            p = probs[j] if candidates[j]["stop"] == "natural" else s1[i]
            out[f"gen{gen}"] = {"p": p, "q": drafts.brier(p, rows[i]["target_distribution"]),
                                "y": drafts.brier(p, drafts.hard(rows[i]))}
        yield out


def _cross(run, decoder, cohort, old, new, params, parent, ref):
    rows = {x["row"]["id"]: x["row"] for x in cohort}
    old_index = {r["id"]: r for r in old}
    new_index = {r["id"]: r for r in new}
    d.need(list(old_index) == list(new_index) and len(old_index) == 256, "UID mismatch in cross replay")
    readers, parts = [], []
    # New adapter is already resident. Load the parent once, after all new-reader work.
    for reader in (1, 0):
        if reader == 0:
            train._copy(params, load_file(str(parent), device="cpu"))
        outputs = []
        for i, records in enumerate(data._chunks(old, 128)):
            ids = [r["id"] for r in records]
            part = data._Artifact(run, f"reader-{reader}-{i}", {"checkpoint": ref["manifest_sha256"],
                                  "fixed": data._digest(records), "generated": data._digest([new_index[u] for u in ids])})
            if not part.ref:
                prompts = [(rows[u], train._original(decoder.tok, rows[u])[0]) for u in ids]
                results = [v for block in drafts.batches(prompts, pref_pool.limits(decoder.cfg))
                           for v in _force(decoder, block, old_index, new_index)]
                part.publish([("forced.jsonl", data._jsonl(results))])
            outputs.extend(data._rows([part.file("forced.jsonl")]))
            parts.append(part.ref)
            print(f"[cross] reader={reader} {len(outputs)}/256", flush=True)
        d.need([r["id"] for r in outputs] == list(old_index), "Misaligned fixed scores")
        readers.append(outputs)
    return readers[1], readers[0], parts


def _rank(old, prior, parent, new, margin):
    groups = {"strong": [], "draws_only": [], "greedy_negative": []}
    for r, item, base, now in zip(old, prior["support"]["by_question"], parent, new, strict=True):
        _, *four, _ = r["candidates"]
        distinct = {}
        for g in four:
            if g["clean"]:
                distinct.setdefault(tuple(g["body"]), g)
        clean = list(distinct.values())
        strong = sorted((g for g in clean if g["score"]["correct"]
                         and min(g["score"]["q"], g["score"]["y"]) >= margin),
                        key=lambda g: (-g["score"]["q"], -g["score"]["y"]))
        before = {g["tag"]: g["mean_logp"] for g in r["candidates"]}
        after = now["body_logp"]
        replay = base["body_logp"]

        def compare(key, win, rivals):
            # Any lower-value rival for the 36-question statistic. Track displacement on
            # the same original highest-likelihood rival even if the new maximum changes.
            lose = max(rivals, key=before.get)
            groups[key].append({"id": r["id"], "winner": win, "loser": lose, "rivals": rivals,
                                "before": before[win] < before[lose],
                                "replay": replay[win] < max(replay[t] for t in rivals),
                                "after": after[win] < max(after[t] for t in rivals),
                                "change": [after[win]-before[win], after[lose]-before[lose]]})

        if strong:
            best = strong[0]
            rivals = [g["tag"] for g in clean if g["score"]["q"] < best["score"]["q"]]
            if rivals:
                compare("strong", best["tag"], rivals)
        for key in ("draws_only", "greedy_negative"):
            if item[key]:
                win, lose = item[key]
                compare(key, win, [lose])

    tests = {}
    for key, expected in (("strong", (36, 31)), ("draws_only", (20, 14)), ("greedy_negative", (9, 8))):
        rows = groups[key]
        n, before = len(rows), sum(x["before"] for x in rows)
        d.need((n, before) == expected, "Frozen labels or likelihood mask changed")
        fixed = sum(r["before"] and not r["after"] for r in rows)
        worse = sum(r["after"] and not r["before"] for r in rows)
        after = sum(r["after"] for r in rows)
        tests[key] = {"n": n, "old": before, "new": after, "old_rate": before/n, "new_rate": after/n,
                      "resolved": fixed, "introduced": worse, "by_uid": rows,
                      "parent_replay_disagreements": sum(x["replay"] != x["before"] for x in rows),
                      "displacement": pref_train.displacement([r["change"] for r in rows])}
        if key != "greedy_negative":
            tests[key]["p_exact"] = (float(binomtest(fixed, fixed+worse, .5).pvalue)
                                     if fixed+worse else 1.)
    # Holm family of two two-sided exact paired tests. Greedy-negative stays descriptive.
    running = 0.
    for i, t in enumerate(sorted((tests["strong"], tests["draws_only"]), key=lambda x: x["p_exact"])):
        running = max(running, min(1., (2-i)*t["p_exact"]))
        t["p_holm"] = running
        t["significant_drop"] = running < .05 and t["new"] < t["old"]
    return tests


def _paired(old, new, parent, current, cfg):
    n = len(old)
    weights = np.random.default_rng(cfg["mechanism_seed"]).multinomial(
        n, np.full(n, 1/n), size=cfg["decision"]["bootstrap"]) / n
    results = {}
    for k in metrics.TARGETS:
        def loss(grid, i):
            return np.array([r["s1_loss"][k]-r["candidates"][i]["score"][k] for r in grid])

        g0, g1, e0, e1 = loss(old, 0), loss(new, 0), loss(old, -1), loss(new, -1)
        s0 = np.array([r["s1_loss"][k] for r in old])
        s1 = np.array([r["s1_loss"][k] for r in new])
        a, b, c, f = [np.array([r[f"gen{gen}"][k] for r in reader])
                      for gen in (0, 1) for reader in (parent, current)]
        values = {"G_greedy": g0-g1, "G_empty": e0-g1, "G_own_empty": e1-g1, "empty_recovery": e0-e1,
                  "G_fixed": s0-g1, "G_self": s1-g1, "B_00": a, "B_01": b, "B_10": c, "B_11": f,
                  "G_generation": a-c, "G_reader": a-b, "G_joint": a-f, "interaction": b+c-a-f,
                  "G_generation_new_reader": b-f, "G_reader_new_generator": c-f}
        if k == "y":
            values["GapClosure"] = (g0-g1)/cfg["gap_denominator"]
        results[k] = {name: refresh_metrics._estimate(v, weights) for name, v in values.items()}
        results[k]["max_abs_replay_loss_error"] = {"parent": float(np.max(abs(g0-a))),
                                                   "new": float(np.max(abs(g1-f)))}
    return results


def review(run, folder, prior, decoder, params, parent, ref):
    cfg = decoder.cfg
    cohort, old = _held(folder, prior)
    plan = data._Artifact(run, "review", {"cohort": prior["cohort"]["manifest_sha256"],
                          "checkpoint": ref["manifest_sha256"]})
    if not plan.ref:
        plan.publish([("ids.json", ck._json_bytes([r["id"] for r in old]))])
    new, shards = native._collect(plan.base, plan, cohort, decoder)
    parent_grid, current, parts = _cross(plan.base, decoder, cohort, old, new, params, parent, ref)
    ranking = _rank(old, prior, parent_grid, current, cfg["decision"]["pair_win_margin"])
    diagnostic = metrics.summarize(new, cfg)
    post_checks = diagnostic.pop("decision")
    return {"scope": "256 previously analyzed Train components, never trained. No selection.",
            "definition": "B_ij = generator i, reader j. G_generation and G_reader hold the other factor at 0. "
                          "G_joint includes interaction. G_empty uses parent empty, G_own_empty uses new empty.",
            "intervals": "2000 paired component draws, fixed trajectories. GapClosure uses a fixed denominator.",
            "ranking_mask": "Original bodies only, T=1. Strong compares against any frozen lower-q rival.",
            "generation": shards, "cross_replay": parts, "new_native": diagnostic,
            "thin_oracle_checks": post_checks["checks"]["A2"], "ranking": ranking,
            "paired": _paired(old, new, parent_grid, current, cfg)}
