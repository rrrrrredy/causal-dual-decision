"""W1-05. Freeze two temperatures, then the S1-only router, then unseal Stage B Holdout."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from safetensors.torch import load_file

from . import checkpoint as ck, data, decision as d, drafts, evaluate as ev, objectives, stage_b, train

BUDGETS = (0, 10, 20, 30, 50, 100)
GATES = ("raw_entropy", "calibrated_entropy", "margin", "predicted_gain")
FEATURES = ("raw_entropy", "calibrated_entropy", "raw_gap", "calibrated_gap",
            "raw_top", "calibrated_top", "k", "log_prompt_tokens")
GROUPS = ("all", "Mapika", "other")


def _freeze(root, name, payload):
    """A fixed locator, independent of content: a changed protocol cannot reopen this run."""
    stage = data._Artifact(root, name, {"week": 1, "evaluation": 5})
    if not stage.ref:
        stage.publish([(name + ".json", ck._json_bytes(payload))])
    d.need(stage.json(name + ".json") == payload, f"Already frozen with different inputs: {name}")
    return stage


def _stage_b(root, cfg):
    exp = root / "w1_04" / cfg["b_experiment"]
    marker = exp / "B" / cfg["b_run"] / ck.MANIFEST
    ref = ck.verify_manifest(marker, cfg["b_manifest_sha256"])
    meta = data._loads(marker.read_bytes())
    d.need(meta["arm"] == "B" and meta["step"] == 250 and meta["experiment"] == exp.name
           and ref["files"]["adapter.safetensors"] == cfg["b_adapter_sha256"],
           "Expected frozen B step 250")
    # Verify the receipt without parsing its Dev results.
    report = exp / "report" / cfg["b_report"] / "w1_04_report.json"
    d.need(ck.sha256_file(report) == cfg["b_report_sha256"], "W1-04 SHA mismatch")
    return train._adapter_path(ref)


def _index(root, cfg, split):
    """Only decode the requested W1-02 receipt member. Never traverse the clean pool."""
    raw = (root / "data_w1" / "w1_02_report.json").read_bytes()
    d.need(data._sha(raw) == cfg["work_report_sha256"], "Wrong W1-02 report")
    # W1-02 uses compact, sorted JSON. Its work object is the last top-level member.
    def member(section):
        _, found, tail = raw.rpartition(f'"{section}":{{'.encode())
        d.need(bool(found), f"Missing {section} receipt")
        key = f'"{split}":'.encode()
        value = tail[tail.index(key) + len(key):].decode("utf-8")
        return json.JSONDecoder().raw_decode(value)[0]

    work = member("work")
    refs = member("baseline_s1")["prediction_shards"] if split == "holdout" else []
    return work, refs


def _work(root, cfg, split, seen, seal=None):
    size = {"calibration": 512, "routing": 512, "holdout": 1024}[split]
    if split == "holdout":
        d.need(seal is not None and seal.json("lock.json")["policy"]["primary"] == cfg["primary"],
               "Cannot access Holdout before lock")
    work, base = _index(root, cfg, split)
    store = root / "data_w1" / "w1_02"

    def verified(ref, stage, name):
        marker = Path(ref["path"])
        d.need(marker.resolve().parent.parent == store / stage and set(ref["files"]) == {name}
               and ck.verify_manifest(marker, ref["manifest_sha256"]) == ref, f"Wrong {stage} manifest")
        return (marker.parent / name).read_bytes()

    plan = data._loads(verified(work["plan"], f"plan-{split}", "selection.json"))
    rows, digest = [], hashlib.sha256()
    for i, (spec, ref) in enumerate(zip(plan["shards"], work["shards"], strict=True)):
        blob = verified(ref, f"work-{split}", "rows.jsonl")
        part = [data._loads(line) for line in blob.splitlines()]
        d.need(len(part) == 128 and spec["index"] == i and data._sha(blob) == spec["input_sha256"]
               and [r["id"] for r in part] == spec["ids"], f"Wrong {split} shard {i}")
        digest.update(blob)
        rows.extend(part)
    ordered = [r["id"] for r in rows]
    ids, clusters = set(ordered), {r["component"] for r in rows}
    d.need(plan["split"] == split and len(rows) == len(ids) == size
           and all(r["split"] == split for r in rows)
           and digest.hexdigest() == work["rows_sha256"] == plan["rows_sha256"]
           and data._digest(ordered) == work["ordered_ids_sha256"] == plan["ordered_ids_sha256"]
           and ids.isdisjoint(seen[0]) and clusters.isdisjoint(seen[1]), f"{split} mismatch or overlap")
    seen[0].update(ids)
    seen[1].update(clusters)
    predictions = []
    if split == "holdout":
        for chunk, ref in zip(data._chunks(rows, 128), base, strict=True):
            frozen = data._loads(verified(ref, "pred-holdout", "predictions.json"))
            data._check_predictions(chunk, frozen)
            for row, pred in zip(chunk, frozen, strict=True):
                pred.update(source_dataset=row["source_dataset"], eligibility=train._eligibility(row))
            predictions.extend(frozen)
    print(f"[W1-05] verified {split} n={size} | {digest.hexdigest()[:12]}", flush=True)
    return rows, predictions


class _Decoder(drafts.Decoder):
    """The 64-token greedy pass owns the live cache. Only forced endings fork it."""

    watches = None

    def extend(self, state, suffixes):
        h, updated = super().extend(state, suffixes)
        if self.watches is not None:
            rows, prefix_width, cuts = self.watches
            used = updated[1].shape[1] - prefix_width
            budget = used + len(self.ctl.closing)
            if budget in (16, 32):
                branch = (d.clone_hybrid_cache(updated[0]), updated[1])
                for token in self.ctl.closing:
                    end, branch = super().extend(branch, [(token,)] * len(rows))
                cuts[budget] = self.read(end, rows)
        return h, updated

    def trajectory(self, block, policy):
        rows, prompts = zip(*block, strict=True)
        h, state = self.prefill(prompts)
        records = [{"id": row["id"], "s1": p, "prompt_len": len(seq)}
                   for row, seq, p in zip(rows, prompts, self.read(h, rows), strict=True)]
        cuts = {}
        if policy:
            # Record per-request decisions before generating anything. Full counterfactuals follow.
            for rec in records:
                scores = _scores(rec["s1"], rec["prompt_len"], policy)
                rec["scores"] = scores
                rec["upgrades"] = {gate: [pct for pct in BUDGETS if
                                    _route(scores, rec["id"], policy, gate, pct)] for gate in GATES}
        h, state = self.extend(state, [self.ctl.opening] * len(rows))
        if policy:
            branch = (d.clone_hybrid_cache(state[0]), state[1])
            for token in self.ctl.closing:
                end, branch = self.extend(branch, [(token,)] * len(rows))
            for rec, empty in zip(records, self.read(end, rows), strict=True):
                rec["empty"] = empty
            del branch
            self.watches = rows, max(map(len, prompts)), cuts
        try:
            generated = self.generate(h, state, rows)
        finally:
            self.watches = None
        overhead = len(self.ctl.opening) + len(self.ctl.closing)
        for i, (rec, draft) in enumerate(zip(records, generated, strict=True)):
            rec.update(draft)
            total = len(rec["body"]) + overhead
            rec["tokens"] = total
            d.need(total <= 64 and "p_closed" in rec, "Missing or over-budget close")
            if policy:
                rec["cuts"] = {}
                for cap in (16, 32):
                    # At the last legal position the original greedy end still counts as natural.
                    fits = total <= cap
                    rec["cuts"][str(cap)] = {
                        "tokens": min(cap, total), "stop": rec["stop"] if fits else "limit",
                        "p_closed": rec["p_closed"] if fits else cuts[cap][i],
                    }
        return records


def _paired(root, split, rows, decoder, parent, policy=None):
    d.need((split == "holdout") == bool(policy), "Holdout needs a frozen gate")
    items = [(r, train._original(decoder.tok, r)[0]) for r in rows]
    items.sort(key=lambda x: len(x[1]))
    records, refs = {}, []
    for i, part in enumerate(data._chunks(items, 128)):
        ids = [r["id"] for r, _ in part]
        artifact = data._Artifact(root, f"{split}/paired-{i:02d}", {"parent": parent, "ids": ids})
        if not artifact.ref:
            output = []
            for block in drafts.batches(part, decoder.cfg):
                output.extend(decoder.trajectory(block, policy))
            artifact.publish([("pairs.jsonl", data._jsonl(output))])
        output = list(data._rows([artifact.file("pairs.jsonl")]))
        d.need([p["id"] for p in output] == ids, "Paired ID mismatch")
        records.update((p["id"], p) for p in output)
        refs.append(artifact.ref)
        print(f"[{split}] paired {len(records)}/{len(rows)}", flush=True)
    return [records[r["id"]] for r in rows], refs


def _fit_t(rows, records):
    def fit(key, natural):
        cases = [{"label": r["label"], "views": {"original": {"probs": p[key]}}}
                 for r, p in zip(rows, records, strict=True) if not natural or p["stop"] == "natural"]
        return objectives.fit_temperature(cases), len(cases)
    t1, n1 = fit("s1", False)
    t2, n2 = fit("p_closed", True)
    return {"T1": t1, "T2": t2, "n1": n1, "n2": n2, "loss": "original hard NLL"}


def _scale(p, temperature):
    weights = [max(x, 1e-45) ** (1. / temperature) for x in p]
    total = math.fsum(weights)
    return [x / total for x in weights]


def _pair(rec, temps, cap=64):
    p1 = _scale(rec["s1"], temps["T1"]) if temps else rec["s1"]
    end = rec if cap == 64 else rec["cuts"][str(cap)]
    closed = _scale(end["p_closed"], temps["T2"]) if temps else end["p_closed"]
    return p1, closed if end["stop"] == "natural" else p1, closed


def _features(raw, length, t1):
    def values(p):
        first, second = sorted(p, reverse=True)[:2]
        h = -sum(x * math.log(max(x, 1e-45)) for x in p) / math.log(len(p))
        return h, first - second, first
    h, gap, top = values(raw)
    ht, gt, tt = values(_scale(raw, t1))
    return [h, ht, gap, gt, top, tt, len(raw), math.log(length)]


def _scores(raw, length, policy):
    # This is the only deployable score path. Neither labels nor later tokens are arguments.
    x = _features(raw, length, policy["temps"]["T1"])
    ridge = policy["ridge"]
    gain = ridge["intercept"] + sum((v - mu) / sd * w for v, mu, sd, w in
                                   zip(x, ridge["mean"], ridge["scale"], ridge["coef"], strict=True))
    return dict(zip(GATES, (x[0], x[1], -x[2], gain), strict=True))


def _tie(uid):
    return hashlib.sha256(str(uid).encode("utf-8")).hexdigest()


def _route(scores, uid, policy, gate, pct):
    if pct in (0, 100):
        return pct == 100
    cutoff, tie = policy["thresholds"][gate][str(pct)]
    return scores[gate] > cutoff or (scores[gate] == cutoff and _tie(uid) <= tie)


def _fit_policy(rows, pairs, temps, cfg):
    x = np.asarray([_features(p["s1"], p["prompt_len"], temps["T1"]) for p in pairs])
    y = []
    for row, rec in zip(rows, pairs, strict=True):
        p, q, _ = _pair(rec, temps)
        label = drafts.hard(row)
        y.append(drafts.brier(p, label) - drafts.brier(q, label))
    mu, sd, intercept = x.mean(0), x.std(0), fmean(y)
    sd[sd < 1e-12] = 1.
    z = (x - mu) / sd
    coef = np.linalg.solve(z.T @ z + cfg["ridge_alpha"] * np.eye(z.shape[1]),
                           z.T @ (np.asarray(y) - intercept))
    d.need(bool(np.isfinite(coef).all()), "Nonfinite gain fit")
    policy = {"primary": cfg["primary"], "temps": temps, "ridge": {
        "features": list(FEATURES), "intercept": intercept, "mean": mu.tolist(),
        "scale": sd.tolist(), "coef": coef.tolist(), "penalty": cfg["ridge_alpha"],
    }, "thresholds": {}}
    scores = [_scores(p["s1"], p["prompt_len"], policy) for p in pairs]
    for name in GATES:
        order = sorted(range(len(rows)), key=lambda i: (-scores[i][name], _tie(pairs[i]["id"])))
        policy["thresholds"][name] = {}
        for pct in BUDGETS[1:-1]:
            k = pct * len(rows) // 100
            last = order[k - 1]
            policy["thresholds"][name][str(pct)] = [scores[last][name], _tie(pairs[last]["id"])]
            d.need(sum(_route(s, p["id"], policy, name, pct) for s, p in zip(scores, pairs, strict=True)) == k,
                   "Routing threshold tie mismatch")
    return policy


def _three_views(root, rows, decoder, params, base, a2_file, b_file, lock):
    """Use the W1-02 128-row ordering and prediction code for the S1 control experiment."""
    sides = {"Base": base, "A2": [], "B": []}
    refs = []
    for name, path in (("A2", a2_file), ("B", b_file)):
        train._copy(params, load_file(str(path)))
        for i, part in enumerate(data._chunks(rows, 128)):
            stage = data._Artifact(root, f"holdout/{name}-{i:02d}", {"lock": lock.sha})
            if not stage.ref:
                out = train._predict(decoder.model, decoder.tok, part, decoder.cfg)
                stage.publish([("s1.jsonl", data._jsonl(out))])
            preds = list(data._rows([stage.file("s1.jsonl")]))
            data._check_predictions(part, preds)
            sides[name].extend(preds)
            refs.append(stage.ref)
        print(f"[Holdout] {name} three S1 views verified", flush=True)
    return sides, refs


def _request(decoder, row, policy, pct):
    """No empty/cutoff branches in timed requests. Observe real text-backbone calls."""
    t0 = time.perf_counter()
    prompt = train._original(decoder.tok, row)[0]
    tokenize_ms = (time.perf_counter() - t0) * 1000
    runner = SimpleNamespace(model=decoder.text, device=decoder.device)
    trace = d._ObservedRequest(runner, prompt)
    ctl, issued = decoder.ctl, ()
    with trace.capture():
        h, state = decoder.prefill([prompt])
        raw = decoder.read(h, [row])[0]
        scores = _scores(raw, len(prompt), policy)
        escalate = _route(scores, row["id"], policy, policy["primary"], pct)
        result = _scale(raw, policy["temps"]["T1"])
        trace.mark_prefilled()
        stop = "direct"
        if escalate:
            for token in ctl.opening:
                h, state = decoder.extend(state, [(token,)])
            body = []
            for t in range(ctl.last_body + 1):
                token = decoder.head(h).argmax(-1).item()
                if token == ctl.end:
                    stop = "natural"
                    break
                if token in decoder.stops or t == ctl.last_body:
                    stop = "special" if token in decoder.stops else "limit"
                    break
                body.append(token)
                h, state = decoder.extend(state, [(token,)])
            for token in ctl.closing:
                h, state = decoder.extend(state, [(token,)])
            issued = ctl.opening + tuple(body) + ctl.closing
            if stop == "natural":
                result = _scale(decoder.read(h, [row])[0], policy["temps"]["T2"])
        evidence = trace.finish(SimpleNamespace(cache=state[0]), issued)
    d.need(evidence["input_evidence_ok"] and evidence["uncached_forwards"] == 1
           and evidence["recomputed_prefix_tokens"] == 0 and evidence["extra_decoded_tokens"] <= 64,
           "G7 cache or input evidence failed")
    return {"id": row["id"], "budget": pct, "upgrade": escalate, "stop": stop, "probs": result,
            "score": scores[policy["primary"]], "tokens": len(issued), "tokenize_ms": tokenize_ms,
            "wall_ms": evidence["total_ms"] + tokenize_ms, "trace": evidence}


def _latencies(root, rows, decoder, policy, lock):
    stage = data._Artifact(root, "holdout/latency-00", {"lock": lock.sha})
    rates = (0, 20, 100)
    if not stage.ref:
        records = []
        for i, row in enumerate(rows[:128]):
            order = rates[i % 3:] + rates[:i % 3]
            records.append({str(pct): _request(decoder, row, policy, pct) for pct in order})
            if (i + 1) % 16 == 0:
                print(f"[G7] {i+1}/128 × 3 online requests", flush=True)
        stage.publish([("online.jsonl", data._jsonl(records))])
    records = list(data._rows([stage.file("online.jsonl")]))
    result = {}
    for pct in rates:
        part = [p[str(pct)] for p in records]
        d.need([p["id"] for p in part] == [r["id"] for r in rows[:128]]
               and all(p["trace"]["input_evidence_ok"] and p["trace"]["recomputed_prefix_tokens"] == 0
                       for p in part), "Invalid G7 receipt")
        ms = [p["wall_ms"] for p in part]
        result[str(pct)] = {
            "n": len(part), "rate": fmean(p["upgrade"] for p in part),
            "mean_tokens": fmean(p["tokens"] for p in part), "mean_ms": fmean(ms), **d.stats(ms),
            "recomputed_prefix_tokens": sum(p["trace"]["recomputed_prefix_tokens"] for p in part),
            "hard_brier": fmean(drafts.brier(p["probs"], drafts.hard(row))
                                for row, p in zip(rows[:128], part, strict=True)),
            "accuracy": fmean(ev._top1(p["probs"]) == row["label"]
                              for row, p in zip(rows[:128], part, strict=True)),
        }
    return {"rates": result, "artifact": stage.ref}


def _metrics(rows, predictions, bins):
    obs, hard, soft, nll = [], [], [], []
    for r, p in zip(rows, predictions, strict=True):
        obs.append((max(p), int(ev._top1(p) == r["label"])))
        hard.append(drafts.brier(p, drafts.hard(r)))
        soft.append(drafts.brier(p, r["target_distribution"]))
        nll.append(-math.log(max(p[r["label"]], 1e-45)))
    mid = [(p, y) for p, y in obs if .2 <= p <= .8]
    ece, gap = ev._calibration(obs, bins)
    me, mg = ev._calibration(mid, bins)
    return {"accuracy": fmean(y for _, y in obs), "confidence": fmean(p for p, _ in obs),
            "hard_brier": fmean(hard), "soft_brier": fmean(soft), "nll": fmean(nll),
            "ece": ece, "gap": gap, "mid_ece": me, "mid_gap": mg, "mid_fraction": len(mid) / len(obs)}


def _dual(rows, pairs, temps, cfg):
    original = [_pair(p, temps)[0] for p in pairs]
    empty = [p["empty"] for p in pairs]
    bins = cfg["ece_bins"]
    output = {"s1": _metrics(rows, original, bins), "empty_raw": _metrics(rows, empty, bins)}
    for cap in (16, 32, 64):
        endings = [p if cap == 64 else p["cuts"][str(cap)] for p in pairs]
        probs = [_pair(rec, temps, cap) for rec in pairs]
        actual, forced = [p[1] for p in probs], [p[2] for p in probs]
        stops = Counter(end["stop"] for end in endings)
        changes = {}
        for label, prior in (("s1", original), ("empty_raw", empty)):
            quadrants = Counter()
            contributions = Counter()
            for r, a, b in zip(rows, prior, actual, strict=True):
                key = ("R" if ev._top1(a) == r["label"] else "W") + ("R" if ev._top1(b) == r["label"] else "W")
                quadrants[key] += 1
                y = drafts.hard(r)
                contributions[key] += (drafts.brier(a, y) - drafts.brier(b, y)) / len(rows)
            changes[label] = {"counts": {k: quadrants[k] for k in ("WR", "RW", "WW", "RR")},
                              "gain_contribution": dict(contributions)}
        output[str(cap)] = {
            "stops": dict(stops), "natural_rate": stops["natural"] / len(pairs),
            "tokens": fmean(e["tokens"] for e in endings), "fallback": _metrics(rows, actual, bins),
            "including_forced": _metrics(rows, forced, bins), "changes_vs": changes,
        }
    return output


def _bootstrap(rows, values, seed, trials):
    """Paired cluster bootstrap. Resample whole W1-02 components, with policy fixed."""
    _, cluster = np.unique([r["component"] for r in rows], return_inverse=True)
    n = int(cluster.max()) + 1
    rng = np.random.default_rng(seed)
    total = np.zeros((n, values.shape[1] + 1))
    np.add.at(total, cluster, np.column_stack((np.ones(len(rows)), values)))
    out = []
    for start in range(0, trials, 64):
        sums = total[rng.integers(0, n, (min(64, trials - start), n))].sum(axis=1)
        out.append(sums[:, 1:] / sums[:, :1])
    return np.vstack(out)


def _ci(estimate, draws):
    lo, hi = np.quantile(draws, [.025, .975])
    return {"estimate": float(estimate), "lo": float(lo), "hi": float(hi)}


def _s1_controls(rows, sides, pairs, cfg):
    tables = {name: train._metrics(values, cfg) for name, values in sides.items()}
    g5 = stage_b._g5(tables["A2"], tables["B"])
    g6 = {}
    for group, ix in _groups(rows).items():
        changes = []
        for i in ix:
            def hit(arm, name):
                return int(ev._top1(sides[arm][i]["views"][name]["probs"]) == rows[i]["label"])
            changes.append([hit("B", "original") - hit(arm, name) for arm, name in
                            (("Base", "original"), ("Base", "canonical"), ("B", "canonical"))])
        estimates = np.mean(changes, axis=0)
        draws = _bootstrap([rows[i] for i in ix], np.asarray(changes), cfg["seed"], cfg["bootstrap_trials"])
        cis = {key: _ci(estimates[j], draws[:, j]) for j, key in
               enumerate(("base_original", "base_canonical", "B_canonical"))}
        before, after = (tables[arm][group]["eligible_shuffle"] for arm in ("Base", "B"))
        g6[group] = {"Base": before, "B": after, "B_original_accuracy_minus": cis,
                     "flip_down": bool(before["n"] and after["flip"] < before["flip"]),
                     "significant_accuracy_drop_vs_base": cis["base_original"]["hi"] < 0}
    drift = [max(abs(a - b) for a, b in zip(p["s1"], pred["views"]["original"]["probs"], strict=True))
             for p, pred in zip(pairs, sides["B"], strict=True)]
    return {"views": tables, "g5": g5, "g6": g6, "cached_vs_three_view_s1_max_abs_by_row": d.stats(drift)}


def _groups(rows):
    mapika = np.asarray([train._mapika(r["source_dataset"]) for r in rows])
    return {"all": np.arange(len(rows)), "Mapika": np.flatnonzero(mapika), "other": np.flatnonzero(~mapika)}


def _curve_point(mask, base, changes, ix):
    # changes columns: selection, hard gain, soft gain, hit gain, extra tokens.
    delta = changes[ix]
    samples = np.atleast_2d(mask)[..., ix].astype(float) @ delta / len(ix)
    s1 = base[ix].mean(axis=0)
    rate, hard, soft, acc, tokens = samples.mean(axis=0).tolist()
    point = {"rate": rate, "gain": hard, "hard_brier": float(s1[0] - hard),
             "soft_brier": float(s1[1] - soft), "accuracy": float(s1[2] + acc),
             "tokens": tokens, "gain_vs_matched_random": hard - rate * float(delta[:, 1].mean())}
    if len(samples) > 1:
        point["std"] = dict(zip(("rate", "gain", "soft_gain", "accuracy_gain", "tokens"),
                                samples.std(axis=0, ddof=1).tolist(), strict=True))
    return point


def _curves(rows, pairs, policy, calibrated, cfg):
    n, primary = len(rows), policy["primary"]
    temps = policy["temps"] if calibrated else None
    base, changes, vs_empty = [], [], []
    for row, record in zip(rows, pairs, strict=True):
        a, b, _ = _pair(record, temps)
        label, q = drafts.hard(row), row["target_distribution"]
        def values(p):
            return (drafts.brier(p, label), drafts.brier(p, q), int(ev._top1(p) == row["label"]))
        h1, s1, a1 = values(a)
        h2, s2, a2 = values(b)
        base.append((h1, s1, a1))
        changes.append((1., h1 - h2, s1 - s2, a2 - a1, record["tokens"]))
        vs_empty.append(drafts.brier(record["empty"], label) - h2)
    base, changes = np.asarray(base), np.asarray(changes)
    scores = [p["scores"] for p in pairs]
    ranks = {}
    for gate in (*GATES, "oracle"):
        key = changes[:, 1] if gate == "oracle" else [s[gate] for s in scores]
        order = sorted(range(n), key=lambda i: (-key[i], _tie(pairs[i]["id"])))
        ranks[gate] = np.argsort(order)
    # Common random permutations across arms/budgets. Exactly floor(n * pct / 100) upgrades.
    ranks["random"] = np.stack([np.random.default_rng(cfg["seed"] + i).permutation(n)
                                for i in range(cfg["random_trials"])])
    groups = _groups(rows)
    tables = {g: {"n": len(ix), "exact": {}, "threshold": {}} for g, ix in groups.items()}
    for pct in BUDGETS:
        k = n * pct // 100
        exact = {gate: rank < k for gate, rank in ranks.items()}
        online = {gate: np.asarray([pct in p["upgrades"][gate] for p in pairs]) for gate in GATES}
        for group, ix in groups.items():
            for kind, masks in (("exact", exact), ("threshold", online)):
                tables[group][kind][str(pct)] = {
                    g: _curve_point(m, base, changes, ix) for g, m in masks.items()}
        if pct == 20:
            m_exact, m_online = exact[primary], online[primary]

    for group, ix in groups.items():
        # Conditional on the frozen routing decisions. Random expectation at equal realized count.
        h = changes[:, 1]
        features = np.column_stack((h, vs_empty, changes[:, 2], m_exact, h * m_exact,
                                    m_online, h * m_online))[ix]
        draws = _bootstrap([rows[i] for i in ix], features, cfg["seed"], cfg["bootstrap_trials"])
        means = features.mean(axis=0)
        ci = {"s15_gain_vs_s1": _ci(means[0], draws[:, 0]),
              "s15_gain_vs_empty_raw": _ci(means[1], draws[:, 1]),
              "s15_soft_gain_vs_s1": _ci(means[2], draws[:, 2])}
        for i, kind in ((3, "exact"), (5, "threshold")):
            ci[f"primary_20_vs_matched_random_{kind}"] = _ci(
                means[i + 1] - means[i] * means[0], draws[:, i + 1] - draws[:, i] * draws[:, 0])
        subset = [rows[i] for i in ix]
        tables[group].update(bootstrap95=ci, sources=len({r["source_dataset"] for r in subset}),
                             dual=_dual(subset, [pairs[i] for i in ix], temps, cfg))
    return tables


def _verdict(cal, controls, latency, primary):
    data_all = cal["all"]
    s15 = data_all["dual"]["64"]
    counts = s15["changes_vs"]["s1"]["counts"]
    gain_ci = data_all["bootstrap95"]["s15_gain_vs_s1"]
    replay = data_all["exact"]["20"]
    online = data_all["threshold"]["20"][primary]
    oracle = replay["oracle"]["gain"]
    exact_gap = replay[primary]["gain_vs_matched_random"]
    online_gap = online["gain_vs_matched_random"]
    g6, rates = controls["g6"]["all"], latency["rates"]
    faster = rates["20"]["mean_ms"] < rates["100"]["mean_ms"]
    better = rates["20"]["hard_brier"] < rates["0"]["hard_brier"]
    return {
        "G2": {"pass": s15["natural_rate"] >= .95 and (counts["WR"] > counts["RW"] or gain_ci["lo"] > 0),
               "natural_rate": s15["natural_rate"], **counts, "gain_ci": gain_ci},
        "G3": {"pass": oracle >= .005, "oracle_gain": oracle},
        "G4": {"pass": online_gap >= .002 and online["rate"] <= .20, "gate": primary,
               "exact_replay_pass": exact_gap >= .002, "exact_budget": replay[primary]["rate"],
               "exact_gain_vs_random_expectation": exact_gap,
               "exact_gain_vs_random_mc": replay[primary]["gain"] - replay["random"]["gain"],
               "threshold_rate": online["rate"], "threshold_gain_vs_matched_random": online_gap,
               "threshold_gap_met": online_gap >= .002, "threshold_within_budget": online["rate"] <= .20,
               "threshold_pass_at_most_20pct": online["rate"] <= .20 and online_gap >= .002},
        "G5": {"pass": controls["g5"]["s1_limits_met"],
               "B_minus_A2": controls["g5"]["raw_original"]["all"]["delta"]},
        "G6": {"pass": g6["flip_down"] and not g6["significant_accuracy_drop_vs_base"], **g6},
        "G7": {"pass": faster and better, "faster_than_full": faster,
               "lower_brier_than_s1_online_128": better, "full_holdout_threshold_gain": online["gain"],
               "online_128_speedup": rates["100"]["mean_ms"] / rates["20"]["mean_ms"]},
    }


def _show(report, receipt):
    print("\nW1-05 | Frozen T1/T2", report["policy"]["temps"])
    for mode in ("raw", "calibrated"):
        groups = report["curves"][mode]
        print(f"\n[{mode}] exact replay | mean H_Brier gain over S1 | Random ± sample std")
        print("budget     random ± std       raw_H      cal_H     margin       gain     oracle")
        for pct in BUDGETS:
            points = groups["all"]["exact"][str(pct)]
            rnd = points["random"]
            print(f"{pct:>3}% {rnd['gain']:+.5f} ± {rnd['std']['gain']:.5f} "
                  + "".join(f"{points[g]['gain']:+11.5f}" for g in (*GATES, "oracle")))
        print("Frozen Routing thresholds: realized rate / H_Brier gain | raw_H, cal_H, margin, gain")
        for pct in BUDGETS:
            pts = groups["all"]["threshold"][str(pct)]
            print(f"{pct:>3}% " + "  ".join(f"{pts[g]['rate']:6.2%}/{pts[g]['gain']:+.5f}" for g in GATES))
        print("Paired bootstrap 95% CIs:", groups["all"]["bootstrap95"])
        print("group       n  close64      B_S1     B_S15   exact Δ-R   online%     online Δ-R [95% CI]")
        for group in GROUPS:
            t = groups[group]
            dual = t["dual"]
            pt = t["threshold"]["20"][report["policy"]["primary"]]
            ci = t["bootstrap95"]
            c = ci["primary_20_vs_matched_random_threshold"]
            print(f"{group:8}{t['n']:5} {dual['64']['natural_rate']:8.2%} {dual['s1']['hard_brier']:10.5f}"
                  f"{dual['64']['fallback']['hard_brier']:10.5f}"
                  f"{ci['primary_20_vs_matched_random_exact']['estimate']:+12.5f} {pt['rate']:9.2%}"
                  f" {c['estimate']:+.5f} [{c['lo']:+.5f}, {c['hi']:+.5f}]")
    print("\nCap     natural   tokens    B_fallback  B_incl_forced (T1/T2)")
    dual = report["curves"]["calibrated"]["all"]["dual"]
    for cap in ("16", "32", "64"):
        v = dual[cap]
        print(f"{cap:4} {v['natural_rate']:10.2%} {v['tokens']:8.2f} {v['fallback']['hard_brier']:13.5f}"
              f" {v['including_forced']['hard_brier']:13.5f}")
    for name in ("Base", "A2", "B"):
        ev.print_summary(name + " raw Holdout", report["controls"]["views"][name]["all"])
    print("\nG7 unmerged | actual%   ms mean / p50 / p95   extra tokens   Brier  replayed-prefix")
    for pct in ("0", "20", "100"):
        p = report["latency"]["rates"][pct]
        print(f"{pct:>3}% {p['rate']:12.2%}  {p['mean_ms']:8.1f} / {p['p50']:.1f} / {p['p95']:.1f}"
              f" {p['mean_tokens']:10.2f}   {p['hard_brier']:.5f}    {p['recomputed_prefix_tokens']}")
    print("\nG4 exact replay and frozen threshold are separate. G7 uses single-request results.")
    for name, v in report["gates"].items():
        print(name, "PASS" if v["pass"] else "FAIL", v)
    print(f"\n{receipt.file('w1_05_report.json')}\nSHA-256={receipt.ref['files']['w1_05_report.json']}"
          f"\nmanifest={receipt.marker}", flush=True)


def _fit_and_lock(root, store, cfg, decoder, protocol, seen):
    rows, _ = _work(root, cfg, "calibration", seen)
    pairs, refs = _paired(store, "calibration", rows, decoder, protocol.sha)
    calibration = data._Artifact(store, "temperatures", {"protocol": protocol.sha,
                                  "pairs": [p["manifest_sha256"] for p in refs]})
    if not calibration.ref:
        calibration.publish([("temperatures.json", ck._json_bytes(_fit_t(rows, pairs)))])
    temps = calibration.json("temperatures.json")
    print("[Calibration]", temps, flush=True)

    rows, _ = _work(root, cfg, "routing", seen)
    pairs, routing = _paired(store, "routing", rows, decoder, calibration.sha)
    lock = data._Artifact(store, "lock", {"week": 1, "evaluation": 5})
    policy = (lock.json("lock.json")["policy"] if lock.ref else _fit_policy(rows, pairs, temps, cfg))
    inputs = {"protocol": protocol.sha, "temperatures": calibration.sha,
              "routing_shards": [p["manifest_sha256"] for p in routing], "policy": policy}
    lock = _freeze(store, "lock", inputs)
    print(f"[Routing] locked {lock.sha} | primary={policy['primary']}\n{lock.file('lock.json')}", flush=True)
    return lock, policy, {"calibration": refs, "temperatures": calibration.ref,
                          "routing": routing, "lock": lock.ref}


@torch.no_grad()
def run_w1_05(model, tokenizer, cfg_path="configs/w1_05.yaml", *, model_revision=None):
    """Execute or resume the single preregistered Holdout evaluation. Never train or tune on it."""
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    d.need(cfg["shard_size"] == 128 and cfg["primary"] == "calibrated_entropy",
           "The W1-05 shard size and primary gate are frozen")
    store = data._drive(Path(cfg["root"]) / "w1_05")
    root = store.parent
    ev.check_base(model, tokenizer, cfg)
    identity = data._model_identity(model, tokenizer, model_revision)
    d.need(identity["model_revision"] == cfg["model_revision"]
           and identity["tokenizer_sha256"] == cfg["tokenizer_sha256"], "Expected W1-04 Qwen revision")
    params = train._adapters(model)
    d.need(all(p.dtype == torch.bfloat16 for p in params.values()), "Expected native BF16 adapters")
    source = {name: ck.sha256_file(Path(__file__).with_name(name)) for name in (
        "routing.py", "drafts.py", "stage_b.py", "train.py", "decision.py", "objectives.py",
        "evaluate.py", "checkpoint.py", "data.py")}
    binding = {"config": cfg, "identity": identity, "source_sha256": source,
               "budgets": list(BUDGETS), "features": list(FEATURES),
               "semantics": "T1 for S1, T2 for natural closes, fallback to T1, empty stays raw",
               "G4": "frozen calibrated entropy at 20%, actual cost <=20%, compare matched random expectation",
               "G6": "eligible Flip down, paired accuracy delta vs Base original not significantly negative",
               "G7": "first 128, interval includes tokenization, decision, calibration and observed text calls",
               "bootstrap": "paired component resampling with frozen decisions, percentile 95% intervals"}
    protocol = _freeze(store, "protocol", binding)
    final = data._Artifact(store, "report", {"protocol": protocol.sha})
    if final.ref:
        result = final.json("w1_05_report.json")
        print("[W1-05] Existing verified result. No new Holdout execution.")
        _show(result, final)
        return result

    b_file = _stage_b(root, cfg)
    a2_cfg = yaml.safe_load(Path(cfg_path).with_name("w1_04.yaml").read_text(encoding="utf-8"))
    a2_file, _ = stage_b._reference(root, a2_cfg)
    d.need(a2_cfg["adapter_sha256"] == cfg["a2_adapter_sha256"], "Wrong paired A2 control")
    original = {k: p.detach().cpu().contiguous() for k, p in params.items()}
    seen = (set(), set())
    try:
        train._copy(params, load_file(str(b_file)))
        with torch.autocast(device_type="cuda", enabled=False):
            decoder = _Decoder(model, tokenizer, cfg)
            lock, policy, refs = _fit_and_lock(root, store, cfg, decoder, protocol, seen)
            # No downstream call fits a parameter or selects the winning gate.
            rows, base = _work(root, cfg, "holdout", seen, lock)
            pairs, refs["holdout"] = _paired(store, "holdout", rows, decoder, lock.sha, policy)
            sides, refs["s1"] = _three_views(store, rows, decoder, params, base, a2_file, b_file, lock)
            # _three_views ends on B. Do not time the A2 control.
            latency = _latencies(store, rows, decoder, policy, lock)
    finally:
        model.eval()
        train._copy(params, original)
        gc.collect()
        torch.cuda.empty_cache()
    d.need(all(torch.equal(p.detach().cpu(), original[k]) for k, p in params.items()),
           "Failed to restore the original adapter")

    controls = _s1_controls(rows, sides, pairs, cfg)
    curves = {mode: _curves(rows, pairs, policy, mode == "calibrated", cfg) for mode in ("raw", "calibrated")}
    result = {"schema": 1, "protocol": binding, "protocol_manifest": protocol.ref, "policy": policy,
              "artifacts": refs, "controls": controls, "curves": curves, "latency": latency,
              "gates": _verdict(curves["calibrated"], controls, latency, policy["primary"])}
    final.publish([("w1_05_report.json", ck._json_bytes(result))])
    _show(result, final)
    return result
