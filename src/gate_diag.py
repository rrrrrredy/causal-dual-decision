"""W1-06B-Gate. CPU development comparison with source-only transfer cutoffs."""

import math
import time
from pathlib import Path

import numpy as np
import yaml

from . import checkpoint as ck, cpu_diag as diag, oracle_diag as oracle, oracle_inputs
from .diag_inputs import digest, need


REPORT = "w1_06b_gate_report.json"
ARMS = ("B2", "B1")
PRIMARY = "ridge_interaction"
BASELINES = ("ridge", "gain_classifier", "raw_entropy", "calibrated_entropy", "margin")
NEW = (PRIMARY, "classifier_interaction", "entropy_hump", "duel")
GATES = BASELINES + NEW
VIEWS = ("routing_oof", "calibration_to_routing", "routing_to_calibration")
BUDGETS = (10, 20, 30, 50)
RATIOS = {pct: (pct, 100) for pct in BUDGETS}
MODES = ("threshold", "exact_replay")


def _locks():
    src = Path(__file__).resolve().parent
    configs = src.parent / "configs"
    lock = yaml.safe_load((configs / "w1_06b_gate.yaml").read_text(encoding="utf-8"))
    for path, key in ((configs / "w1_06b_oracle.yaml", "oracle_config_sha256"),
                      (src / "oracle_inputs.py", "oracle_inputs_sha256"),
                      (src / "oracle_diag.py", "oracle_diag_sha256")):
        need(ck.sha256_file(path) == lock[key], f"Oracle dependency changed: {path.name}")
    need(diag.PENALTY == 10.0 and diag.FOLDS == 5 and oracle.DRAWS == 2000, "Protocol drift")
    return lock


def _temperature(rows):
    # Same original hard NLL and inverse-T bisection as objectives.fit_temperature.
    # Keep the CPU notebook independent of objectives' torch imports.
    logs = []
    for probs, label in rows:
        lp = [math.log(max(p, 1e-45)) for p in probs]
        logs.append([x - lp[label] for x in lp])
    need(logs, "No eligible source rows for temperature fitting")
    if all(min(row) == max(row) for row in logs):
        return 1.0
    lo, hi = 0.1, 10.0
    for _ in range(42):
        beta = (lo + hi) / 2
        slope = 0.0
        for row in logs:
            peak = max(row)
            w = [math.exp(beta * (x - peak)) for x in row]
            slope += sum(x * v for x, v in zip(row, w, strict=True)) / sum(w)
        if slope > 0:
            hi = beta
        else:
            lo = beta
    return 2.0 / (lo + hi)


def _fit_source(rows, pairs):
    joined = list(zip(rows.values(), pairs, strict=True))
    need(all(row["id"] == p["id"] for row, p in joined), "Source order changed")
    s1 = [(p["s1"], r["label"]) for r, p in joined]
    s15 = [(p["p_closed"], r["label"]) for r, p in joined if p["stop"] == "natural"]
    return {"T1": _temperature(s1), "T2": _temperature(s15), "n1": len(s1), "n2": len(s15)}


def _features(x, raw):
    # The first eight columns are unchanged. No labels, post-upgrade or q features.
    h, m, top = x[:, 0], x[:, 2], x[:, 4]
    second = np.sort(raw, axis=1)[:, -2]
    return np.column_stack((x, h*h, m*m, h*(1 - (top + second)))), 4*top*second


def _score(x, gain, duel, target_x, target_duel):
    # Standardization and both regressions in _gate_scores use only the first
    # two arguments. Retain only the five historical scores and two new fits.
    joint = np.vstack((x, target_x))
    base = diag._gate_scores(x[:, :8], gain, joint[:, :8])
    expanded = diag._gate_scores(x, gain, joint)
    h = joint[:, 0]
    return {**{key: base[key] for key in BASELINES},
            PRIMARY: expanded["ridge"], "classifier_interaction": expanded["gain_classifier"],
            "entropy_hump": 4*h*(1 - h), "duel": np.concatenate((duel, target_duel))}


def _lock_decisions(x, duel, gain, tie, target_x, target_duel, target_tie, ratios):
    # Target input consists solely of S1 features and hashes for deterministic ties.
    n = len(gain)
    scores = _score(x, gain, duel, target_x, target_duel)
    masks, cutoffs = {}, {}
    for gate, score in scores.items():
        need(np.isfinite(score).all(), f"Nonfinite scores: {gate}")
        train, test = score[:n], score[n:]
        order = np.lexsort((tie, -train))
        masks[gate], cutoffs[gate] = {}, {}
        for pct, (num, den) in ratios.items():
            k = n * num // den
            last = order[k - 1]
            cut, key = train[last], tie[last]
            chosen = (train > cut) | ((train == cut) & (tie <= key))
            need(int(chosen.sum()) == k, "Source threshold count changed")
            masks[gate][pct] = (test > cut) | ((test == cut) & (target_tie <= key))
            cutoffs[gate][str(pct)] = [float(cut), str(key)]
    return {g: s[n:] for g, s in scores.items()}, masks, cutoffs


def _oof(d, folds, ratios=RATIOS):
    x, duel = _features(d.x, d.raw)
    scores = {g: np.empty(len(d.y)) for g in GATES}
    masks = {g: {p: np.zeros(len(d.y), bool) for p in ratios} for g in GATES}
    locks = []
    for f in range(diag.FOLDS):
        test = folds == f
        train = ~test
        need(set(d.component[test]).isdisjoint(d.component[train]), "Component crossed folds")
        values, selected, cutoffs = _lock_decisions(
            x[train], duel[train], d.b1[train] - d.b15[train], d.tie[train],
            x[test], duel[test], d.tie[test], ratios)
        for g in GATES:
            scores[g][test] = values[g]
            for pct in ratios:
                masks[g][pct][test] = selected[g][pct]
        locks.append({"fold": f, "source_n": int(train.sum()), "cutoffs": cutoffs})
    return scores, masks, locks


def _transfer(source, target_raw, lengths, target_tie, t1, ratios=RATIOS):
    # Rebuild target S1 features with the SOURCE temperature, including in reverse.
    k = np.array([len(p) for p in target_raw])
    raw = np.zeros((len(k), 16))
    for i, p in enumerate(target_raw):
        raw[i, :k[i]] = p
    x, duel = _features(source.x, source.raw)
    pre = diag._pre_features(raw, diag._scale(raw, k, t1), k, np.asarray(lengths))
    tx, td = _features(pre, raw)
    scores, masks, cuts = _lock_decisions(x, duel, source.b1 - source.b15, source.tie,
                                           tx, td, target_tie, ratios)
    return scores, masks, [{"source_n": len(source.y), "cutoffs": cuts}]


def _groups(d):
    h = d.x[:, 0]
    masks = {"Mapika": d.groups["Mapika"], "other": d.groups["other"]}
    for values, cuts, names in (
        (h, [.2, .4, .6, .8], ("H_0-.2", "H_.2-.4", "H_.4-.6", "H_.6-.8", "H_.8-1")),
        (d.k, [3, 5, 9], ("K2", "K3-4", "K5-8", "K9-16")),
    ):
        bucket = np.digitize(values, cuts)
        masks.update({name: bucket == i for i, name in enumerate(names)})
    before, after = d.p1.argmax(1) == d.y, d.p15.argmax(1) == d.y
    masks.update(RR=before & after, WR=~before & after, RW=before & ~after, WW=~before & ~after)
    return masks


def _point(gain, z, mask=None):
    n_total = len(gain)
    if mask is not None:
        gain, z = gain[mask], z[mask]
    if not len(gain):
        return {"n": 0, "upgrades": 0, "rate": None, "contribution": 0.0}
    selected = gain[z]
    rate = len(selected) / len(gain)
    absolute = selected.sum() / len(gain)
    relative = absolute - rate * gain.mean() if 0 < rate < 1 else 0.0
    return {"n": len(gain), "upgrades": len(selected), "rate": rate,
            "mean_delta": gain.mean(), "mean_selected_delta": selected.mean() if len(selected) else None,
            "mean_unselected_delta": gain[~z].mean() if rate < 1 else None,
            "G_absolute": absolute, "G_relative": relative, "contribution": selected.sum() / n_total}


def _drop(d, gain, z):
    # Drop the entire component contributing the most positive policy gain.
    # No refitting or backfilling. Recompute random at the surviving policy rate.
    keys, ix = np.unique(d.component, return_inverse=True)
    sums = np.bincount(ix, weights=gain * z)
    best = int(sums.argmax())
    if sums[best] <= 0:
        return {"component": None, "removed_n": 0, **_point(gain, z)}
    keep = ix != best
    return {"component": str(keys[best]), "removed_n": int((~keep).sum()),
            "removed_selected_gain_sum": sums[best], **_point(gain[keep], z[keep])}


def _positive(p):
    return bool(p["G_absolute"] > 0 and p["G_relative"] > 0)


def _panel(d, decisions, weights, temps, folds=None, references=None, *,
           ratios=RATIOS, include=GATES):
    scores, masks, cutoffs = decisions
    gain = d.b1 - d.b15
    groups = _groups(d)
    full_draws = weights @ gain
    gates = {g: {"threshold": {}, "exact_replay": {}, "scores": scores[g].tolist()} for g in include}
    ranks = {g: np.argsort(np.lexsort((d.tie, -v))) for g, v in scores.items()}

    for pct, (num, den) in ratios.items():
        modes = ("threshold",) if pct == "stress" else MODES
        for mode in modes:
            k = len(gain) * num // den
            choices = {g: masks[g][pct] if mode == "threshold" else ranks[g] < k for g in include}
            z = np.column_stack(list(choices.values()))
            # Each replicate uses the same component counts for all gates, including Ridge.
            absolute = weights @ (gain[:, None] * z)
            random = (weights @ z) * full_draws[:, None]
            relative = absolute - random
            draws = {"G_absolute": absolute, "G_relative": relative}
            base = _point(gain, choices["ridge"])
            for j, (gate, selected) in enumerate(choices.items()):
                point = _point(gain, selected)
                need(mode == "threshold" or point["upgrades"] == k, "Exact count mismatch")
                point["ci95"] = {m: oracle._ci(v[:, j]) for m, v in draws.items()}
                if "stress" in ratios:
                    duel = _point(gain, choices["duel"])
                    point["paired_minus_duel"] = {
                        m: {"difference": point[m] - duel[m],
                            "ci95": oracle._ci(v[:, j] - v[:, include.index("duel")])}
                        for m, v in draws.items()}
                    expected = point["rate"] * gain.mean()
                    point["matched_random"] = {
                        "upgrades": point["upgrades"], "G_absolute": expected, "G_relative": 0.,
                        "hard_brier": d.b1.mean() - expected, "absolute_ci95": oracle._ci(random[:, j])}
                point["paired_minus_ridge"] = {
                    m: {"difference": point[m] - base[m],
                        "ci95": oracle._ci(v[:, j] - v[:, include.index("ridge")])}
                    for m, v in draws.items()}
                if pct in (20, "stress"):
                    point["selected_indices"] = np.flatnonzero(selected).tolist()
                    point["groups"] = {key: _point(gain, selected, ix) for key, ix in groups.items()}
                    point["drop_largest_positive_component"] = _drop(d, gain, selected)
                    if folds is not None and mode == "threshold":
                        parts = [_point(gain, selected, folds == i) for i in range(diag.FOLDS)]
                        point["folds"] = parts
                        point["dual_positive_folds"] = sum(_positive(p) for p in parts)
                        if pct == 20 and references is not None and gate in BASELINES:
                            count, a, r, wins = references[gate]
                            need(count == point["upgrades"] and wins == point["dual_positive_folds"]
                                 and abs(a - point["G_absolute"]) < 1e-9
                                 and abs(r - point["G_relative"]) < 1e-9,
                                 f"{gate}: OOF did not match W1-06B")
                            point["matches_W1_06B"] = True
                gates[gate][mode][str(pct)] = point
    return {"temperatures": temps, "locks": cutoffs, "gates": gates,
            "s1_brier": d.b1.mean(), "all_upgrade_gain": gain.mean(), "delta_B": gain.tolist()}


def _arm(root, pins, work, name, weights, folds):
    batches, pairs, frozen, _ = oracle_inputs.load_arm(root, pins, work, name)
    route = batches["routing"]
    result = {"routing_oof": _panel(
        route, _oof(route, folds), weights["routing"], frozen, folds, pins["reference_20"][name]["s15"])}
    for source, target in (("calibration", "routing"), ("routing", "calibration")):
        temps = _fit_source(work[source], pairs[source])
        if source == "calibration":
            need(all(abs(temps[k] - frozen[k]) < 1e-9 for k in ("T1", "T2", "n1", "n2")),
                 "Calibration fit does not reproduce W1-06B")
        train = diag._Batch(list(zip(work[source].values(), pairs[source], strict=True)), temps)
        decisions = _transfer(train, [p["s1"] for p in pairs[target]],
                              [p["prompt_len"] for p in pairs[target]], batches[target].tie, temps["T1"])
        # Evaluate only after fixing every target action. Never reuse the old
        # Calibration temperatures in the reverse transfer, even for scoring.
        test = diag._Batch(list(zip(work[target].values(), pairs[target], strict=True)), temps)
        result[f"{source}_to_{target}"] = _panel(test, decisions, weights[target], temps)
    return result


def _main(view, gate=PRIMARY):
    return view["gates"][gate]["threshold"]["20"]


def _gain_met(point):
    return bool(point["G_absolute"] > 0 and point["G_relative"] >= .002)


def _verdict(arms, dev):
    # Only the prespecified B2 gate and frozen-threshold actions can grant green.
    prior = dev["B2"]
    checks = {
        "G5": prior["accuracy_delta"] >= -.01 and prior["brier_delta"] <= .005,
        "G2": prior["natural"] / prior["n"] >= .95 and prior["WR"] > prior["RW"],
    }
    for key in VIEWS:
        p = _main(arms["B2"][key])
        checks[key + "_budget"] = 0 < p["rate"] <= .20
        checks[key + "_gain"] = _gain_met(p)
        checks[key + "_without_max"] = _positive(p["drop_largest_positive_component"])
    oof = _main(arms["B2"]["routing_oof"])
    checks["routing_4_of_5"] = oof["dual_positive_folds"] >= 4
    checks["routing_lower95_positive"] = oof["ci95"]["G_relative"][0] > 0

    # Secondary and exact results can flag partial evidence, never substitute a winner.
    signals = []
    for name, views in arms.items():
        for gate in NEW:
            paired = all(_positive(_main(views[v], gate)) and
                         _main(views[v], gate)["paired_minus_ridge"]["G_relative"]["difference"] > 0
                         for v in VIEWS[1:])
            hits = [f"{v}/{mode}" for v in VIEWS for mode in MODES
                    if _gain_met(views[v]["gates"][gate][mode]["20"])]
            if hits or paired:
                signals.append({"arm": name, "gate": gate, "gain_only": hits,
                                "beats_ridge_both_directions": bool(paired)})
    status = "GREEN" if all(checks.values()) else ("YELLOW" if signals else "RED")
    return {"status": status, "checks": checks, "failed": [k for k, ok in checks.items() if not ok],
            "diagnostic_signals": signals, "recommendation": {
                "GREEN": "建议冻结 B2 + ridge_interaction，准备 W1-07 独立验收。",
                "YELLOW": "暂缓终审，复核阈值漂移、迁移方向和高影响组件。",
                "RED": "未见可迁移改善，建议评估扩量方案。"}[status]}


def _show(report, receipt):
    for name, panels in report["arms"].items():
        for key, view in panels.items():
            t = view["temperatures"]
            print(f'\n{name} {key}  T1={t["T1"]:.6f} T2={t["T2"]:.6f}')
            print("gate @20%                frozen k/N (rate)     G_abs     G_rel  |  exact k/N (rate)      G_abs     G_rel")
            for gate in GATES:
                line = []
                for mode in MODES:
                    p = view["gates"][gate][mode]["20"]
                    line.append(f'{p["upgrades"]:3d}/{p["n"]} ({p["rate"]:6.2%})'
                                f'  {p["G_absolute"]:+.5f}  {p["G_relative"]:+.5f}')
                print(f'{gate:23} ' + "  |  ".join(line))
            p = _main(view)
            drop = p["drop_largest_positive_component"]
            lo, hi = p["ci95"]["G_relative"]
            wins = f'  {p["dual_positive_folds"]}/5' if key == "routing_oof" else ""
            print(f'  {PRIMARY}  rel CI [{lo:+.5f}, {hi:+.5f}]  Δrel vs Ridge '
                  f'{p["paired_minus_ridge"]["G_relative"]["difference"]:+.5f}  '
                  f'drop max {drop["G_absolute"]:+.5f}/{drop["G_relative"]:+.5f}{wins}')
        points = panels["routing_oof"]["gates"][PRIMARY]["threshold"]
        print("  OOF k, abs/rel  " + "  ".join(
            f'{pct}% {p["upgrades"]} {p["G_absolute"]:+.5f}/{p["G_relative"]:+.5f}'
            for pct, p in points.items()))
    verdict = report["verdict"]
    print(f'\nW1-06B-Gate  {verdict["status"]}  {verdict["recommendation"]}')
    if verdict["failed"]:
        print("未通过项  " + ", ".join(verdict["failed"]))
    print(Path(receipt["path"]).with_name(REPORT))
    print("Report SHA-256  ", receipt["files"][REPORT])
    print("Manifest SHA-256", receipt["manifest_sha256"])


def run_w1_06b_gate():
    start = time.monotonic()
    lock = _locks()
    root, pins, work = oracle_inputs.load_work()
    need(lock["report_sha256"] == pins["report_sha256"], "Dev receipt mismatch")
    rng = np.random.default_rng(oracle.SEED)
    index, weights = {}, {}
    for split, expected in (("calibration", 481), ("routing", 488)):
        components = [r["component"] for r in work[split].values()]
        need(len(set(components)) == expected, f"Wrong component count: {split}")
        counts = oracle._resample(components, rng)
        weights[split] = counts / counts.sum(1, keepdims=True)
        index[split] = {"uid": list(work[split]), "component": components}
    comp = np.array(index["routing"]["component"])
    folds = diag._folds(comp)
    need([digest(sorted(set(comp[folds == i]))) for i in range(diag.FOLDS)]
         == pins["routing_fold_digests"], "Routing fold digest mismatch")
    index["routing"]["fold"] = folds.tolist()

    arms = {}
    for name in ARMS:
        dev = lock["dev"][name]
        need(dev["step"] == 250 and dev["checkpoint"] == pins["arms"][name]["checkpoint"]
             and dev["n"] == 256, "Precheck belongs to a different arm")
        arms[name] = _arm(root, pins, work, name, weights, folds)
        print(f"[{name}] 5/5 baseline checks matched. Both transfer directions complete.", flush=True)
    report = {
        "stage": "W1-06B-Gate", "lock": lock, "source_sha256": ck.sha256_file(Path(__file__)),
        "index": index, "arms": arms, "verdict": _verdict(arms, lock["dev"]),
        "protocol": {
            "primary": "B2 / unpooled s15 / ridge_interaction / threshold 20%",
            "comparison": "B1 unpooled s15. Non-natural closure falls back to calibrated S1.",
            "features": list(diag.FEATURES) + ["raw_H^2", "raw_gap^2", "raw_H*(1-top1-top2)"],
            "penalty": diag.PENALTY, "gates": list(GATES), "budgets": list(BUDGETS),
            "temperatures": "OOF frozen. Transfer source only, T2 on natural closures only.",
            "cutoffs": "Source kth score and SHA256(uid), inclusive. Exact replay uses floor(N*pct/100).",
            "groups": "Global choices. Raw normalized H left-closed fifths, last includes 1. K 2/3-4/5-8/9-16.",
            "gain": "Mean selected hard Brier reduction over all rows. Relative subtracts rate * mean delta.",
            "paired": "Same target component draws. Gate minus Ridge at same nominal budget and mode.",
            "drop": "Remove whole component with maximal positive sum of selected gains. No refill.",
            "bootstrap": {"draws": oracle.DRAWS, "seed": oracle.SEED, "unit": "component",
                          "interval": "Paired percentile 95%, fixed predictions, fits and decisions."},
            "scope": "Development only. No independent acceptance or automatic follow-up.",
        },
        "elapsed_before_publish_s": time.monotonic() - start,
    }
    out = root / "w1_06b_gate"
    need(out.resolve() == out, "Unexpected report folder")
    receipt = ck.save_verified_artifact(out, REPORT, report, {"stage": report["stage"]})
    _show(report, receipt)
    return {"report": report, "receipt": receipt}
