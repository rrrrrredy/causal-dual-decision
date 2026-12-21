"""Step-800-only development evaluation. No new acceptance partition is addressed."""

import numpy as np

from . import checkpoint as ck, cpu_diag as diag, data, decision as d, gate_diag as gate
from . import oracle_diag as oracle, oracle_inputs as history, routing, stage_b, stage_b_fix as fix

REPORT = "w1_06b_scale_report.json"
SCALE = "B2-scale"
GATES = ("duel", "entropy_hump", "ridge", "ridge_interaction", "raw_entropy", "calibrated_entropy")
COLUMNS = (("threshold", "20"), ("exact_replay", "20"), ("threshold", "stress"))


def _design(work, pins):
    rng = np.random.default_rng(oracle.SEED)
    index, weights = {}, {}
    for split, expected in (("calibration", 481), ("routing", 488)):
        components = [r["component"] for r in work[split].values()]
        d.need(len(set(components)) == expected, f"Unexpected {split} components")
        counts = oracle._resample(components, rng)
        weights[split] = counts / counts.sum(1, keepdims=True)
        index[split] = {"uid": list(work[split]), "component": components}
    comp = np.array(index["routing"]["component"])
    folds = diag._folds(comp)
    d.need([data._digest(sorted(set(comp[folds == f]))) for f in range(diag.FOLDS)]
           == pins["routing_fold_digests"], "Original component folds changed")
    index["routing"]["fold"] = folds.tolist()
    return index, weights, folds


def _batch(rows, pairs, temps):
    d.need(list(rows) == [p["id"] for p in pairs], "Development UID order mismatch")
    return diag._Batch(list(zip(rows.values(), pairs, strict=True)), temps)


def _predict(run, root, train_rows, decoder, work, pins, ref):
    seen = {k: {r[k] for r in train_rows} for k in ("id", "component")}
    for row in stage_b._work(root, "dev", decoder.cfg):
        for k in seen:
            seen[k].add(row[k])
    pairs, batches, artifacts = {}, {}, {}
    parent = ref["manifest_sha256"]
    for split in ("calibration", "routing"):
        rows = fix._development(root, pins, split, seen)
        d.need([r["id"] for r in rows] == list(work[split]), "Wrong development plan")
        pairs[split], parts = routing._paired(run, split, rows, decoder, parent)
        artifacts[split] = [p["manifest_sha256"] for p in parts]
        if split == "calibration":
            fit = data._Artifact(run, "fit", {"checkpoint": parent, "pairs": artifacts[split]})
            if not fit.ref:
                temps = gate._fit_source(work[split], pairs[split])
                fit.publish([("temperatures.json", ck._json_bytes(temps))])
            temps = fit.json("temperatures.json")
            parent = fit.sha
            artifacts["fit"] = fit.ref
        batches[split] = _batch(work[split], pairs[split], temps)
    return batches, pairs, temps, artifacts


def _views(work, pairs, batches, frozen, folds, weights, ratios, references):
    route = batches["routing"]
    views = {"routing_oof": gate._panel(
        route, gate._oof(route, folds, ratios), weights["routing"], frozen,
        folds, references, ratios=ratios, include=GATES)}
    for source, target in (("calibration", "routing"), ("routing", "calibration")):
        temp = gate._fit_source(work[source], pairs[source])
        if source == "calibration":
            d.need(all(abs(frozen[k] - temp[k]) < 1e-9 for k in temp), "Frozen temperature mismatch")
        src = _batch(work[source], pairs[source], temp)
        # Fit and lock from the source only. Pass no target labels, q or draft features.
        actions = gate._transfer(src, [p["s1"] for p in pairs[target]],
                                 [p["prompt_len"] for p in pairs[target]], batches[target].tie,
                                 temp["T1"], ratios)
        dest = _batch(work[target], pairs[target], temp)
        views[f"{source}_to_{target}"] = gate._panel(
            dest, actions, weights[target], temp, ratios=ratios, include=GATES)
    return views


def _verdict(arm):
    checks = {"G5": arm["g5"]["s1_limits_met"],
              "G2": arm["g2"]["natural_rate_met"] and arm["g2"]["more_corrections"]}
    signals = []
    for key, view in arm["views"].items():
        duel = view["gates"]["duel"]
        p = duel["threshold"]["stress"]
        checks[key + "_budget"] = 0 < p["rate"] <= .2
        checks[key + "_gain"] = gate._gain_met(p)
        checks[key + "_without_max"] = gate._positive(p["drop_largest_positive_component"])
        for mode, budget in COLUMNS:
            if gate._gain_met(duel[mode][budget]):
                signals.append(f"{key}/{mode}/{budget}")
    oof = arm["views"]["routing_oof"]["gates"]["duel"]["threshold"]["stress"]
    checks["routing_4_of_5"] = oof["dual_positive_folds"] >= 4
    checks["routing_lower95_positive"] = oof["ci95"]["G_relative"][0] > 0
    status = "GREEN" if all(checks.values()) else ("YELLOW" if signals else "RED")
    return {"status": status, "checks": checks, "failed": [k for k, ok in checks.items() if not ok],
            "gain_only": signals, "recommendation": {
                "GREEN": "建议冻结 step 800 + duel，申请 W1-07，独立分区仍封存。",
                "YELLOW": "有局部收益，未通过全部开发门槛，继续封存。",
                "RED": "主策略三视图均未见达标收益，停止推进独立验收。"}[status]}


def evaluate(run, root, decoder, train_rows, prior, ref):
    cfg = decoder.cfg
    dev = stage_b._validate(run, train_rows, decoder, cfg, ref, prior)
    lock = gate._locks()
    project, pins, work = history.load_work()
    d.need(root == project and pins["experiment"] == cfg["old_experiment"]
           and pins["report_sha256"] == cfg["old_report_sha256"] == lock["report_sha256"],
           "Wrong W1-06B history")
    archive = data._Artifact(root / "w1_06b" / pins["experiment"], "report", {"experiment": pins["experiment"]})
    d.need(archive.ref and archive.sha == cfg["old_report_manifest"]
           and archive.ref["files"]["w1_06b_report.json"] == pins["report_sha256"], "Wrong Dev receipt")
    previous = archive.json("w1_06b_report.json")["arms"]
    index, weights, folds = _design(work, pins)
    ratios = {20: (1, 5), "stress": tuple(cfg["stress_rank"])}
    arms = {}
    for name in (*history.ARMS, SCALE):
        print(f"[{name}] paired diagnostics and frozen thresholds", flush=True)
        if name == SCALE:
            current, checkpoint = dev, ref
            batches, pairs, temps, artifacts = _predict(run, root, train_rows, decoder, work, pins, ref)
            references = None
        else:
            current = previous[name]
            checkpoint = current["checkpoint"]
            batches, pairs, temps, _ = history.load_arm(root, pins, work, name)
            artifacts = {s: pins["arms"][name][s] for s in (*history.SPLITS, "fit")}
            references = pins["reference_20"][name]["s15"]
        if name == "B0":
            baseline = batches
            d.need(int(baseline["routing"].ww.sum()) == 76, "Fixed B0 WW cohort changed")
        health = {}
        for split, batch in batches.items():
            health[split] = fix._diagnostics(batch, baseline[split])
            health[split]["all_upgrade_gain"] = (batch.b1 - batch.b15).mean()
        arms[name] = {"checkpoint": checkpoint, "temps": temps, "paired": artifacts,
                      "g5": current["g5"], "g2": current["g2"], "health": health,
                      "views": _views(work, pairs, batches, temps, folds, weights, ratios, references)}
    change = {}
    for source in ("all", "Mapika", "other"):
        base, new = (arms[a]["g5"]["raw_original"][source]["B"] for a in ("B2", SCALE))
        change[source] = {k: new[k] - base[k] for k in base if None not in (base[k], new[k])}
    return {"arms": arms, "index": index, "dev_artifact": dev["artifact"],
            "dev_scale_minus_B2": change, "verdict": _verdict(arms[SCALE]),
            "protocol": {"primary": "step 800 / unpooled s15 / raw duel / stress threshold",
                         "nonclosure": "fall back to calibrated S1", "controls": list(GATES[1:]),
                         "stress": "floor(n_source * 86/512), score descending then SHA256(uid) ascending",
                         "diagnostic": "source floor(n/5) threshold and target top 102 replay",
                         "random": "exact expected gain at each realized count, including in resamples",
                         "bootstrap": {"draws": oracle.DRAWS, "seed": oracle.SEED,
                                       "unit": "paired component, fixed fits and decisions"},
                         "drop": "remove entire largest positive contributing component, no backfill"}}


def show(report, final):
    arms = report["arms"]
    names = (*history.ARMS, SCALE)
    print("\nDev 512     Acc    Brier    Mass   Flip    TVD    other Acc/Brier     "
          "G5   Dev256 closed  WR/RW   raw ΔS1 / Δempty")
    for name in names:
        g5, g2 = arms[name]["g5"], arms[name]["g2"]
        v, other = (g5["raw_original"][key]["B"] for key in ("all", "other"))
        flips, gain = g2["views"]["s15"]["changes_vs"]["s1"], g2["hard_brier_gains"]
        print(f'{name:9} {v["accuracy"]:.4f}  {v["brier"]:.4f}  {v["mass_p50"]:.4f} '
              f'{v["eligible_flip"]:.4f} {v["eligible_tvd"]:.4f}   {other["accuracy"]:.4f}/{other["brier"]:.4f}'
              f'   {str(g5["s1_limits_met"]):5}  {g2["natural_rate"]:7.2%}    '
              f'{flips["wrong_to_right"]:2}/{flips["right_to_wrong"]:2}  {gain["s1"]:+.5f}/{gain["empty"]:+.5f}')
    other = report["dev_scale_minus_B2"]["other"]
    print(f'Non-Mapika vs B2: ΔAcc {other["accuracy"] * 100:+.2f} pp  ΔBrier {other["brier"]:+.5f}')
    for split in history.SPLITS:
        print(f"\n{split}   T1 / T2       WW ΔB     B0-WW Brier   AUROC S1→S15   "
              "raw wrong ≥95/≥99     full ΔB")
        for name in names:
            arm = arms[name]
            t, h = arm["temps"], arm["health"][split]
            v, w = h["source"]["all"], h["confidence"]["natural_wrong"]
            print(f'{name:9} {t["T1"]:.3f}/{t["T2"]:.3f}   {v["WW"].get("gain", np.nan):+.5f}   '
                  f'{h["fixed_B0_WW"]["s15_brier"]:.5f}     {v["s1"]["AUROC"]:.4f}→{v["s15"]["AUROC"]:.4f}   '
                  f'{w["ge95"]:.2%}/{w["ge99"]:.2%} (n={w["n"]})  {h["all_upgrade_gain"]:+.5f}')

    def cell(p):
        return (f'{p["upgrades"]:3}/{p["n"]} {p["rate"]:6.2%} '
                f'{p["G_absolute"]:+.5f}/{p["G_relative"]:+.5f}')

    for key in gate.VIEWS:
        print(f"\n{key}  k/N, rate, absolute/relative gain")
        print("arm / gate             nominal 20% threshold           | exact 20% replay                 | stress 86/512")
        for name in names:
            view = arms[name]["views"][key]
            for method in (GATES if name == SCALE else ("duel",)):
                policy = view["gates"][method]
                points = [policy[mode][budget] for mode, budget in COLUMNS]
                label = name + "/" + method if method == "duel" else method
                print(f"{label:21} " + " | ".join(map(cell, points)))
                if method == "duel":
                    p = points[-1]
                    lo, hi = p["ci95"]["G_relative"]
                    drop = p["drop_largest_positive_component"]
                    stability = f'  {p["dual_positive_folds"]}/5' if "folds" in p else ""
                    print(f'  stress rel CI [{lo:+.5f},{hi:+.5f}]   drop {drop["G_absolute"]:+.5f}/'
                          f'{drop["G_relative"]:+.5f}{stability}  matched random abs '
                          f'{p["matched_random"]["G_absolute"]:+.5f}')
    v = report["verdict"]
    print("\n", v["status"], v["recommendation"], v["failed"])
    print(final.file(REPORT), "\nreport SHA-256", final.ref["files"][REPORT],
          "\nmanifest SHA-256", final.sha, flush=True)
