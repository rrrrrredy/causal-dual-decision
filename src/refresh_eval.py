"""Refresh step 100 only. Source-fitted temperatures and full-policy parent comparisons."""

import numpy as np

from . import checkpoint as ck, cpu_diag as diag, data, diag_inputs, drafts, gate_diag as gate
from . import oracle_diag as oracle, oracle_inputs as history, scale_eval as scale, stage_b, stage_b_fix as fix
from .decision import need

REPORT = "w1_06b_refresh_sft_report.json"
ARM = "B2-scale-refresh"
RAW = {"T1": 1., "T2": 1.}


class Decoder(drafts.Decoder):
    def trajectory(self, block, policy):
        # The original development predictor did not save empty. Fork it at the same P.
        need(policy is None, "Refresh accepts only original development predictions")
        records = self.dev(block)
        for p, (_, ids) in zip(records, block, strict=True):
            p["prompt_len"] = len(ids)
            p["tokens"] = len(self.ctl.opening) + len(p["body"]) + len(self.ctl.closing)
        return records


def _parent(root, cfg, work, index):
    folder = root / "w1_06b_scale" / cfg["scale_experiment"]
    base, meta = diag_inputs._manifest(folder, "report", cfg["parent_report"])
    need(meta["files"][scale.REPORT] == cfg["parent_report_sha256"], "Unexpected parent report")
    report = data._loads(diag_inputs._read(base, meta, scale.REPORT))
    parent = report["arms"][scale.SCALE]
    checkpoint = parent["checkpoint"]
    need(report["index"] == index and checkpoint["manifest_sha256"] == cfg["scale_checkpoint"][1]
         and checkpoint["files"]["adapter.safetensors"] == cfg["parent_adapter_sha256"],
         "Parent checkpoint, UID order, components or folds changed")
    pair_refs, pairs = parent["paired"], {}
    for split in history.SPLITS:
        bound = checkpoint["manifest_sha256"] if split == "calibration" else pair_refs["fit"]["manifest_sha256"]
        pins = []
        for i, sha in enumerate(pair_refs[split]):
            directory = folder / split / f"paired-{i:02d}"
            matches = [p.parent.name for p in directory.glob("*/manifest.json") if ck.sha256_file(p) == sha]
            need(len(matches) == 1, f"Missing archived {split} pair manifest {i}")
            pins.append([matches[0], sha])
        pairs[split] = history._pairs(folder, split, work[split], pins, bound)
    return parent, pairs


def _retention(parent, current):
    groups = {}
    for name in ("all", "Mapika", "other"):
        a, b = (arm["g5"]["raw_original"][name]["B"] for arm in (parent, current))
        groups[name] = {"parent": a, "new": b,
                        "delta": {k: b[k] - a[k] for k in a if None not in (b[k], a[k])}}
    delta = groups["all"]["delta"]
    prior, new = parent["g2"]["views"], current["g2"]["views"]
    after = new["s15"]["hard_brier"]
    return {"raw_original": groups, "s1_limits_met": delta["accuracy"] >= -.01 and delta["brier"] <= .005,
            "dev256_raw": {"G_fixed": prior["s1"]["hard_brier"] - after,
                           "G_self": new["s1"]["hard_brier"] - after,
                           "greedy_minus_empty": new["empty"]["hard_brier"] - after}}


def _comparison(old, new, pairs, t2):
    need(old.ids == new.ids and np.array_equal(old.y, new.y) and np.array_equal(old.k, new.k),
         "Cannot pair parent and new rows")
    empty = np.zeros_like(new.hard)
    for i, p in enumerate(pairs):
        empty[i, :new.k[i]] = p["empty"]
    need(np.isfinite(empty).all() and np.allclose(empty.sum(1), 1., atol=2e-5), "Bad empty readout")
    empty = diag._scale(empty, new.k, t2)
    losses = {}
    for key, target in (("hard", new.hard), ("soft", new.q)):
        losses[key] = tuple(diag._brier(p, target) for p in (old.p1, new.p1, new.p15, empty))

    def summary(mask):
        n = int(mask.sum())
        if not n:
            return {"n": 0}
        result = {"n": n, "new_fallbacks": int((mask & ~new.natural).sum()),
                  "new_correct": int((mask & (new.p15.argmax(1) == new.y)).sum())}
        for key, (base, direct, thought, blank) in losses.items():
            parent15 = old.b15 if key == "hard" else diag._brier(old.p15, old.q)
            result[key] = {"parent_s1": base[mask].mean(), "new_s1": direct[mask].mean(),
                           "parent_s15": parent15[mask].mean(), "new_s15": thought[mask].mean(),
                           "G_fixed": (base - thought)[mask].mean(), "G_self": (direct - thought)[mask].mean(),
                           "greedy_minus_empty": (blank - thought)[mask].mean(),
                           "s15_recovery": (parent15 - thought)[mask].mean()}
        return result

    wrong = new.natural & (new.closed.argmax(1) != new.y)
    return losses, {"all": summary(new.groups["all"]), "fixed_scale_WW": summary(old.ww),
                    "fixed_scale_natural_WW": summary(old.ww & old.natural), "own_WW": summary(new.ww),
                    "raw_wrong": fix._raw_wrong(new, wrong), "health": diag._diagnose(new)}


def _policy(losses, z, weights):
    result = {}
    for key, (base, direct, thought, _) in losses.items():
        # Non-routed rows AND failed upgrades use the new S1, never the parent's S1.
        policy = np.where(z, thought, direct)
        fixed, own = base - policy, direct - policy
        delta = (direct - base).mean()
        need(abs(own.mean() - fixed.mean() - delta) < 1e-10, "Inconsistent S1 drift")
        result[key] = {"policy_brier": policy.mean(), "G_fixed": fixed.mean(), "G_self": own.mean(),
                       "s1_drift": delta, "selected_G_fixed": fixed[z].mean() if z.any() else None,
                       "selected_G_self": own[z].mean() if z.any() else None}
        if weights is not None and key == "hard":
            result[key]["ci95_fixed"] = oracle._ci(weights @ fixed)
    return result


def _references(views, work, parent, old_pairs, new_pairs, weights):
    # Independent fits on the same source. Reverse transfer never fits on Calibration.
    prior = {s: gate._fit_source(work[s], old_pairs[s]) for s in history.SPLITS}
    for key, view in views.items():
        source, target = (("routing", "calibration") if key == "routing_to_calibration"
                          else ("calibration", "routing"))
        t0, t = prior[source], view["temperatures"]
        old_view = parent["views"][key]
        need(all(abs(t0[k] - old_view["temperatures"][k]) < 1e-9 for k in t0),
             "Parent temperature replay mismatch")
        view["temperature_source"] = source
        view["parent_temperatures"] = t0
        view["health"] = {}
        for mode, before, after in (("raw", RAW, RAW), ("calibrated", t0, t)):
            old = scale._batch(work[target], old_pairs[target], before)
            new = scale._batch(work[target], new_pairs[target], after)
            if mode == "calibrated":
                need(abs(old.b1.mean() - old_view["s1_brier"]) < 1e-9, "Misaligned parent S1")
            losses, view["health"][mode] = _comparison(old, new, new_pairs[target], after["T2"])
            for name, policy in view["gates"].items():
                for method, budget in scale.COLUMNS:
                    p = policy[method][budget]
                    z = np.zeros(len(new.y), bool)
                    z[p["selected_indices"]] = True
                    draws = weights[target] if name == "duel" and budget == "stress" else None
                    p[mode] = _policy(losses, z, draws)
                    if mode == "calibrated":
                        need(abs(p[mode]["hard"]["G_self"] - p["G_absolute"]) < 1e-10,
                             "Gate and full-policy accounting disagree")


def _verdict(arm):
    prior = scale._verdict(arm)
    original = prior["checks"]
    need(len(original) == 13, "Original development checks changed")
    guards = {"parent_G5": arm["parent_retention"]["s1_limits_met"]}
    for key, view in arm["views"].items():
        policy = view["gates"]["duel"]["threshold"]["stress"]["calibrated"]["hard"]
        guards[key + "_fixed"] = bool(policy["G_fixed"] > 0)
    passed = all(original.values()) and all(guards.values())
    return {"status": "GREEN" if passed else ("YELLOW" if prior["gain_only"] else "RED"),
            "original_status": prior["status"], "checks": original, "parent_checks": guards,
            "failed": [k for k, ok in {**original, **guards}.items() if not ok],
            "recommendation": ("建议冻结第 100 步与 duel，等待独立终审授权。" if passed else
                               "保留父模型，复核失败项。未触发任何后续实验。")}


def evaluate(run, root, decoder, rows, ref):
    cfg = decoder.cfg
    old_dev = root / "w1_03" / cfg["experiment"] / "report" / cfg["report_dir"]
    dev = stage_b._validate(run, rows, decoder, cfg, ref, old_dev)
    lock = gate._locks()
    project, pins, work = history.load_work()
    need(root == project and pins["report_sha256"] == lock["report_sha256"], "Changed development plans")
    index, weights, folds = scale._design(work, pins)
    parent, archived = _parent(root, cfg, work, index)
    batches, pairs, temps, artifacts = scale._predict(run, root, rows, decoder, work, pins, ref)
    ratios = {20: (1, 5), "stress": tuple(cfg["stress_rank"])}
    views = scale._views(work, pairs, batches, temps, folds, weights, ratios, None)
    _references(views, work, parent, archived, pairs, weights)
    arm = {"checkpoint": ref, "temps": temps, "g5": dev["g5"], "g2": dev["g2"],
           "parent_retention": _retention(parent, dev), "paired": artifacts, "views": views}
    return {"index": index, "dev_artifact": dev["artifact"], "arm": arm,
            "parent_duel": {k: v["gates"]["duel"]["threshold"]["stress"] for k, v in parent["views"].items()},
            "verdict": _verdict(arm),
            "protocol": {"primary": "step 100, raw duel, unpooled, threshold floor(n_source * 86/512)",
                         "development": "original Dev and original Calibration/Routing only",
                         "raw": "same actions, T1=T2=1", "empty": "new T2 applied to empty comparison",
                         "fixed": "mean(parent S1 loss - new policy loss), including all non-upgrades",
                         "self": "mean(new S1 loss - new policy loss), nonclosure falls back to new S1",
                         "fixed_scale_WW": "parent WW after fallback, natural subset also shown",
                         "bootstrap": "2000 paired component draws, fixed fits and actions",
                         "controls": list(scale.GATES[1:]), "independent_evaluation_started": False}}


def show(report, receipt):
    a, v = report["arm"], report["verdict"]
    sel = report["selection"]["audit"]
    print(f'P_A={sel["P_A"]}, P_B={sel["P_B"]}, union={sel["P_union"]}, P ∩ N100={sel["P_in_N100"]}, '
          f'released={len(sel["released"])} | positive {sel["positive_sources"]}')
    print("Negative counts", sel["negative_by_source"])
    print("\nDev S1              Accuracy    Brier    Mass    Flip    TVD")
    for group, row in a["parent_retention"]["raw_original"].items():
        for key in ("parent", "new"):
            b = row[key]
            print(f'{group+"/"+key:19} {b["accuracy"]:.4f}    {b["brier"]:.4f}  {b["mass_p50"]:.4f}  '
                  f'{b["eligible_flip"]:.4f}  {b["eligible_tvd"]:.4f}')
    changes = a["g2"]["views"]["s15"]["changes_vs"]["s1"]
    print(f'Dev256 closed={a["g2"]["natural_rate"]:.2%} WR/RW={changes["wrong_to_right"]}/'
          f'{changes["right_to_wrong"]}', a["parent_retention"]["dev256_raw"])
    for key in gate.VIEWS:
        view = a["views"][key]
        print(f'\n{key}  parent / new T1={view["parent_temperatures"]["T1"]:.4f}/'
              f'{view["temperatures"]["T1"]:.4f}    T2={view["temperatures"]["T2"]:.4f}')
        for mode, h in view["health"].items():
            total = h["all"]["hard"]
            ww = h["fixed_scale_WW"]["hard"]
            print(f'{mode:10} full fixed/self={total["G_fixed"]:+.5f}/{total["G_self"]:+.5f}  '
                  f'greedy-empty={total["greedy_minus_empty"]:+.5f}  '
                  f'fixed WW={ww["parent_s15"]:.5f} → {ww["new_s15"]:.5f}')
        print("gate                    k   G_self / G_relative   nominal | exact | stress     stress G_fixed")
        for name in scale.GATES:
            g = view["gates"][name]
            points = [g[method][budget] for method, budget in scale.COLUMNS]
            cells = [f'{p["upgrades"]:3} {p["G_absolute"]:+.5f}/{p["G_relative"]:+.5f}' for p in points]
            print(f'{name:20} ' + " | ".join(cells) + f'  {points[-1]["calibrated"]["hard"]["G_fixed"]:+.5f}')
        p = view["gates"]["duel"]["threshold"]["stress"]
        raw = p["raw"]["hard"]
        print(f'duel stress {p["rate"]:.2%} raw fixed/self={raw["G_fixed"]:+.5f}/{raw["G_self"]:+.5f} '
              f'random={p["matched_random"]["G_absolute"]:+.5f} rel CI={p["ci95"]["G_relative"]}')
        drop = p["drop_largest_positive_component"]
        stable = f'  folds={p["dual_positive_folds"]}/5' if "dual_positive_folds" in p else ""
        print(f'drop max self/relative={drop["G_absolute"]:+.5f}/{drop["G_relative"]:+.5f}{stable}')
    print(f'\nOriginal {sum(v["checks"].values())}/13, parent {sum(v["parent_checks"].values())}/4')
    print(v["status"], v["recommendation"], v["failed"])
    print(receipt.file(REPORT), "\nreport SHA-256", receipt.ref["files"][REPORT],
          "\nmanifest SHA-256", receipt.sha, flush=True)
