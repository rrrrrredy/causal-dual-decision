"""W1-06B. Compare the archived B0 and two matched repairs on development data only."""

import gc
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import load_file

from . import checkpoint as ck, cpu_diag as diag, data, decision as d, diag_inputs as inputs
from . import evaluate as ev, repair_train, routing, stage_b, train


def _development(root, pins, split, seen):
    # Deliberately bypass the W1-02 report and the W1-06A inventory reader.
    d.need(split in ("calibration", "routing"), "Only original development plans are allowed")
    store = root / "data_w1" / "w1_02"
    pin = pins["plans"][split]
    base, meta = inputs._manifest(store, "plan-" + split, pin)
    selection = data._loads(inputs._read(base, meta, "selection.json"))
    rows, digest = [], hashlib.sha256()
    for i, spec in enumerate(selection["shards"]):
        part = data._Artifact(store, f"work-{split}", {
            "plan": pin[1], "index": i, "input_sha256": spec["input_sha256"]})
        d.need(part.ref and part.ref["files"]["rows.jsonl"] == spec["input_sha256"],
               f"Missing work shard: {split}/{i}")
        raw = part.file("rows.jsonl").read_bytes()
        records = [data._loads(line) for line in raw.splitlines()]
        d.need(spec["index"] == i and [r["id"] for r in records] == spec["ids"], "Work IDs changed")
        rows.extend(records)
        digest.update(raw)
    ids = [r["id"] for r in rows]
    d.need(selection["split"] == split and all(r["split"] == split for r in rows)
           and len(rows) == len(set(ids)) == selection["rows"] == 512
           and digest.hexdigest() == selection["rows_sha256"]
           and data._digest(ids) == selection["ordered_ids_sha256"], f"Wrong {split} work set")
    for key, prior in seen.items():
        values = {r[key] for r in rows}
        d.need(prior.isdisjoint(values), f"{split} {key} overlap")
        prior.update(values)
    return rows


def _archived(root, pins, split, rows):
    """B0 only. Reuse the pinned W1-05 paired predictions, in work order."""
    d.need(split in ("calibration", "routing"), "Not an archived development split")
    store = root / "w1_05"
    base, meta = inputs._manifest(store, "temperatures", pins["temperatures"])
    temps = data._loads(inputs._read(base, meta, "temperatures.json"))
    if split == "calibration":
        parts = list(zip(pins[split], meta["inputs"]["pairs"], strict=True))
        parent = meta["inputs"]["protocol"]
    else:
        parts, parent = pins[split], pins["temperatures"][1]
    pairs = {}
    for i, pin in enumerate(parts):
        directory, shard = inputs._manifest(store, f"{split}/paired-{i:02d}", pin)
        raw = inputs._read(directory, shard, "pairs.jsonl")
        part = [data._loads(line) for line in raw.splitlines()]
        d.need(len(part) == 128 and shard["inputs"]["parent"] == parent
               and [p["id"] for p in part] == shard["inputs"]["ids"], "B0 pairing mismatch")
        pairs.update((p["id"], p) for p in part)
    d.need(len(parts) == 4 and pairs.keys() == {r["id"] for r in rows}, "Incomplete B0 pairs")
    return [pairs[r["id"]] for r in rows], [pin[1] for pin in parts], temps


def _batch(rows, pairs, temps):
    joined = list(zip(rows, pairs, strict=True))
    d.need(len(joined) == 512 and all(r["id"] == p["id"] for r, p in joined), "Pair order mismatch")
    return diag._Batch(joined, temps)


def _raw_wrong(batch, ix):
    if not ix.any():
        return {"n": 0, "mean": None, "p50": None, "ge95": None, "ge99": None}
    top = batch.closed[ix].max(1)
    return {"n": len(top), "mean": top.mean(), "p50": np.median(top),
            "ge95": (top >= .95).mean(), "ge99": (top >= .99).mean()}


def _diagnostics(batch, baseline):
    # Own WW can change with the adapter. Also compare the identical B0 WW cohort.
    d.need(batch.ids == baseline.ids and np.array_equal(batch.y, baseline.y), "B0 cohort mismatch")
    wrong = batch.natural & (batch.closed.argmax(1) != batch.y)
    frozen = baseline.ww
    out = diag._diagnose(batch)
    out["confidence"] = {
        "natural_wrong": _raw_wrong(batch, wrong),
        "natural_WW": _raw_wrong(batch, batch.ww & batch.natural),
        "natural_wrong_ge95_per_all": (wrong & (batch.closed.max(1) >= .95)).mean(),
    }
    out["fixed_B0_WW"] = {
        "n": int(frozen.sum()), "s1_brier": batch.b1[frozen].mean(),
        "s15_brier": batch.b15[frozen].mean(), "gain": (batch.b1 - batch.b15)[frozen].mean(),
        "recovery_vs_B0_s15": (baseline.b15 - batch.b15)[frozen].mean(),
        "corrected": int((frozen & (batch.p15.argmax(1) == batch.y)).sum()),
        "fallbacks": int((frozen & ~batch.natural).sum()),
        "raw_natural_wrong": _raw_wrong(batch, wrong & frozen),
    }
    return out


def _paired_eval(run, root, decoder, sets, pins, cfg, name, ref, baseline):
    def pairs_for(split, parent):
        if name == "B0":
            return _archived(root, pins, split, sets[split])
        pairs, refs = routing._paired(run / name, split, sets[split], decoder, parent)
        return pairs, [r["manifest_sha256"] for r in refs], None

    cal_rows = sets["calibration"]
    pairs, cal_refs, frozen = pairs_for("calibration", ref["manifest_sha256"])
    fit = data._Artifact(run / name, "fit", {"checkpoint": ref["manifest_sha256"], "pairs": cal_refs})
    if not fit.ref:
        if name == "B0":
            temps, pools = frozen, cfg["b0_pools"]
        else:
            temps = routing._fit_t(cal_rows, pairs)
            pools = diag._fit_pools(_batch(cal_rows, pairs, temps))
        fit.publish([("fit.json", ck._json_bytes({"temps": temps, "params": pools}))])
    params = fit.json("fit.json")
    temps = params["temps"]
    cal = _batch(cal_rows, pairs, temps)
    paired, route_refs, _ = pairs_for("routing", fit.sha)
    route = _batch(sets["routing"], paired, temps)
    folds = diag._folds(route.component)
    digests = [data._digest(sorted(set(route.component[folds == i]))) for i in range(diag.FOLDS)]
    d.need(digests == cfg["routing_fold_digests"], "W1-06A component folds changed")
    if name == "B0":
        baseline.update(calibration=cal, routing=route)
    arms = {method: diag._arm(route, method, par, folds) for method, par in params["params"].items()}
    result = {
        "calibration_shards": cal_refs, "routing_shards": route_refs, "fit": fit.ref,
        "temps": temps, "params": params["params"], "folds": digests,
        "calibration": _diagnostics(cal, baseline["calibration"]),
        "routing": _diagnostics(route, baseline["routing"]),
        "arms": arms, "A6": diag._decision(arms),
    }
    if name == "B0":
        # Validate the archived CPU reference before interpreting either new arm.
        check = arms["adaptive_log"]["curves"]["threshold"]["20"]["all"]["calibrated_entropy"]
        d.need(abs(arms["s15"]["summary"]["gain_vs_S1"] + .004714832308749599) < 1e-8
               and abs(check["G_relative"] - .0016959250929777484) < 1e-6,
               "B0 differs from the verified W1-06A diagnostic")
    receipt = data._Artifact(run / name, "diagnostics", {"fit": fit.sha, "pairs": route_refs})
    if not receipt.ref:
        receipt.publish([("diagnostics.json", ck._json_bytes(result))])
    return receipt.json("diagnostics.json"), receipt.ref


def _summary(dev, paired, receipt, checkpoint, stats):
    g2, g5 = dev["g2"], dev["g5"]
    route = paired["routing"]
    all_rows = route["source"]["all"]
    closed = route["confidence"]["natural_wrong"]
    arms = paired["arms"]
    adaptive = arms["adaptive_log"]
    entropy = adaptive["curves"]["threshold"]["20"]["all"]["calibrated_entropy"]
    metrics = {
        "S1_AUROC": all_rows["s1"]["AUROC"], "S15_AUROC": all_rows["s15"]["AUROC"],
        "WW_gain": all_rows["WW"].get("gain"), "fixed_B0_WW_Brier": route["fixed_B0_WW"]["s15_brier"],
        "wrong_raw_top": closed["mean"], "wrong_raw_ge95": closed["ge95"], "wrong_raw_ge99": closed["ge99"],
        "S15_gain": arms["s15"]["summary"]["gain_vs_S1"],
        "adaptive_gain": adaptive["summary"]["gain_vs_S1"],
        "alpha": adaptive["summary"]["natural_alpha"]["mean"],
        "entropy_abs": entropy["G_absolute"], "entropy_rel": entropy["G_relative"],
        "Dev_S1_accuracy": g5["raw_original"]["all"]["B"]["accuracy"],
        "Dev_S1_brier": g5["raw_original"]["all"]["B"]["brier"], "natural": g2["natural_rate"],
    }
    return {
        "checkpoint": checkpoint, "training": stats, "dev_artifact": dev["artifact"],
        "g2": g2, "g5": g5, "diagnostics": receipt, "metrics": metrics,
        "temps": paired["temps"], "params": paired["params"], "A6": paired["A6"],
        "calibration": paired["calibration"], "routing": route,
        "methods": {name: {"summary": arm["summary"], "threshold_20": arm["curves"]["threshold"]["20"],
                           "stability": arm["A6"]} for name, arm in arms.items()},
    }


def _show(report, final):
    print("\n[Dev 512 G5 vs A2 | Dev 256 greedy]")
    print("arm    Acc     ΔAcc     Brier    ΔBrier   Mass    Flip     TVD   G5    closed  W→R/R→W")
    for name, v in report["arms"].items():
        g5, g2 = v["g5"], v["g2"]
        point = g5["raw_original"]["all"]
        z, delta = point["B"], point["delta"]
        change = g2["views"]["s15"]["changes_vs"]["s1"]
        print(f'{name}   {z["accuracy"]:.4f}  {delta["accuracy"]:+.4f}   {z["brier"]:.4f}  '
              f'{delta["brier"]:+.5f}  {z["mass_p50"]:.4f}  {z["eligible_flip"]:.4f}  '
              f'{z["eligible_tvd"]:.4f}  {str(g5["s1_limits_met"]):5} {g2["natural_rate"]:.2%}  '
              f'{change["wrong_to_right"]}/{change["right_to_wrong"]}')
    print("\n[Routing 512] WW ΔB = S1 − S15 | fixed = Brier on original B0 WW | raw = natural wrong")
    print("arm   T1     T2     AUROC 1→15     WW    WW ΔB    fixed    raw avg   ≥95%    ≥99%    S15 ΔB")
    for name, v in report["arms"].items():
        m, t = v["metrics"], v["temps"]
        n = v["routing"]["source"]["all"]["WW"]["n"]
        def show(key, fmt=".4f"):
            return format(m[key], fmt) if m[key] is not None else "n/a"
        print(f'{name}   {t["T1"]:.3f}  {t["T2"]:.3f}  {show("S1_AUROC")}→{show("S15_AUROC")}  '
              f'{n:3}  {show("WW_gain", "+.5f")}  {m["fixed_B0_WW_Brier"]:.5f}  {show("wrong_raw_top")}   '
              f'{show("wrong_raw_ge95", ".1%")}  {show("wrong_raw_ge99", ".1%")}  {m["S15_gain"]:+.5f}')
    print("\n[Adaptive log · OOF @20%] α natural / selected | actual | G_absolute | G_relative | both +")
    for name, v in report["arms"].items():
        arm = v["methods"]["adaptive_log"]
        for gate in ("calibrated_entropy", "gain_classifier"):
            point, st = arm["threshold_20"]["all"][gate], arm["stability"][gate]
            a = st["selected_natural_alpha"]["mean"]
            print(f'{name} {gate:20} {v["metrics"]["alpha"]:.4f} / {format(a, ".4f") if a is not None else "-"} '
                  f'| {point["rate"]:.2%} | {point["G_absolute"]:+.5f} | {point["G_relative"]:+.5f} '
                  f'| {st["dual_positive_folds"]}/5')
        print(f'   adaptive all ΔB={v["metrics"]["adaptive_gain"]:+.5f} | '
              f'closure≥95%={v["g2"]["natural_rate_met"]} | A6 candidates={v["A6"]["candidates"]}')
    print("[W1-06B] Development only | base restored |", final.file("w1_06b_report.json"))
    print("report SHA-256", final.ref["files"]["w1_06b_report.json"])
    print("manifest SHA-256", final.sha, flush=True)


def _evaluate(run, root, decoder, params, rows, prior_report, refs, stats, cfg, b_cfg, pins):
    exp = root / "w1_04" / b_cfg["b_experiment"]
    raw = (exp / "report" / b_cfg["b_report"] / "w1_04_report.json").read_bytes()
    d.need(data._sha(raw) == b_cfg["b_report_sha256"], "Wrong B0 report")
    old = data._loads(raw)
    d.need(old["updates"] == 250 and old["checkpoint"]["manifest_sha256"] == b_cfg["b_manifest_sha256"]
           and old["sampling"]["artifact"]["manifest_sha256"] == cfg["drafts_manifest_sha256"]
           and old["config"]["adapter_sha256"] == cfg["adapter_sha256"], "B0 control mismatch")
    refs["B0"], stats["B0"] = old["checkpoint"], old["training"]
    dev = {"B0": old["validation"]}
    for name in ("B1", "B2"):
        train._copy(params, load_file(str(train._adapter_path(refs[name]))))
        dev[name] = stage_b._validate(run / name, rows, decoder, cfg, refs[name], prior_report)
        print(f'[{name}] Dev limits={dev[name]["g5"]["s1_limits_met"]} | '
              f'closure={dev[name]["g2"]["natural_rate"]:.2%}', flush=True)
    seen = {k: {r[k] for r in rows} for k in ("id", "component")}
    for row in stage_b._work(root, "dev", cfg):
        for key in seen:
            seen[key].add(row[key])
    sets = {s: _development(root, pins, s, seen) for s in ("calibration", "routing")}
    baseline, results = {}, {}
    for name in ("B0", "B1", "B2"):
        if name != "B0":
            train._copy(params, load_file(str(train._adapter_path(refs[name]))))
        print(f"[{name}] old Calibration / Routing component OOF", flush=True)
        paired, receipt = _paired_eval(run, root, decoder, sets, pins, cfg, name, refs[name], baseline)
        results[name] = _summary(dev[name], paired, receipt, refs[name], stats[name])
    return results


def run_w1_06b(model, tokenizer, cfg_path=None, *, model_revision=None):
    """Use the clean resident W1-01 base. Restore it, including RNG, on every exit."""
    path = Path(cfg_path) if cfg_path else Path(__file__).resolve().parents[1] / "configs" / "w1_06b.yaml"
    recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
    original = yaml.safe_load(path.with_name("w1_04.yaml").read_text(encoding="utf-8"))
    b_cfg = yaml.safe_load(path.with_name("w1_05.yaml").read_text(encoding="utf-8"))
    a = yaml.safe_load(path.with_name("w1_06a.yaml").read_text(encoding="utf-8"))
    pins = {s: a[s] for s in ("temperatures", "calibration", "routing")}
    pins["plans"] = {s: a["plans"][s] for s in ("calibration", "routing")}
    cfg = {**original, **recipe, "b_adapter_sha256": b_cfg["b_adapter_sha256"]}
    d.need(500 <= cfg["on_policy_prompts"] <= 1000 and 0 < cfg["on_policy_target"] < 250
           and cfg["lambda_brier"] == .5 and cfg["checkpoint_every"] > 0
           and (cfg["w1"], cfg["wd"], cfg["w2"], cfg["g2_rows"]) == (1., .5, .5, 256)
           and cfg["adapter_sha256"] == b_cfg["a2_adapter_sha256"]
           and all(cfg[k] == b_cfg[k] for k in ("root", "model_revision", "tokenizer_sha256",
                                                "decode_batch", "decode_tokens", "decode_pad")),
           "Inconsistent frozen training or decoding settings")
    store = data._drive(Path(cfg["root"]) / "w1_06b")
    root = store.parent
    ev.check_base(model, tokenizer, cfg)
    identity = data._model_identity(model, tokenizer, model_revision)
    d.need(identity["model_revision"] == cfg["model_revision"]
           and identity["tokenizer_sha256"] == cfg["tokenizer_sha256"], "Expected W1-04 base")
    params = train._adapters(model)
    decoder = routing._Decoder(model, tokenizer, cfg)
    d.need(not torch.is_inference_mode_enabled() and not decoder.text.is_activation_checkpointing
           and not getattr(decoder.text, "_require_grads_hooks", None)
           and all(p.dtype == torch.bfloat16 for p in params.values()), "Expected clean BF16 adapters")
    code = {name: ck.sha256_file(Path(__file__).with_name(name)) for name in (
        "stage_b_fix.py", "repair_train.py", "routing.py", "cpu_diag.py", "diag_inputs.py",
        "stage_b.py", "drafts.py", "train.py", "objectives.py", "data.py", "decision.py",
        "diagnostics.py", "evaluate.py", "checkpoint.py")}
    d.need(all(code[k] == v for k, v in cfg["diagnostic_code"].items()), "W1-06A source mismatch")
    binding = {"config": cfg, "model": identity, "source_sha256": code, "development_pins": pins,
               "B0": {k: v for k, v in b_cfg.items() if k.startswith("b_")}}
    run = store / data._digest(binding)
    final = data._Artifact(run, "report", {"experiment": run.name})
    print("[W1-06B]", run, flush=True)
    if final.ref:
        result = final.json("w1_06b_report.json")
        _show(result, final)
        return result

    a2, prior = stage_b._reference(root, cfg)
    b0 = routing._stage_b(root, b_cfg)
    exp = root / "w1_04" / b_cfg["b_experiment"]
    rows = stage_b._work(root, "train", cfg)
    saved = {k: p.detach().cpu().contiguous() for k, p in params.items()}
    rng = train._rng()
    refs, stats = {}, {}
    begin = time.monotonic()
    try:
        with torch.autocast(device_type="cuda", enabled=False):
            steps, selection = repair_train.prepare(run, exp, rows, decoder, cfg, params, b0)
            plan = run / selection["plan"]["manifest_sha256"]
            for name, lam in (("B1", 0.), ("B2", cfg["lambda_brier"])):
                gc.collect()
                torch.cuda.empty_cache()
                with torch.enable_grad():
                    refs[name], stats[name] = repair_train.fit(plan / name, decoder, params, a2, steps, cfg, lam)
            # Do not open development examples until BOTH training arms are committed.
            del steps
            gc.collect()
            torch.cuda.empty_cache()
            with torch.no_grad():
                arms = _evaluate(run, root, decoder, params, rows, prior, refs, stats, cfg, b_cfg, pins)
    finally:
        model.eval()
        model.zero_grad(set_to_none=True)
        train._copy(params, saved)
        train._set_rng(rng)
        gc.collect()
        torch.cuda.empty_cache()
        d.need(all(p.requires_grad and torch.equal(p.detach().cpu(), saved[k]) for k, p in params.items()),
               "Base adapter restoration failed")
    differences = {}
    for left, right in (("B1", "B0"), ("B2", "B1"), ("B2", "B0")):
        a_metrics, b_metrics = arms[left]["metrics"], arms[right]["metrics"]
        differences[f"{left}-{right}"] = {
            k: v - b_metrics[k] if v is not None and b_metrics[k] is not None else None
            for k, v in a_metrics.items()}
    result = {
        "stage": "W1-06B", "scope": "4B development only", "schema": 1, **binding,
        "selection": selection, "arms": arms, "differences": differences, "restored": True,
        "elapsed_this_session_s": time.monotonic() - begin,
        "protocol": {"updates": 250, "per_step": {"anchors": 12, "positive": 3, "negative": 1},
                     "loss": "S1/16 + 0.5*sum(positive token means)/3 + 0.5*(S15 CE + lambda*Brier)/4",
                     "lambda": {"B1": 0., "B2": cfg["lambda_brier"]},
                     "negative": "B0 raw soft gain <= 0. No draft CE. Decision gradients through context.",
                     "G5": "Raw Dev 512 vs A2. Also report mass and eligible symmetry.",
                     "closure": "Raw Dev first 256, greedy <=64 with fallback.",
                     "paired": "Old Calibration and Routing only. No new acceptance verdict."},
    }
    final.publish([("w1_06b_report.json", ck._json_bytes(result))])
    _show(result, final)
    return result
