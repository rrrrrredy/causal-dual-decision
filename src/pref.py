"""W1-06B-Pref. Single-arm native preference experiment for Colab."""

import gc
import time
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

from . import checkpoint as ck, data, evaluate as ev, native_p_diag as native
from . import pref_eval, pref_pool, pref_train, refresh_diag, refresh_eval, refresh_sft, scale_eval, train
from .decision import need

REPORT = "w1_06b_pref_report.json"


def _config(path):
    cfg = refresh_sft._config(path.with_name("w1_06b_refresh_sft.yaml"))
    for k in ("selection_seed", "negative_targets", "wd", "attempts", "min_drafts", "target_drafts"):
        cfg.pop(k)
    cfg.update(native._config(path.with_name("w1_06b_native_p_diag.yaml")))
    cfg.update(yaml.safe_load(path.read_text(encoding="utf-8")))
    need((cfg["mining_seed"], cfg["plan_seed"], cfg["mining_counts"], cfg["part_size"],
          cfg["pairs"], cfg["guards"], cfg["anchors"]) == (62023, 62024, [2048, 2560, 3072], 128, 128, 64, 704),
         "Screening protocol changed")
    need((cfg["updates"], cfg["learning_rate"], cfg["warmup_updates"], cfg["checkpoint_every"],
          cfg["max_grad_norm"], cfg["beta"], cfg["w1"], cfg["w2"], cfg["w_pref"], cfg["w_pos"],
          cfg["lambda_brier"], cfg["s1_kl"]) == (64, 3e-6, 3, 32, 1., 2., 1., .5, .25, .25, .5, .5),
         "Preference protocol changed")
    need((cfg["primary"], cfg["stress_rank"], cfg["g2_rows"], cfg["mechanism_seed"], cfg["greedy_floor"],
          cfg["gap_denominator"]) == ("duel", [86, 512], 256, 62025, .005, .0218161931),
         "Evaluation protocol changed")
    return cfg


def _recommend(verdict, review, cfg):
    # Mechanism attribution is separate from the unchanged 17-check development verdict.
    paired = review["paired"]
    greedy = paired["y"]["G_greedy"]
    evidence = {"hard_greedy": greedy["mean"] >= cfg["greedy_floor"],
                "hard_lower95": greedy["ci95"][0] > 0,
                "soft_greedy": paired["q"]["G_greedy"]["mean"] > 0,
                "beats_empty": all(paired[k][m]["mean"] > 0 for k in ("q", "y")
                                   for m in ("G_empty", "G_own_empty"))}
    rank = review["ranking"]
    verified = [k for k in ("strong", "draws_only") if rank[k]["significant_drop"]]
    if verdict["status"] == "GREEN" and all(evidence.values()):
        action = "W1-07_REVIEW"
        message = "仅建议申请独立验收，未打开任何新分区。"
    elif all(review["thin_oracle_checks"].values()):
        action = "A2_REVIEW"
        message = "保留父模型。先排查采样多样性，再评审更长预算或强教师对照。"
    else:
        action = "A3_STOP"
        message = "保留父模型，收束当前 4B、64 Token 训练。"
    return {"action": action, "message": message, "greedy_evidence": evidence, "ranking_holm_drops": verified,
            "automatic_next_stage": False, "additional_training": False}


def _show(report, receipt):
    a, v, m = report["arm"], report["verdict"], report["mechanism"]
    audit = report["selection"]["audit"]
    print("Train", audit["rounds"], audit["roles"], "overlap", audit["overlap"])
    for key in ("online_pre_update", "final_vs_parent"):
        row = report["monitor"][key]
        print(key, {k: z for k, z in row.items() if k != "paired_changes"})
    print("Dev", a["parent_retention"]["raw_original"]["all"], "closure", a["g2"]["natural_rate"])
    for view, info in a["views"].items():
        print(view, "  k, absolute / relative       nominal 20% | exact 20% | stress       stress fixed")
        for gate in scale_eval.GATES:
            points = [info["gates"][gate][mode][budget] for mode, budget in scale_eval.COLUMNS]
            cells = [f'{p["upgrades"]:3} {p["G_absolute"]:+.5f}/{p["G_relative"]:+.5f}' for p in points]
            print(f'{gate:20}', " | ".join(cells), f'{points[-1]["calibrated"]["hard"]["G_fixed"]:+.5f}')
    for label, row in m["paired"].items():
        print(f'Native-P {label}', {k: round(z["mean"], 6) for k, z in row.items() if "mean" in z})
    for key in ("G_greedy", "G_empty", "GapClosure", "G_generation", "G_reader", "G_joint"):
        print(key, m["paired"]["y"][key])
    for key, row in m["ranking"].items():
        print(f'{key} {row["old"]}/{row["n"]} -> {row["new"]}/{row["n"]}', "Holm", row.get("p_holm"))
    print(f'{v["status"]}  {17-len(v["failed"])}/17', v["failed"], report["next_step"])
    print(receipt.file(REPORT), "\nreport SHA-256", receipt.ref["files"][REPORT],
          "\nmanifest SHA-256", receipt.sha, flush=True)


def run_w1_06b_pref(model, tokenizer, cfg_path=None, *, model_revision=None):
    here = Path(__file__).resolve().parent
    path = Path(cfg_path) if cfg_path else here.parent / "configs" / "w1_06b_pref.yaml"
    cfg = _config(path)
    root = data._drive(Path(cfg["root"]))
    ev.check_base(model, tokenizer, cfg)
    identity = data._model_identity(model, tokenizer, model_revision)
    need(all(identity[k] == cfg[k] for k in ("model_revision", "tokenizer_sha256")), "Wrong base")
    params = train._adapters(model)
    decoder = refresh_eval.Decoder(model, tokenizer, cfg)
    need(len(params) == 400 and all(p.dtype == torch.bfloat16 for p in params.values())
         and not torch.is_inference_mode_enabled() and not decoder.text.is_activation_checkpointing
         and not getattr(decoder.text, "_require_grads_hooks", None), "Expected clean smoke adapters")
    code = {p.name: ck.sha256_file(p) for p in sorted(here.glob("*.py"))}
    binding = {"config": cfg, "source_sha256": code, "model": identity,
               "development_pins": {n: ck.sha256_file(here.parent / "configs" / n)
                                    for n in ("w1_06b_oracle.yaml", "w1_06b_gate.yaml")}}
    final = data._Artifact(root, "w1_06b_pref", binding)
    run = final.base
    print("[W1-06B-Pref]", run, flush=True)
    if final.ref:
        report = final.json(REPORT)
        _show(report, final)
        return report

    folder, prior = pref_pool.pinned_native(root, cfg)
    scale = root / "w1_06b_scale" / cfg["scale_experiment"] / cfg["plan"][1]
    parent, sha = refresh_diag._adapter(scale, scale_eval.SCALE, 800, cfg["scale_checkpoint"])
    need(sha == cfg["parent_adapter_sha256"], "Wrong parent adapter")
    saved = {k: p.detach().cpu().contiguous() for k, p in params.items()}
    rng = train._rng()
    started = time.monotonic()
    try:
        with torch.autocast(device_type="cuda", enabled=False):
            with torch.no_grad():
                train._copy(params, load_file(str(parent), device="cpu"))
                selected, selection = pref_pool.prepare(run, root, decoder, prior)
                steps = pref_train.schedule(decoder, selected)
                frozen = pref_train.references(run, decoder, steps, selection)
            destination = run / selection["training_id"] / "B2-scale-pref"
            gc.collect()
            torch.cuda.empty_cache()
            with torch.enable_grad():
                ref, stats = pref_train.fit(destination, decoder, params, parent, steps, cfg, frozen)
            adapter = train._adapter_path(ref)
            need(adapter.parent.parent == destination and adapter.parent.name.startswith("0064-")
                 and [s["step"] for s in stats] == list(range(1, 65)), "Only step 64 is eligible")
            gc.collect()
            torch.cuda.empty_cache()
            with torch.no_grad():
                train._copy(params, load_file(str(adapter), device="cpu"))
                monitor = pref_train.monitoring(run, decoder, ref, steps, frozen, stats)
                dev = data._Artifact(run, "development", {"checkpoint": ref["manifest_sha256"]})
                if not dev.ref:
                    results = refresh_eval.evaluate(run, root, decoder, [x["row"] for x in selected], ref)
                    results["protocol"]["primary"] = "step 64, raw duel, unpooled, threshold floor(n_source * 86/512)"
                    # Keep all 17 checks. The previous experiment's step-100 advice does not apply.
                    results["verdict"].pop("recommendation")
                    dev.publish([("development.json", ck._json_bytes(results))])
                results = dev.json("development.json")
                verdict = results["verdict"]
                need(len(verdict["checks"]) == 13 and len(verdict["parent_checks"]) == 4,
                     "Expected the unchanged 17 development gates")
                mechanism = pref_eval.review(run, folder, prior, decoder, params, parent, ref)
    finally:
        model.eval()
        model.zero_grad(set_to_none=True)
        train._copy(params, saved)
        train._set_rng(rng)
        gc.collect()
        torch.cuda.empty_cache()
        need(all(p.requires_grad and p.grad is None and torch.equal(p.detach().cpu(), saved[k])
                 for k, p in params.items()), "Adapter restoration failed")
        ev.check_base(model, tokenizer, cfg)
        print("[restore] clean base, 400/400 tensors verified", flush=True)

    advice = _recommend(verdict, mechanism, cfg)
    verdict["recommendation"] = advice["message"]
    report = {"stage": "W1-06B-Pref", "schema": 1, "run_id": run.name, **binding,
              "selection": selection, "training": stats, "monitor": monitor, "checkpoint": ref,
              "restored_tensors": len(saved), "development": dev.ref, **results, "mechanism": mechanism,
              "next_step": advice}
    final.publish([(REPORT, ck._json_bytes(report))])
    print(f"[W1-06B-Pref] this session {(time.monotonic()-started)/60:.1f} min")
    _show(report, final)
    return report
