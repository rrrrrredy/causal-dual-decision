"""Colab W1-06B-Refresh-SFT. One short update from the frozen step-800 adapter."""

import gc
import time
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

from . import checkpoint as ck, data, evaluate as ev, refresh_diag, refresh_eval, refresh_pool
from . import repair_train, scale_eval, train
from .decision import need


def _config(path):
    def read(name):
        return yaml.safe_load(path.with_name(name).read_text(encoding="utf-8"))

    prior = refresh_diag._config(path.with_name("w1_06b_refresh_diag.yaml"))
    cfg = {**read("w1_04.yaml"), **read(path.name)}
    for key in ("pool", "scale_experiment", "plan", "scale_checkpoint"):
        cfg[key] = prior[key]
    need((cfg["updates"], cfg["learning_rate"], cfg["warmup_updates"], cfg["checkpoint_every"],
          cfg["max_grad_norm"], cfg["w1"], cfg["wd"], cfg["w2"], cfg["lambda_brier"], cfg["s1_kl"])
         == (100, 5e-6, 3, 50, 1., 1., .5, .5, .5, .5), "Frozen Refresh recipe changed")
    need(cfg["negative_targets"] == {"moderate_wrong_up_WW": 50, "RW": 25, "other_high_entropy_WW": 25}
         and (cfg["seed"], cfg["selection_seed"], cfg["max_tokens"], cfg["g2_rows"],
              cfg["primary"], cfg["stress_rank"]) == (42, 62019, 2048, 256, "duel", [86, 512]),
         "Frozen selection or evaluation changed")
    return cfg


def run_w1_06b_refresh_sft(model, tokenizer, cfg_path=None, *, model_revision=None):
    here = Path(__file__).resolve().parent
    path = Path(cfg_path) if cfg_path else here.parent / "configs" / "w1_06b_refresh_sft.yaml"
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
    code = {name: ck.sha256_file(here / name) for name in (
        "refresh_sft.py", "refresh_pool.py", "refresh_eval.py", "refresh_diag.py", "refresh_metrics.py",
        "scale_train.py", "scale_eval.py", "stage_b.py", "stage_b_fix.py", "repair_train.py",
        "routing.py", "gate_diag.py", "oracle_inputs.py", "oracle_diag.py", "cpu_diag.py", "diag_inputs.py",
        "drafts.py", "decision.py", "diagnostics.py", "evaluate.py", "train.py", "objectives.py",
        "data.py", "checkpoint.py")}
    binding = {"config": cfg, "source_sha256": code, "model": identity,
               "development_pins": {n: ck.sha256_file(here.parent / "configs" / n)
                                    for n in ("w1_06b_oracle.yaml", "w1_06b_gate.yaml")}}
    final = data._Artifact(root, "w1_06b_refresh_sft", binding)
    run = final.base
    print("[W1-06B-Refresh-SFT]", run, flush=True)
    if final.ref:
        report = final.json(refresh_eval.REPORT)
        refresh_eval.show(report, final)
        return report

    folder = root / "w1_06b_scale" / cfg["scale_experiment"] / cfg["plan"][1]
    parent, sha = refresh_diag._adapter(folder, scale_eval.SCALE, 800, cfg["scale_checkpoint"])
    need(sha == cfg["parent_adapter_sha256"], "Wrong parent adapter")
    saved = {k: p.detach().cpu().contiguous() for k, p in params.items()}
    rng = train._rng()
    started = time.monotonic()
    try:
        with torch.autocast(device_type="cuda", enabled=False):
            rows, steps, logp0, selection = refresh_pool.prepare(run, root, decoder, params, parent)
            destination = run / selection["training_id"] / refresh_eval.ARM
            gc.collect()
            torch.cuda.empty_cache()
            # Only an interrupted Refresh run can supply optimizer state. Never open step-800 resume.pt.
            with torch.enable_grad():
                ref, stats = repair_train.fit(destination, decoder, params, parent, steps, cfg,
                                              cfg["lambda_brier"], logp0=logp0)
            del steps, logp0
            gc.collect()
            torch.cuda.empty_cache()
            adapter = train._adapter_path(ref)
            need(adapter.parent.parent == destination and adapter.parent.name.startswith("0100-")
                 and [s["step"] for s in stats] == list(range(1, 101)), "Only step 100 may enter development")
            with torch.no_grad():
                train._copy(params, load_file(str(adapter), device="cpu"))
                results = refresh_eval.evaluate(run, root, decoder, rows, ref)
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

    report = {"stage": "W1-06B-Refresh-SFT", "schema": 1, "run_id": run.name, **binding,
              "selection": selection, "training": stats, "checkpoint": ref,
              "restored_tensors": len(saved), **results}
    final.publish([(refresh_eval.REPORT, ck._json_bytes(report))])
    print(f"[W1-06B-Refresh-SFT] this session {(time.monotonic()-started)/60:.1f} min")
    refresh_eval.show(report, final)
    return report
