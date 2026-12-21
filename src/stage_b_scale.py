"""Colab entry point. Nested 4B Stage B from A2 with a single final checkpoint."""

import gc
import time
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

from . import checkpoint as ck, data, decision as d, evaluate as ev, repair_train, routing
from . import scale_eval, scale_train, stage_b, train


def _config(path):
    base, b0, recipe = (yaml.safe_load(p.read_text(encoding="utf-8")) for p in
                        (path.with_name("w1_04.yaml"), path.with_name("w1_05.yaml"), path))
    cfg = {**base, **recipe}
    for key in ("b_experiment", "b_run", "b_manifest_sha256", "b_adapter_sha256"):
        cfg[key] = b0[key]
    d.need(cfg["adapter_sha256"] == b0["a2_adapter_sha256"] and
           all(cfg[k] == b0[k] for k in ("root", "model_revision", "tokenizer_sha256",
                                         "decode_batch", "decode_pad", "decode_tokens")),
           "Inconsistent Stage B parents")
    d.need((cfg["updates"], cfg["warmup_updates"], cfg["learning_rate"], cfg["checkpoint_every"])
           == (800, 25, 2e-5, 100)
           and (cfg["w1"], cfg["wd"], cfg["w2"], cfg["lambda_brier"]) == (1., .5, .5, .5)
           and (cfg["g2_rows"], cfg["primary"], cfg["stress_rank"]) == (256, "duel", [86, 512])
           and (cfg["seed"], cfg["shard_size"], cfg["negative_prompts"]) == (42, 160, 1600),
           "Prespecified scale protocol changed")
    return cfg


def _b0(root, cfg):
    # Verify the snapshot directly. The W1-04 Dev report is not an input to mining.
    exp = root / "w1_04" / cfg["b_experiment"]
    marker = exp / "B" / cfg["b_run"] / ck.MANIFEST
    ref = ck.verify_manifest(marker, cfg["b_manifest_sha256"])
    meta = data._loads(marker.read_bytes())
    d.need(meta["experiment"] == exp.name and meta["step"] == 250 and meta["arm"] == "B"
           and ref["files"]["adapter.safetensors"] == cfg["b_adapter_sha256"], "Expected B0 step 250")
    return train._adapter_path(ref)


def run_w1_06b_scale(model, tokenizer, cfg_path=None, *, model_revision=None):
    """Reuse a clean W1-01 model, or the one created by the single-cell A100 notebook."""
    here = Path(__file__).resolve().parent
    path = Path(cfg_path) if cfg_path else here.parent / "configs" / "w1_06b_scale.yaml"
    cfg = _config(path)
    store = data._drive(Path(cfg["root"]) / "w1_06b_scale")
    root = store.parent
    ev.check_base(model, tokenizer, cfg)
    identity = data._model_identity(model, tokenizer, model_revision)
    d.need(all(identity[k] == cfg[k] for k in ("model_revision", "tokenizer_sha256")),
           "Wrong base or tokenizer")
    params = train._adapters(model)
    decoder = routing._Decoder(model, tokenizer, cfg)
    d.need(not torch.is_inference_mode_enabled() and not decoder.text.is_activation_checkpointing
           and not getattr(decoder.text, "_require_grads_hooks", None)
           and all(p.dtype == torch.bfloat16 for p in params.values()), "Need clean BF16 smoke adapters")
    code = {name: ck.sha256_file(here / name) for name in (
        "stage_b_scale.py", "scale_train.py", "scale_eval.py", "gate_diag.py",
        "stage_b_fix.py", "repair_train.py", "stage_b.py", "drafts.py", "train.py", "routing.py",
        "cpu_diag.py", "diag_inputs.py", "oracle_inputs.py", "oracle_diag.py", "objectives.py",
        "data.py", "decision.py", "diagnostics.py", "evaluate.py", "checkpoint.py")}
    binding = {"config": cfg, "source_sha256": code,
               "history_sha256": ck.sha256_file(here.parent / "configs" / "w1_06b_oracle.yaml")}
    run = store / data._digest(binding)
    final = data._Artifact(run, "report", {"experiment": run.name})
    print("[W1-06B-scale]", run, flush=True)
    if final.ref:
        result = final.json(scale_eval.REPORT)
        scale_eval.show(result, final)
        return result

    a2, prior = stage_b._reference(root, cfg)
    b0 = _b0(root, cfg)
    saved = {k: p.detach().cpu().contiguous() for k, p in params.items()}
    rng = train._rng()
    started = time.monotonic()
    try:
        with torch.autocast(device_type="cuda", enabled=False):
            rows, steps, selection = scale_train.prepare(run, root, decoder, params, a2, b0)
            folder = run / selection["plan"]["manifest_sha256"] / scale_eval.SCALE
            gc.collect()
            torch.cuda.empty_cache()
            with torch.enable_grad():
                ref, stats = repair_train.fit(folder, decoder, params, a2, steps, cfg, cfg["lambda_brier"])
            del steps
            gc.collect()
            torch.cuda.empty_cache()
            # Even after a restart always load the verified persisted FP32 masters for step 800.
            adapter = train._adapter_path(ref)
            d.need(adapter.parent.parent == folder and adapter.parent.name.startswith("0800-")
                   and len(stats) == stats[-1]["step"] == 800, "Only step 800 may enter development")
            with torch.no_grad():
                train._copy(params, load_file(str(adapter)))
                development = scale_eval.evaluate(run, root, decoder, rows, prior, ref)
    finally:
        model.eval()
        model.zero_grad(set_to_none=True)
        train._copy(params, saved)
        train._set_rng(rng)
        gc.collect()
        torch.cuda.empty_cache()
        d.need(all(p.requires_grad and torch.equal(p.detach().cpu(), saved[k]) for k, p in params.items()),
               "Base adapter restoration failed")
        ev.check_base(model, tokenizer, cfg)
        print(f"[restore] {len(saved)} tensors matched, clean base verified", flush=True)
    result = {"stage": "W1-06B-scale", "schema": 1, **binding, "model": identity,
              "selection": selection, "training": stats, "checkpoint": ref, "restored": True,
              **development}
    final.publish([(scale_eval.REPORT, ck._json_bytes(result))])
    print(f"[W1-06B-scale] this session {(time.monotonic() - started) / 60:.1f} min")
    scale_eval.show(result, final)
    return result
