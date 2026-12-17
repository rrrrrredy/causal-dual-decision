"""Read-only W1-01b P0 probes on the live W1-01 model. G1 stays unchanged."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

import torch
from peft.tuners.lora.layer import LoraLayer

from . import decision as d
from .checkpoint import MANIFEST, save_verified_artifact, verify_manifest


SMOKE = "w1_01_smoke_report.json"
OUTPUT = "w1_01b_diagnostics.json"
MODES = ("bf16", "bf16_fp32_head", "fp32")
PATH_PAIRS = ("AB", "BC", "CD", "AD")
PAD_PAIRS = ("AB", "AC", "BC", "CD", "CE")
HEAD_PAIRS = (
    ("head_only", "bf16", "bf16_fp32_head"),
    ("native_vs_fp32", "bf16", "fp32"),
    ("slice_vs_fp32", "bf16_fp32_head", "fp32"),
)
METRICS = ("logit_linf_ap", "prob_linf_k")


def _profile_call(r, fn, *args):
    conv = {"causal_conv1d_fn", "causal_conv1d_update"}
    delta = {"torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"}
    hits = {p: {v: Counter() for v in ("torch", "package", "other")}
            for p in ("causal_conv1d", "fla")}

    def trace(frame, event, arg):
        if event == "call":
            module, name = frame.f_globals.get("__name__", ""), frame.f_code.co_name
        elif event == "c_call":
            module, name = getattr(arg, "__module__", "") or "", getattr(arg, "__name__", "")
        else:
            return
        if name in conv or name == "causal_conv1d_fwd":
            package, fallback = "causal_conv1d", name in conv
        elif name in delta or name.startswith(("chunk_gated_delta_rule",
                                                "fused_recurrent_gated_delta_rule")):
            package, fallback = "fla", name in delta
        else:
            return
        root = module.split(".", 1)[0]
        if event == "call" and root == "transformers" and fallback:
            via = "torch"  # Actual function body, not the decorator's __name__.
        elif root == package or (package == "causal_conv1d" and root == "causal_conv1d_cuda"):
            via = "package"
        else:
            via = "other"
        hits[package][via][f"{module}.{name}"] += 1

    previous = sys.getprofile()
    d.need(previous is None or callable(previous), "Cannot safely replace the current profiler")
    try:
        sys.setprofile(trace)
        state = fn(*args)
    finally:
        sys.setprofile(previous)

    dispatch = {}
    for package, evidence in hits.items():
        fused = bool(evidence["package"])
        fallback = (sum(evidence["torch"].values()) == r.types.count(d.LINEAR)
                    and not evidence["other"])
        label = ("package+torch" if fused and evidence["torch"] else "package" if fused
                 else "torch" if fallback else "unconfirmed")
        dispatch[package] = {"dispatch": label, "package_active": True if fused else
                             False if fallback else None, "calls": evidence}
    dtypes = {name: Counter() for name in ("conv_states", "recurrent_states", "keys", "values")}
    for key, t in d._layout(state.cache, r.types)[0].items():
        dtypes[key[1]][str(t.dtype)] += 1
    return state, {"dispatch": dispatch, "cache_dtypes": dtypes}


def _dispatch(r, case, token):
    state, prefill = _profile_call(r, r.prefill, [case.ids])
    _, step = _profile_call(r, r.step, state, [token])
    return {"uid": case.uid, "prefill": prefill, "step": step}


def _reader(r, option_ids, fp32):
    head = r.model.lm_head
    dtype = torch.float32 if fp32 else torch.bfloat16
    d.need(head.weight.dtype == dtype, "Unexpected lm_head weight dtype")
    ix = torch.tensor(option_ids, device=head.weight.device, dtype=torch.long)
    width = len(option_ids)
    names = ("fp32",) if fp32 else ("bf16", "bf16_fp32_head")
    if not fp32:
        weight = head.weight.index_select(0, ix).float()
        bias = None if head.bias is None else head.bias.index_select(0, ix).float()

    def read(k, fn, *args):
        last = []

        def capture(_head, args):
            # A copy of the last position releases the backing sequence tensor.
            last.append(args[0][:, -1, :].detach().to(dtype=torch.float32, copy=True))

        hook = None if fp32 else head.register_forward_pre_hook(capture)
        try:
            state = fn(*args)
        finally:
            if hook is not None:
                hook.remove()
        d.need(state.logits.dtype == dtype, "Unexpected native logits dtype")
        logits = [state.logits.index_select(-1, ix).float()]
        if not fp32:
            d.need(len(last) == 1, "Expected one lm_head invocation")
            with torch.autocast(device_type="cuda", enabled=False):
                logits.append(torch.nn.functional.linear(last[0], weight, bias))
        values = torch.stack(logits, dim=1)
        packed = torch.cat((values, values[..., :k].softmax(-1)), dim=-1).cpu()
        d.need(bool(packed.isfinite().all()), "Non-finite option readout")
        return state, [
            {name: {"logits": v[:width], "probs": v[width:]}
             for name, v in zip(names, row, strict=True)}
            for row in packed.tolist()
        ]

    return read


def _steps(r, read, state, suffix, k):
    b = state.mask.shape[0]
    for token in suffix[:-1]:
        state = r.step(state, [token] * b)
    return read(k, r.step, state, [suffix[-1]] * b)[1]


def _paths(r, read, fixed):
    rows = []
    for case, full, suffix in fixed:
        k = case.k
        a = read(k, r.full, full)[1][0]
        b = read(k, r.prefill, [full])[1][0]
        pre = r.prefill([case.ids])
        ids = torch.tensor([suffix], dtype=torch.long, device=r.device)
        mask = torch.cat((pre.mask, torch.ones_like(ids)), dim=-1)
        c = read(k, r._call, ids, mask, pre.cache, True)[1][0]
        del pre
        stepwise = _steps(r, read, r.prefill([case.ids]), suffix, k)[0]
        rows.append(dict(A=a, B=b, C=c, D=stepwise))
    return rows


def _compression(r, read, source, k, tokens):
    # Each crop branches from the unchanged C cache. Consume the full batch last.
    cropped = [_steps(r, read, r.take(source, [i], preserve=True), tokens, k)[0]
               for i in range(source.mask.shape[0])]
    full = _steps(r, read, source, tokens, k)
    return [dict(F=f, R=c) for f, c in zip(full, cropped, strict=True)]


def _padding(r, read, group, tokens):
    k, b = group[0].k, len(group)
    a = [read(k, r.prefill, [c.ids])[1][0] for c in group]
    copies = [read(k, r.prefill, [c.ids] * b)[1][i] for i, c in enumerate(group)]
    ids, mask = d.left_pad([c.ids for c in group], r.pad, r.device)
    source, c = read(k, r._call, ids, mask, None, True)
    changed = read(k, r._call, ids.masked_fill(mask == 0, tokens[0]), mask, None, True)[1]
    repeated = read(k, r._call, ids, mask, None, True)[1]
    pad = [dict(zip("ABCDE", x, strict=True))
           for x in zip(a, copies, c, changed, repeated, strict=True)]
    return {"pad": pad, "compact": d.checked(_compression, r, read, source, k, tokens)}


def _numerics(r, option_ids, fixed, group, tokens, fp32):
    with (d.fp32_compute(r.model) if fp32 else nullcontext()):
        read = _reader(r, option_ids, fp32)
        paths = d.checked(_paths, r, read, fixed)
        pad = d.checked(_padding, r, read, group, tokens)
        return {"paths": paths, "pad": pad.get("pad", pad), "compact": pad.get("compact", pad)}


def _diff(a, b):
    return {metric: max(abs(x - y) for x, y in zip(a[field], b[field], strict=True))
            for metric, field in zip(METRICS, ("logits", "probs"), strict=True)}


def _aggregate(rows):
    return {"n": len(rows), "delta": {
        name: {m: d.stats(row["delta"][name][m] for row in rows) for m in METRICS}
        for name in (rows[0]["delta"] if rows else ())
    }}


def _paired(cases, runs, section, pairs, heads=False):
    good, failures, rows = [], {}, []
    for name, run in runs.items():
        data = run.get(section, run)
        if isinstance(data, list):
            good.append(data)
        else:
            failures[name] = data["error"]
    if good:
        for case, *parts in zip(cases, *good, strict=True):
            reads = {path: {m: v for part in parts for m, v in part[path].items()}
                     for path in parts[0]}
            delta = {f"{m}/{a}{b}": _diff(reads[a][m], reads[b][m])
                     for a, b in pairs for m in reads[a]}
            if heads:
                delta.update({f"{name}/{path}": _diff(reads_at_path[a], reads_at_path[b])
                              for path, reads_at_path in reads.items()
                              for name, a, b in HEAD_PAIRS
                              if a in reads_at_path and b in reads_at_path})
            rows.append({"uid": case.uid, "length": case.length, "k": case.k,
                         "reads": reads, "delta": delta})
    summary = {"all": _aggregate(rows)}
    if section == "paths":  # One row per (length, K) pair.
        for field in ("length", "k"):
            groups = {}
            for row in rows:
                groups.setdefault(str(row[field]), []).append(row)
            summary["by_" + field] = {key: _aggregate(items) for key, items in groups.items()}
    return {"rows": rows, "summary": summary, "failures": failures}


def _head_summary(rows):
    def magnitude(xs):
        return {**d.stats(xs), "n": len(xs), "n_abs_in_16_32": sum(16 <= x < 32 for x in xs)}

    by_mode = {}
    for mode in MODES:
        values = [(reads[mode]["logits"], row["k"]) for row in rows
                  for reads in row["reads"].values() if mode in reads]
        if values:
            by_mode[mode] = {"A-P": magnitude([abs(x) for v, _ in values for x in v]),
                             "valid_K": magnitude([abs(x) for v, k in values for x in v[:k]])}
    paired = {}
    for name, _, _ in HEAD_PAIRS:
        deltas = [v for row in rows for key, v in row["delta"].items()
                  if key.startswith(name + "/")]
        paired[name] = {"n": len(deltas), **{m: d.stats(x[m] for x in deltas) for m in METRICS}}
    return {"abs_logits": by_mode, "same_path_deltas": paired, "bf16_ulp_in_16_32": 0.125}


def _outside(row):
    n, wall, steps = row["extra_decoded_tokens"], row["continuation_ms"], row["step_gpu_ms"]
    valid = (row["input_evidence_ok"] is True and type(n) is int and n > 0
             and isinstance(steps, list) and len(steps) == n
             and all(type(x) in (int, float) and math.isfinite(x) and x >= 0
                     for x in (wall, *steps)))
    return {**{k: row[k] for k in ("uid", "length", "k", "extra_decoded_tokens",
                                   "input_evidence_ok", "continuation_ms")},
            "t_outside_ms_per_token": (wall - sum(steps)) / n if valid else None}


def _previous(root, explicit):
    path = Path(explicit) if explicit is not None else max(
        root.glob(f"*/{SMOKE}"), default=None,
        key=lambda p: (p.parent.name.split("-", 1)[0], p.stat().st_mtime_ns, p.parent.name),
    )
    d.need(path is not None, f"No {SMOKE} under {root}")
    d.need(path.name == SMOKE and not path.is_symlink() and not path.parent.is_symlink()
           and path.parent.resolve().parent == root,
           f"Expected {root}/<run-id>/{SMOKE}, got {path}")
    try:
        manifest = verify_manifest(path.with_name(MANIFEST))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Smoke manifest verification failed for {path}: {exc}") from exc
    digest = manifest["files"].get(SMOKE)
    d.need(digest is not None, f"Smoke report not listed in verified manifest: {path}")
    smoke = json.loads(path.read_bytes())

    rates = {}
    for rate, rec in smoke["probes"]["5"].get("rates", {}).items():
        if "requests" not in rec:
            rates[rate] = {"error": rec.get("error", "No requests in smoke rate")}
            continue
        rows = [_outside(row) for row in rec["requests"]]
        valid = [row["t_outside_ms_per_token"] for row in rows
                 if row["t_outside_ms_per_token"] is not None]
        rates[rate] = {"requests": rows, "valid_upgraded_n": len(valid),
                       "t_outside_ms_per_token": d.stats(valid)}
    return {"path": str(path.resolve()), "run_dir": str(path.parent.resolve()),
            "report_sha256": digest, "manifest_sha256": manifest["manifest_sha256"],
            "smoke_git_sha": smoke.get("environment", {}).get("git_sha"), "rates": rates,
            "note": "Signed continuation wall minus step Forward Events per extra token."}


def _audit_b(layers):
    defaults = [(n, layer.lora_B["default"]) for n, layer in layers
                if set(layer.lora_A) == set(layer.lora_B) == {"default"}
                and layer.active_adapters == ["default"]
                and not (layer.lora_embedding_A or layer.lora_embedding_B or layer.lora_variant)
                and isinstance(layer.lora_B["default"], torch.nn.Linear)]
    tensors = {f"{n}.lora_B.default.{pname}": p for n, b in defaults
               for pname, p in b.named_parameters()}
    counts = torch.stack([p.count_nonzero() for p in tensors.values()]).tolist() if tensors else []
    nonzero = {n: count for n, count in zip(tensors, counts, strict=True) if count}
    enabled = sum(not layer.disable_adapters for _, layer in layers)
    unmerged = sum(not layer.merged for _, layer in layers)
    reason = ("expected 200 vanilla LoRA layers with only the active default adapter"
              if len(layers) != 200 or len(defaults) != 200 else
              "expected all 200 default adapters enabled and unmerged"
              if enabled != 200 or unmerged != 200 else
              "nonzero LoRA B" if nonzero else None)
    return {"layers": len(layers), "single_default_layers": len(defaults),
            "enabled_layers": enabled, "unmerged_layers": unmerged,
            "checked_B_tensors": len(tensors), "nonzero_B": nonzero, "skip_reason": reason}


@contextmanager
def _without_lora(layers, audit):
    grads = [(p, p.requires_grad) for _, layer in layers for p in layer.parameters()]
    with ExitStack() as restore:
        for p, flag in grads:
            restore.callback(p.requires_grad_, flag)
        for _, layer in layers:
            restore.callback(layer.enable_adapters, True)
            layer.enable_adapters(False)
        d.need(all(layer.disable_adapters for _, layer in layers), "T3 adapter disable incomplete")
        yield
    audit["restored_enabled_layers"] = sum(not layer.disable_adapters for _, layer in layers)
    audit["requires_grad_restored"] = all(p.requires_grad == flag for p, flag in grads)
    d.need(audit["restored_enabled_layers"] == len(layers) and audit["requires_grad_restored"],
           "T3 failed to restore adapter enablement or requires_grad flags")


def _timed_request(r, case, suffix, option_ids, ctl, hooks, defer):
    obs = d._ObservedRequest(r, case.ids) if hooks else None
    options = option_ids[:case.k]
    first, stop = len(ctl.opening), len(suffix) - len(ctl.tail)  # Includes ctl.end.

    def boundary():
        torch.cuda.synchronize(r.device)
        return time.perf_counter()

    with (obs.capture() if obs else nullcontext()):
        started = obs.started if obs else boundary()
        state = r.prefill([case.ids])
        d.readout_option_distribution(state.logits, options)
        if obs:
            obs.mark_prefilled()
        prefilled = obs.prefilled if obs else boundary()
        picks = []
        for i, token in enumerate(suffix):
            if first <= i < stop:
                proposed = state.logits.argmax(dim=-1)
                if defer:
                    picks.append(proposed)
                else:
                    picks.extend(proposed.tolist())
            state = r.step(state, [token])
        d.readout_option_distribution(state.logits, options)
        if defer:
            picks = torch.cat(picks).tolist()
        if obs:
            rec = obs.finish(state, suffix)
            d.need(rec["input_evidence_ok"], "Fixed-flow timing trace did not match")
        else:
            finished = boundary()
            rec = {"prefill_ms": 1000 * (prefilled - started),
                   "continuation_ms": 1000 * (finished - prefilled),
                   "total_ms": 1000 * (finished - started)}
    return {**rec, "uid": case.uid, "length": case.length, "argmax_ids": picks,
            "decode_ms_per_token": rec["continuation_ms"] / len(suffix)}


def _timing_arm(r, cases, suffix, options, ctl, hooks, defer):
    rows = []
    for case in cases:
        args = (r, case, suffix, options, ctl, hooks, defer)
        _timed_request(*args)
        rows.append(_timed_request(*args))
    return {"requests": rows,
            "argmax_host_reads": 1 if defer else len(suffix) - len(ctl.opening) - len(ctl.tail),
            "decode_ms_per_token": d.stats(row["decode_ms_per_token"] for row in rows)}


def _timing(r, group, suffix, options, ctl, layers):
    audit = _audit_b(layers)
    args = (r, group, suffix, options, ctl)
    arms = {name: d.checked(_timing_arm, *args, hooks, defer)
            for name, hooks, defer in (("T0", True, False), ("T1", False, False),
                                       ("T2", True, True))}
    if audit["skip_reason"]:
        arms["T3"] = {"skipped": audit["skip_reason"]}
    else:
        with _without_lora(layers, audit):
            arms["T3"] = d.checked(_timing_arm, *args, True, False)

    base = arms["T0"].get("requests")
    for name, rec in arms.items():
        if name != "T0" and base and "requests" in rec:
            paired = list(zip(rec["requests"], base, strict=True))
            d.need(all(a["uid"] == b["uid"] for a, b in paired), "Unpaired timing requests")
            rec["paired_delta_vs_T0_p50_ms_per_token"] = d.stats(
                a["decode_ms_per_token"] - b["decode_ms_per_token"] for a, b in paired
            )["p50"]
    return {"suffix_ids": suffix, "lora_B": audit, "arms": arms, "warmups_per_uid_per_arm": 1,
            "protocol": "T0 uses a fixed replay. T1 omits hooks. T2 batches reads. T3 disables LoRA.",
            "t2_note": "Only proposal reads are batched. r.step still sends each token to CUDA."}


def _print_summary(report, receipt):
    def fmt(x):
        return "-" if x is None else f"{x:.5g}"

    def qs(stats, *keys):
        return "/".join(fmt(stats.get(k)) for k in keys)

    def diffs(section, label, pairs, q):
        rec = report[section]
        agg = rec["summary"]["all"]
        delta = agg["delta"]
        for mode in MODES:
            if f"{mode}/{pairs[0]}" in delta:
                vals = " ".join(
                    f"{p}=" + "/".join(qs(delta[f"{mode}/{p}"][m], q) for m in METRICS)
                    for p in pairs)
                print(f"{label} | {mode} | n={agg['n']} Δlogit/Δp {q}  {vals}")
        for mode, error in rec["failures"].items():
            print(f"{label} | {mode} | {error}")

    print("01b | 诊断 / 模式 | 结果  Δlogit 取 A–P 最大绝对差，Δp 取有效 K 项最大绝对差")
    dispatch = report["01b-1"]
    if "error" in dispatch:
        print("1 | dispatch |", dispatch["error"])
    else:
        for phase in ("prefill", "step"):
            rec = dispatch[phase]
            kernels = ", ".join(f"{k}={v['dispatch']}" for k, v in rec["dispatch"].items())
            dtype = ", ".join(f"{k}=" + "/".join(t.removeprefix("torch.") for t in v)
                              for k, v in rec["cache_dtypes"].items())
            print(f"1 | {phase} | {kernels} | {dtype}")
    diffs("01b-2", "2", PATH_PAIRS, "p95")
    heads = report["01b-3"]
    for name, _, _ in HEAD_PAIRS:
        s = heads["same_path_deltas"][name]
        vals = "/".join(qs(s[m], "p95") for m in METRICS)
        print(f"{'3' if name == 'head_only' else '2'} | {name} | n={s['n']} Δlogit/Δp P95 {vals}")
    for mode, scopes in heads["abs_logits"].items():
        ap, valid = scopes["A-P"], scopes["valid_K"]
        print(f"3 | {mode} | abs(logit) P50/P95/Max A-P={qs(ap, 'p50', 'p95', 'max')}, "
              f"valid K={qs(valid, 'p50', 'p95', 'max')} | "
              f"A-P in [16,32)={ap['n_abs_in_16_32']}/{ap['n']} "
              f"(BF16 ULP={heads['bf16_ulp_in_16_32']})")
    diffs("01b-4", "4", PAD_PAIRS, "max")
    diffs("01b-5", "5", ("FR",), "max")

    old, timing = (report["01b-6"][k] for k in ("previous_smoke", "short_timing"))
    print(f"6 | smoke | {old['run_dir']}")
    if not old["rates"]:
        print("6 | smoke outside | No request timing in verified smoke")
    for rate, rec in old["rates"].items():
        detail = (rec["error"] if "error" in rec else
                  f"{qs(rec['t_outside_ms_per_token'], 'p50', 'p95')} ms/token P50/P95 | "
                  f"valid upgraded={rec['valid_upgraded_n']}")
        print(f"6 | smoke {rate} t_outside | {detail}")
    for name, rec in timing["arms"].items():
        if "skipped" in rec:
            detail = f"跳过 | {rec['skipped']}"
        elif "error" in rec:
            detail = f"出错 | {rec['error']}"
        else:
            detail = (f"decode P50 {qs(rec['decode_ms_per_token'], 'p50')} ms/token | "
                      f"paired Δ vs T0 P50 {fmt(rec.get('paired_delta_vs_T0_p50_ms_per_token'))} "
                      f"ms/token | 提案回读次数={rec['argmax_host_reads']}")
        print(f"6 | {name} | {detail}")
    print("6 | 固定 16 Token | T0 原路径回放，T1 去审计 Hook，T2 合并提案回读，T3 关闭零 LoRA")
    audit = timing["lora_B"]
    print(f"6 | T3 | B 非零/已查={len(audit['nonzero_B'])}/{audit['checked_B_tensors']} | "
          f"已恢复启用={audit.get('restored_enabled_layers', '-')}/{audit['layers']} | "
          f"已恢复 requires_grad={audit.get('requires_grad_restored', '-')}")
    print("Commit", report["git_sha"], "| manifest SHA-256", receipt["manifest_sha256"])
    print(Path(receipt["path"]).with_name(OUTPUT))


@torch.no_grad()
def run_w1_01b_p0(model, tokenizer, cfg, prev_report_path=None):
    """Run P0 against the live native model and return the verified Drive receipt."""
    mount = Path("/content/drive")
    my_drive = mount / "MyDrive"
    root = Path(cfg["storage"]["drive_root"]).resolve()
    d.need(mount.is_mount() and my_drive.is_dir() and root.is_relative_to(my_drive.resolve()),
           "Drive 未挂载或报告目录不在 MyDrive，拒绝写入。")
    sha = subprocess.check_output(
        ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    d.need(model.lm_head.weight.dtype == torch.bfloat16 and not torch.is_inference_mode_enabled(),
           "Pass the live BF16 model outside inference_mode")
    d.need(not any(m.training for m in model.modules())
           and all(p.grad is None for p in model.parameters()),
           "Pass the live smoke eval model with no attached gradients")
    d.need(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,
           "TF32 must be disabled")

    r = d.Runner(model, tokenizer, cfg["model"]["max_seq_len"])
    proto = cfg["protocol"]
    ctl = d.controls(tokenizer, proto)
    first = {}
    for case in d.make_cases(tokenizer, cfg):
        first.setdefault((case.length, case.k), case)
    grid = [(length, k) for length in (96, 256, 640, 1400) for k in (2, 4, 8, 16)]
    d.need(set(first) == set(grid) and cfg["model"]["fp32_parity_samples"] == len(grid),
           "Expected 16 fixed W1-01 strata")
    cases = [first[key] for key in grid]
    group = [first[length, 16] for length in (96, 256, 1400)]
    labels = proto["option_labels"]
    option_ids, fixed = None, []
    for case in cases:
        audit = d.audit_option_tokens(tokenizer, labels, case, proto)
        d.need(audit["ok"], f"Unstable option token at UID {case.uid} | {audit['issues']}")
        ids = tuple(audit["token_ids"][a] for a in labels)
        d.need(option_ids is None or option_ids == ids, "Option IDs differ between paired UIDs")
        option_ids = ids
        fixed.append((case, *d.fixed_pair(tokenizer, case, proto, ctl)))

    excluded = set(tokenizer.all_special_ids) | {r.pad}
    tokens = tuple(t for t in d.encode(tokenizer, d.DRAFT) if t not in excluded)[:3]
    body = 16 - len(ctl.opening) - len(ctl.closing)
    d.need(len(tokens) == 3 and body > 0, "Cannot construct fixed diagnostic suffixes")
    timing_suffix = ctl.opening + (tokens * 16)[:body] + ctl.closing
    layers = [(n, m) for n, m in model.named_modules() if isinstance(m, LoraLayer)]
    previous = _previous(root, prev_report_path)
    dispatch = d.checked(_dispatch, r, cases[0], fixed[0][2][0])
    args = (r, option_ids, fixed, group, tokens)
    bf16 = _numerics(*args, False)
    timing = _timing(r, group, timing_suffix, option_ids, ctl, layers)
    fp32 = _numerics(*args, True)

    runs = {"bf16": bf16, "fp32": fp32}
    paths = _paired(cases, runs, "paths", PATH_PAIRS, heads=True)
    paths.update(routes=dict(A="full no cache", B="full cached", C="prefill + block",
                             D="prefill + token steps"),
                 suffix_by_uid={str(case.uid): suffix for case, _, suffix in fixed})
    padding = _paired(group, runs, "pad", PAD_PAIRS)
    padding.update(routes=dict(A="solo", B="repeated same row", C="mixed left-pad",
                               D="C with masked IDs replaced", E="independent repeat of C"),
                   masked_replacement_id=tokens[0])
    compact = _paired(group, runs, "compact", ("FR",))
    compact.update(routes=dict(F="full C batch", R="row selected from the same C cache"),
                   suffix_ids=tokens, prefill_width=max(c.length for c in group))
    report = {"stage": "W1-01b-p0", "git_sha": sha,
              "option_ids": dict(zip(labels, option_ids, strict=True)),
              "readout_note": "bf16_fp32_head widens BF16 activations and A-P head rows. "
                              "fp32 widens the same loaded model. Softmax uses only valid K.",
              "01b-1": dispatch, "01b-2": paths, "01b-3": _head_summary(paths["rows"]),
              "01b-4": padding, "01b-5": compact,
              "01b-6": {"previous_smoke": previous, "short_timing": timing}}
    receipt = save_verified_artifact(
        root, OUTPUT, report, {"git_sha": sha, "stage": report["stage"],
                               "model_revision": getattr(model.config, "_commit_hash", None)})
    _print_summary(report, receipt)
    return receipt
