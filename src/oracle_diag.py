"""W1-06B-Oracle. Paired CPU diagnostics on the original development predictions."""

import time
from pathlib import Path

import numpy as np

from . import checkpoint as ck, cpu_diag as diag
from .diag_inputs import digest, need
from .oracle_inputs import ARMS, SPLITS, load_arm, load_work


BUDGETS = (10, 20, 30, 50)
GATES = ("ridge", "gain_classifier", "raw_entropy", "calibrated_entropy", "margin")
DRAWS = 2000
SEED = 42
REPORT = "w1_06b_oracle_report.json"


def _ci(values):
    finite = values[np.isfinite(values)]
    return np.quantile(finite, [.025, .975]).tolist() if finite.size else None


def _ratio(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan), where=y > 1e-14)


def _resample(components, rng):
    # One multiplicity per component, shared by every row, arm and policy in this split.
    groups, index = np.unique(components, return_inverse=True)
    n = len(groups)
    return rng.multinomial(n, np.full(n, 1. / n), size=DRAWS)[:, index].astype(float)


class _Oracle:
    def __init__(self, d, gain, counts):
        self.gain = gain
        order = np.lexsort((d.tie, -gain))
        self.rank = np.argsort(order)
        self.counts = counts
        self.n = counts.sum(1)
        # Resample components intact. The deployment budget counts individual rows.
        self.sorted_gain = gain[order]
        mult = counts[:, order]
        self.cum_n = np.cumsum(mult, axis=1)
        self.cum_gain = np.cumsum(mult * self.sorted_gain, axis=1)
        self.full = self.cum_gain[:, -1] / self.n
        self.cache = {}

    def total(self, values):
        return np.einsum("ij,j->i", self.counts, values)

    def upper(self, k):
        # Best exactly k rows in each bootstrap sample, including zero/loss rows if needed.
        i = np.arange(len(k))
        j = (self.cum_n < k[:, None]).sum(1)
        gain = self.cum_gain[i, j] - (self.cum_n[i, j] - k) * self.sorted_gain[j]
        absolute = gain / self.n
        return absolute, absolute - k / self.n * self.full

    def point(self, k):
        if k not in self.cache:
            a = float(self.sorted_gain[:k].sum() / len(self.gain))
            self.cache[k] = {"upgrades": k, "G_absolute": a,
                             "G_relative": a - k / len(self.gain) * self.gain.mean()}
        return self.cache[k]

    def budget(self, pct):
        k = len(self.gain) * pct // 100
        a, r = self.upper(self.n * pct // 100)
        return {**self.point(k), "rate": k / len(self.gain),
                "ci95": {"G_absolute": _ci(a), "G_relative": _ci(r)}}

    def policy(self, z, quadrant):
        k = int(z.sum())
        top = self.rank < k
        gain = self.gain
        best = self.point(k)
        a = (gain * z).mean()
        r = a - z.mean() * gain.mean()
        denom = best["G_relative"]
        need(r <= denom + 1e-12, "Policy exceeds same-count oracle")
        # Keep the original OOF decisions fixed. Match random and oracle to the
        # realized number of selected rows in EACH complete-component draw.
        chosen = self.total(z)
        absolute = self.total(gain * z) / self.n
        relative = absolute - chosen / self.n * self.full
        _, upper = self.upper(chosen)
        capture = _ratio(relative, upper)
        missed = (~z) & (gain > 0)
        losses = {}
        for q in ("WW", "RW"):
            bad = z & (gain < 0) & (quadrant == q)
            losses[q] = {"n": int(bad.sum()), "loss_sum": -gain[bad].sum(),
                         "contribution": gain[bad].sum() / len(gain)}
        result = {
            "upgrades": k, "rate": z.mean(), "G_absolute": a, "G_relative": r,
            "oracle_same_count": best, "Capture_relative": r / denom if denom > 1e-14 else None,
            "ci95": {"G_absolute": _ci(absolute), "G_relative": _ci(relative),
                     "Capture_relative": _ci(capture), "capture_draws": int(np.isfinite(capture).sum())},
            "oracle_hits_same_count": int((top & z).sum()),
            "oracle_top20_hits": int(((self.rank < len(gain) // 5) & z).sum()),
            "missed_positive_sum": gain[missed].sum(),
            "missed_oracle_positive_sum": gain[missed & top].sum(),
            "oracle_gap": best["G_absolute"] - a, "selected_negative": losses,
        }
        return result, (absolute, relative)


def _subgroups(d, lengths):
    yield "Mapika", d.groups["Mapika"]
    yield "other", d.groups["other"]
    for values, edges, names in (
        (d.k, [3, 5, 9], ("K2", "K3-4", "K5-8", "K9-16")),
        (diag._entropy(d.q, d.k), [1/3, 2/3], ("q_low", "q_mid", "q_high")),
        (lengths, [129, 257, 513], ("len_1-128", "len_129-256", "len_257-512", "len_513+")),
    ):
        bucket = np.digitize(values, edges)
        for i, name in enumerate(names):
            yield name, bucket == i


def _profile(o, mask):
    v = o.gain[mask]
    if not len(v):
        return {"n": 0}
    ci = _ratio(o.total(o.gain * mask), o.total(mask))
    return {"n": len(v), "positive_n": int((v > 0).sum()), "negative_n": int((v < 0).sum()),
            "positive_sum": v[v > 0].sum(), "negative_sum": v[v < 0].sum(),
            "mean": v.mean(), "mean_ci95": _ci(ci), "contribution": v.sum() / len(o.gain),
            "net_harm": bool(v.mean() < 0)}


def _distribution(d, lengths, o, quadrant, fixed_ww):
    total = np.maximum(o.gain, 0).sum()
    top = {}
    for pct in (5, 10, 20):
        k = len(o.gain) * pct // 100
        positive = np.maximum(o.sorted_gain[:k], 0).sum()
        top[str(pct)] = {"n": k, "positive_sum": positive,
                         "positive_share": positive / total if total > 0 else None}
    return {
        "all": _profile(o, d.groups["all"]), "concentration": top,
        "quadrants": {q: _profile(o, quadrant == q) for q in ("RR", "WR", "RW", "WW")},
        "subgroups": {name: _profile(o, mask) for name, mask in _subgroups(d, lengths)},
        "own_s15_WW": _profile(o, d.ww), "fixed_B0_WW": _profile(o, fixed_ww),
    }


def _features(d):
    h, ht, gap, _, top, _, k, log_len = d.x.T
    return {"K": k, "p1": top, "p1_plus_p2": 2 * top - gap, "exp_H_raw": np.exp(h * np.log(k)),
            "margin": gap, "H_raw_norm": h, "H_cal_norm": ht,
            "margin_over_H_raw_norm": gap / (h + 1e-12), "log_prompt_tokens": log_len}


def _shape(features, top, z, trap):
    # Oracle takes precedence. Other selected rows cannot be called unselected.
    groups = {"oracle_top20": top, "selected_losing_WW_RW": trap & ~top,
              "other_unselected": ~z & ~top}
    out = {"selected_other_n": int((z & ~top & ~trap).sum()),
           "trap_also_oracle_n": int((trap & top).sum())}
    for group, ix in groups.items():
        out[group] = {"n": int(ix.sum()), "features": {}}
        if ix.any():
            for key, values in features.items():
                v = values[ix]
                out[group]["features"][key] = {
                    "mean": v.mean(), "p10_25_50_75_90": np.quantile(v, [.1, .25, .5, .75, .9]).tolist()}
    return out


def _replay(d, o, quadrant, folds, expected, paired):
    # The archive contains fold statistics, not per-UID actions. Reuse the original
    # four-fold solves and cutoffs, without fitting temperatures, pools or penalties.
    scores, actions, _ = diag._crossfit(d.x, o.gain, folds, d.tie)
    features = _features(d)
    top = o.rank < len(d.y) // 5
    changes = o.gain
    result = {}
    for gate in GATES:
        rank = np.argsort(np.lexsort((d.tie, -scores[gate])))
        masks = actions[gate]
        z = masks[20]
        by_fold = []
        for i in range(diag.FOLDS):
            ix = folds == i
            a = (z[ix] * changes[ix]).mean()
            r = a - z[ix].mean() * changes[ix].mean()
            by_fold.append({"upgrades": int(z[ix].sum()), "G_absolute": a, "G_relative": r})
        wins = sum(int(f["G_absolute"] > 0 and f["G_relative"] > 0) for f in by_fold)
        trap = z & (changes < 0) & np.isin(quadrant, ["WW", "RW"])
        entry = {"folds_20": by_fold, "dual_positive_folds": wins,
                 "shape_20": _shape(features, top, z, trap),
                 "threshold": {}, "exact_replay": {}}
        for pct in BUDGETS:
            for mode, selected in (("threshold", masks[pct]),
                                   ("exact_replay", rank < len(d.y) * pct // 100)):
                point, draws = o.policy(selected, quadrant)
                entry[mode][str(pct)] = point
                if mode == "threshold" and pct == 20:
                    paired[gate] = ((point["G_absolute"], point["G_relative"]), draws)
        p = entry["threshold"]["20"]
        count, a, r, stable = expected[gate]
        need((p["upgrades"], wins) == (count, stable) and abs(p["G_absolute"] - a) < 1e-9
             and abs(p["G_relative"] - r) < 1e-9, f"{gate}: W1-06B threshold replay mismatch")
        entry["threshold_20_selected"] = np.flatnonzero(z).tolist()
        entry["missed_top20_positive_sum"] = changes[top & ~z & (changes > 0)].sum()
        entry["matched_W1_06B"] = True
        result[gate] = entry
    return result, actions["ridge"][20]


def _analyze(d, lengths, counts, fixed_ww, method, params, paired, folds=None, expected=None):
    p, w = diag._pool(d, method, params)
    brier = diag._brier(p, d.hard)
    gain = d.b1 - brier
    o = _Oracle(d, gain, counts)
    right = d.p1.argmax(1) == d.y
    after = p.argmax(1) == d.y
    quadrant = np.select([right & after, ~right & after, right & ~after], ["RR", "WR", "RW"], "WW")
    paired["all_upgrade"] = ((gain.mean(),), (o.full,))
    fixed_mean = brier[fixed_ww].mean()
    fixed_draws = _ratio(o.total(brier * fixed_ww), o.total(fixed_ww))
    paired["fixed_B0_WW"] = ((fixed_mean,), (fixed_draws,))
    result = {
        "summary": diag._gain_summary(d, p, w),
        "fixed_B0_WW_post_brier": {"mean": fixed_mean, "ci95": _ci(fixed_draws)},
        "distribution": _distribution(d, lengths, o, quadrant, fixed_ww),
        "oracle": {str(pct): o.budget(pct) for pct in BUDGETS},
        "items": {"delta_B": gain.tolist(), "quadrant": quadrant.tolist(),
                  "oracle_rank": (o.rank + 1).tolist()},
    }
    ridge = None
    if folds is not None:
        result["gates"], ridge = _replay(d, o, quadrant, folds, expected, paired)
    return result, ridge


def _contrasts(paired):
    # Each contrast uses identical draws and UIDs. Also compare the same
    # B0 WW cohort in absolute Brier units, without moving the S1 baseline.
    out = {}
    for new, old in (("B1", "B0"), ("B2", "B0"), ("B2", "B1")):
        key = new + "_minus_" + old
        out[key] = {}
        for method, policies in paired[new].items():
            out[key][method] = {}
            for gate, (point, draws) in policies.items():
                ref, base = paired[old][method][gate]
                metrics = ("H_Brier",) if gate == "fixed_B0_WW" else ("G_absolute", "G_relative")
                out[key][method][gate] = {
                    metric: {"difference": float(point[i] - ref[i]),
                             "ci95": _ci(draws[i] - base[i])}
                    for i, metric in enumerate(metrics[:len(point)])}
    return out


def _review(tokenizer, revision, batches, pairs, ridge):
    observed = (getattr(tokenizer, "init_kwargs", None) or {}).get("_commit_hash")
    if tokenizer is None or observed != revision:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        path = hf_hub_download("Qwen/Qwen3.5-4B", "tokenizer.json", revision=revision)
        decoder = Tokenizer.from_file(path)
    else:
        decoder = getattr(tokenizer, "backend_tokenizer", tokenizer)

    def sample(split, mask, n):
        d = batches[split]
        delta = d.b1 - d.b15
        order = np.lexsort((d.tie, delta))
        chosen = order[mask[order]][:n]
        need(len(chosen) == n, f"Insufficient B2 review cases: {split}")
        rows = []
        for i in chosen:
            k = int(d.k[i])
            body = pairs[split][i]["body"]
            rows.append({"uid": d.ids[i], "K": k, "answer": chr(65 + int(d.y[i])),
                         "s1_raw": d.raw[i, :k].tolist(), "p_closed_raw": d.closed[i, :k].tolist(),
                         "s1_T1": d.p1[i, :k].tolist(), "s15_T2": d.p15[i, :k].tolist(),
                         "delta_B": delta[i], "stop": str(d.stop[i]), "body": body,
                         "text": decoder.decode(body, skip_special_tokens=False)})
        return rows

    cal = batches["calibration"]
    wrong = cal.natural & (cal.closed.argmax(1) != cal.y)
    extreme = wrong & (cal.closed.max(1) >= .99)
    need((wrong.sum(), extreme.sum()) == (96, 5), "B2 Calibration wrong cohort changed")
    picked = batches["routing"].ww & ridge
    return {"calibration_natural_wrong_n": int(wrong.sum()), "routing_selected_WW_n": int(picked.sum()),
            "calibration_raw_wrong_ge99": sample("calibration", extreme, 5),
            "routing_s15_ridge_threshold_20_worst_WW": sample("routing", picked, 10)}


def _show(report, receipt):
    print("\nOracle  G_absolute / G_relative    10%             20%             30%             50%")
    for split in SPLITS:
        for name in ARMS:
            for method, row in report["arms"][name][split].items():
                points = row["oracle"].values()
                values = "  ".join(f'{v["G_absolute"]:+.5f}/{v["G_relative"]:+.5f}' for v in points)
                print(f"{split:11} {name} {method:12} {values}")
    for name in ARMS:
        for method, row in report["arms"][name]["routing"].items():
            dist = row["distribution"]
            sums = dist["all"]
            shares = "/".join(f'{p["positive_share"]:.1%}' if p["positive_share"] is not None else "-"
                              for p in dist["concentration"].values())
            contributions = " ".join(f'{q} {v.get("contribution", 0):+.5f}'
                                     for q, v in dist["quadrants"].items())
            print(f'\n{name} {method}  Σ+ {sums["positive_sum"]:.3f}  Σ− {sums["negative_sum"]:.3f}'
                  f'  Top5/10/20 {shares}  {contributions}')
            print("OOF @20%             k    G_abs     G_rel       95% CI (rel)       capture  hit/102  −WW/RW")
            for gate, detail in row["gates"].items():
                p = detail["threshold"]["20"]
                lo, hi = p["ci95"]["G_relative"]
                ratio = p["Capture_relative"]
                cap = f"{ratio:.1%}" if ratio is not None else "n/a"
                bad = p["selected_negative"]
                print(f'{gate:19} {p["upgrades"]:3d}  {p["G_absolute"]:+.5f}  {p["G_relative"]:+.5f}'
                      f'  [{lo:+.5f}, {hi:+.5f}]  {cap:>7}  {p["oracle_top20_hits"]:3d}/102'
                      f'   {bad["WW"]["n"]:2d}/{bad["RW"]["n"]:2d}')
    print("\n30/30 threshold checks matched | B2 review: 5 Calibration + 10 Routing (private JSON)")
    print(Path(receipt["path"]).with_name(REPORT))
    print("Report SHA-256  ", receipt["files"][REPORT])
    print("Manifest SHA-256", receipt["manifest_sha256"])


def run_w1_06b_oracle(tokenizer=None):
    start = time.monotonic()
    root, cfg, work = load_work()
    rng = np.random.default_rng(SEED)
    counts = {s: _resample([row["component"] for row in work[s].values()], rng) for s in SPLITS}
    paired = {s: {a: {} for a in ARMS} for s in SPLITS}
    fixed_ww, index = {}, {}
    report = {
        "stage": "W1-06B-Oracle", "pins": cfg, "arms": {}, "index": index,
        "source_sha256": {f.name: ck.sha256_file(f) for f in
                          (Path(__file__), Path(__file__).with_name("oracle_inputs.py"))},
        "protocol": {
            "scope": "Development only. Frozen T1/T2 and pools. No refitting on Calibration.",
            "gain": "H_Brier(S1) - H_Brier(post), half squared sum, non-natural falls back to S1.",
            "budget": "floor(N*pct/100); rank descending, ties by SHA-256(uid).",
            "policy": "Routing only. Replay W1-06B four-fold solves. Exact OOF ranks descriptive only.",
            "capture": "Relative to analytic random at actual k. Same-k oracle denominator; null if zero.",
            "cohorts": "Quadrants use post-pool decisions. own_s15_WW and fixed_B0_WW freeze unpooled WW.",
            "index": "Items use index[split].uid order. Selected indices zero-based, Oracle ranks one-based.",
            "bins": "q entropy / ln(K) in [0,1/3), [1/3,2/3), [2/3,1]. Lengths are prompt tokens.",
            "shape": "Raw top probabilities, margin and effective K. Calibrated entropy uses T1. eps=1e-12.",
            "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "whole component, paired within split",
                          "interval": "Percentile 95%. Fixed OOF selections, no training or selection variance.",
                          "oracle": "Recompute optimal top-k in each draw. For capture, use the draw's selected k.",
                          "contrasts": "Gains vs own baseline, gates at OOF 20%. Lower fixed B0 WW Brier wins."},
        },
    }
    for name in ARMS:
        batches, pairs, temps, params = load_arm(root, cfg, work, name)
        route = batches["routing"]
        folds = diag._folds(route.component)
        need([digest(sorted(set(route.component[folds == i]))) for i in range(diag.FOLDS)]
             == cfg["routing_fold_digests"], "Routing folds changed")
        print(f"[{name}] 2 × 512 aligned pairs | manifests, frozen fit and folds OK", flush=True)
        arm = report["arms"][name] = {"temps": temps, "adaptive_log": params}
        for split in SPLITS:
            d = batches[split]
            lengths = np.array([p["prompt_len"] for p in pairs[split]])
            if name == "B0":
                fixed_ww[split] = d.ww
                index[split] = {"uid": d.ids, "component": d.component.tolist(), "K": d.k.tolist(),
                                "prompt_tokens": lengths.tolist(), "Mapika": d.groups["Mapika"].tolist(),
                                "q_entropy_norm": diag._entropy(d.q, d.k).tolist()}
                if split == "routing":
                    index[split]["fold"] = folds.tolist()
            idx = index[split]
            need(d.ids == idx["uid"] and lengths.tolist() == idx["prompt_tokens"]
                 and d.k.tolist() == idx["K"], "Cannot pair arms")
            arm[split] = {}
            for method, par in (("s15", {}), ("adaptive_log", params)):
                stats = paired[split][name][method] = {}
                arm[split][method], ridge = _analyze(
                    d, lengths, counts[split], fixed_ww[split], method, par, stats,
                    folds if split == "routing" else None, cfg["reference_20"][name][method])
                if (name, split, method) == ("B2", "routing", "s15"):
                    report["B2_review"] = _review(tokenizer, cfg["tokenizer_revision"], batches, pairs, ridge)
    report["paired_differences"] = {s: _contrasts(paired[s]) for s in SPLITS}
    report["elapsed_before_publish_s"] = time.monotonic() - start
    out = root / "w1_06b_oracle"
    need(out.resolve() == out, "Unexpected output path")
    receipt = ck.save_verified_artifact(out, REPORT, report, {"stage": report["stage"]})
    _show(report, receipt)
    return {"report": report, "receipt": receipt}
