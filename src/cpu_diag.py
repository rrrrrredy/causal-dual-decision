"""W1-06A. CPU-only development diagnostics from frozen W1-05 probabilities."""

import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from scipy.stats import rankdata

from . import checkpoint as ck
from .diag_inputs import digest, load_inputs, need


BUDGETS = (0, 10, 20, 30, 50, 100)
FOLDS = 5
PENALTY = 10.0
NEAR_ZERO = 0.05
FEATURES = ("raw_H", "cal_H", "raw_gap", "cal_gap", "raw_top", "cal_top", "K", "log_prompt_len")


def _brier(p, target):
    return 0.5 * np.square(p - target).sum(1)


def _entropy(p, k):
    return -(p * np.log(np.maximum(p, 1e-45))).sum(1) / np.log(k)


def _scale(p, k, t):
    w = np.maximum(p, 1e-45) ** (1.0 / t)
    w[np.arange(p.shape[1]) >= k[:, None]] = 0.0
    return w / w.sum(1, keepdims=True)


def _pre_features(raw, p1, k, prompt_len):
    # Only quantities available at the S1 decision boundary.
    def values(p):
        runner_up, top = np.sort(p, axis=1)[:, -2:].T
        return _entropy(p, k), top - runner_up, top

    h, gap, top = values(raw)
    ht, gt, tt = values(p1)
    return np.column_stack((h, ht, gap, gt, top, tt, k, np.log(prompt_len)))


class _Batch:
    def __init__(self, data, temps):
        rows, pairs = zip(*data)
        self.ids = [r["id"] for r in rows]
        self.tie = np.array([hashlib.sha256(uid.encode()).hexdigest() for uid in self.ids])
        self.component = np.array([r["component"] for r in rows])
        self.k = np.array([len(p["s1"]) for p in pairs])
        self.y = np.array([r["label"] for r in rows])
        need(((self.k >= 2) & (self.k <= 16) & (self.y >= 0) & (self.y < self.k)).all(),
             "Invalid label or K")
        self.hard = np.eye(16)[self.y]
        self.stop = np.array([p["stop"] for p in pairs])
        self.natural = self.stop == "natural"
        self.tokens = np.array([p["tokens"] for p in pairs])
        lengths = np.array([p["prompt_len"] for p in pairs])
        need(set(self.stop) <= {"natural", "limit", "special"} and (lengths > 0).all()
             and ((self.tokens > 0) & (self.tokens <= 64)).all(), "Invalid trajectory")

        def vectors(records, key):
            out = np.zeros_like(self.hard)
            for i, (item, k) in enumerate(zip(records, self.k, strict=True)):
                need(len(item[key]) == k, f"Wrong K: {key}")
                out[i, :k] = item[key]
            need((out >= 0).all() and np.isfinite(out).all()
                 and np.allclose(out.sum(1), 1, atol=2e-5, rtol=0), f"Bad probabilities: {key}")
            return out

        self.q = vectors(rows, "target_distribution")
        self.raw = vectors(pairs, "s1")
        self.closed = vectors(pairs, "p_closed")
        self.p1 = _scale(self.raw, self.k, temps["T1"])
        self.x = _pre_features(self.raw, self.p1, self.k, lengths)
        self.p15 = _scale(self.closed, self.k, temps["T2"])
        self.p15[~self.natural] = self.p1[~self.natural]
        self.hdiff = _entropy(self.p1, self.k) - _entropy(self.p15, self.k)
        self.b1, self.b15 = _brier(self.p1, self.hard), _brier(self.p15, self.hard)
        self.ww = (self.p1.argmax(1) != self.y) & (self.p15.argmax(1) != self.y)
        src = [r["source_dataset"].casefold().removeprefix("https://").removeprefix("http://")
               .rstrip("/") for r in rows]
        mapika = np.array(src) == "github.com/mapika/decider"
        self.groups = {"all": np.ones(len(rows), bool), "Mapika": mapika, "other": ~mapika}


def _confidence(p, y):
    top = p.max(1)
    hit = p.argmax(1) == y
    n, m = len(y), int(hit.sum())
    auc = ((rankdata(top)[hit].sum() - m * (m + 1) / 2) / (m * (n - m))
           if 0 < m < n else None)
    # Binned binary correctness proxy only, not the multiclass resolution term.
    bins = np.minimum((top * 10).astype(int), 9)
    ece = reliability = resolution = 0.0
    for b in np.unique(bins):
        sel = bins == b
        gap = top[sel].mean() - hit[sel].mean()
        ece += sel.mean() * abs(gap)
        reliability += sel.mean() * gap ** 2
        resolution += sel.mean() * (hit[sel].mean() - hit.mean()) ** 2
    uncertainty = hit.mean() * (1.0 - hit.mean())
    binary = np.mean((top - hit) ** 2)
    return {"acc": hit.mean(), "confidence": top.mean(), "gap": top.mean() - hit.mean(),
            "AUROC": auc, "ECE": ece, "top1_binary_10bin_proxy": {
                "brier": binary, "reliability": reliability, "resolution": resolution,
                "uncertainty": uncertainty, "residual": binary - (reliability - resolution + uncertainty)}}


def _ww_parts(d, mask):
    if not mask.any():
        return {"n": 0}

    def parts(p):
        v, y = p[mask], d.y[mask]
        py = v[np.arange(len(y)), y]
        wrong = v * (1.0 - d.hard[mask])
        sq = np.square(wrong).sum(1)
        rank = 1 + (v > py[:, None]).sum(1) + (
            (v == py[:, None]) & (np.arange(v.shape[1]) < y[:, None])).sum(1)
        return rank, {"p_y": py.mean(), "rank": rank.mean(), "entropy": _entropy(v, d.k[mask]).mean(),
                      "max_wrong": wrong.max(1).mean(), "wrong_concentration": (sq / (1 - py)**2).mean(),
                      "true_term": 0.5 * np.mean((1 - py)**2), "wrong_term": 0.5 * sq.mean()}

    r1, s1 = parts(d.p1)
    r2, s2 = parts(d.p15)
    true = s1["true_term"] - s2["true_term"]
    wrong = s1["wrong_term"] - s2["wrong_term"]
    need(abs(true + wrong - (d.b1 - d.b15)[mask].mean()) < 1e-10, "WW split mismatch")
    return {"n": int(mask.sum()), "s1": s1, "s15": s2, "gain_true": true, "gain_wrong": wrong,
            "gain": true + wrong, "rank_better": int((r2 < r1).sum()), "rank_worse": int((r2 > r1).sum()),
            "rank_equal": int((r1 == r2).sum()), "changed_wrong_choice": int(
                (d.p1[mask].argmax(1) != d.p15[mask].argmax(1)).sum())}


def _diagnose(d):
    def condition(ix):
        if not ix.any():
            return {"n": 0}
        ww = d.ww & ix
        return {"n": int(ix.sum()), "WW": _ww_parts(d, ww),
                "ww_contribution": (d.b1 - d.b15)[ww].sum() / ix.sum(),
                "s1": {**_confidence(d.p1[ix], d.y[ix]), "H_Brier": d.b1[ix].mean()},
                "s15": {**_confidence(d.p15[ix], d.y[ix]), "H_Brier": d.b15[ix].mean()}}

    bins = np.digitize(_entropy(d.q, d.k), [1 / 3, 2 / 3])
    return {"natural": int(d.natural.sum()), "source": {k: condition(v) for k, v in d.groups.items()},
            "K": {str(k): condition(d.k == k) for k in np.unique(d.k)},
            "soft_H": {s: condition(bins == i) for i, s in enumerate(("[0,1/3)", "[1/3,2/3)", "[2/3,1]"))}}


def _review(d, data, tokenizer, revision):
    if tokenizer is None:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        path = hf_hub_download("Qwen/Qwen3.5-4B", "tokenizer.json", revision=revision)
        tokenizer = Tokenizer.from_file(path)
    else:
        observed = (getattr(tokenizer, "init_kwargs", None) or {}).get("_commit_hash")
        need(not observed or observed == revision, "Wrong tokenizer revision")
        tokenizer = getattr(tokenizer, "backend_tokenizer", tokenizer)
    gain = d.b1 - d.b15
    order = sorted(np.flatnonzero(d.ww), key=lambda i: (gain[i], d.ids[i]))
    samples = []
    for i in order[:12]:
        k = int(d.k[i])
        body = data[i][1]["body"]
        samples.append({"id": d.ids[i], "K": k, "delta_B": gain[i], "stop": str(d.stop[i]),
                        "answer": chr(65 + int(d.y[i])), "body": body,
                        "text": tokenizer.decode(body, skip_special_tokens=False),
                        "s1_raw": d.raw[i, :k].tolist(), "p_closed_raw": d.closed[i, :k].tolist(),
                        "s1_T1": d.p1[i, :k].tolist(), "s15_T2_fallback": d.p15[i, :k].tolist()})
    return samples


def _pool(d, name, params):
    if name == "s15":
        return d.p15, d.natural.astype(float)
    w = (expit(params["a"] + params["b"] * d.hdiff)
         if name == "adaptive_log" else np.full(len(d.y), params["alpha"]))
    w = np.where(d.natural, w, 0.0)
    a = w[:, None]
    if name == "linear":
        p = (1 - a) * d.p1 + a * d.p15
    else:
        p = d.p1 ** (1 - a) * d.p15 ** a
        p /= p.sum(1, keepdims=True)
    # Preserve exact ties and zero gain for every fallback and endpoint.
    p[w == 0] = d.p1[w == 0]
    p[w == 1] = d.p15[w == 1]
    need(np.isfinite(p).all() and np.allclose(p.sum(1), 1), "Invalid pool")
    return p, w


def _fit_pools(cal):
    # Only calibrated predictions and hard targets from Calibration reach this fit.
    direction = cal.p15 - cal.p1
    norm = np.square(direction).sum()
    alpha = np.sum(direction * (cal.hard - cal.p1)) / norm if norm else 0.0

    def loss(name, params):
        return _brier(_pool(cal, name, params)[0], cal.hard).mean()

    def scalar(a):
        return loss("log", {"alpha": a})

    result = minimize_scalar(scalar, bounds=(0, 1), method="bounded")
    need(result.success, "Global log-pool fit failed")
    best = min((0.0, result.x, 1.0), key=scalar)
    adaptive = minimize(lambda ab: loss("adaptive_log", {"a": ab[0], "b": ab[1]}),
                        [0.0, 0.0], method="L-BFGS-B", bounds=[(-12, 12)] * 2,
                        options={"gtol": 1e-8})
    need(adaptive.success, f"Adaptive log-pool fit failed: {adaptive.message}")
    return {"s15": {}, "linear": {"alpha": float(np.clip(alpha, 0, 1))},
            "log": {"alpha": float(best)}, "adaptive_log": {"a": adaptive.x[0], "b": adaptive.x[1]}}


def _alpha(w):
    if not w.size:
        return {"n": 0, "mean": None, "near_zero": True}
    return {"n": int(w.size), "mean": w.mean(), "p05_p50_p95": np.quantile(w, [.05, .5, .95]).tolist(),
            "near_zero_fraction": (w <= NEAR_ZERO).mean(), "near_zero": bool(w.mean() <= NEAR_ZERO)}


def _gain_summary(d, p, w):
    loss = _brier(p, d.hard)
    ww = d.ww  # Fixed pre-fusion cohort. Do not reselect errors after pooling.
    return {"H_Brier": loss.mean(), "S_Brier": _brier(p, d.q).mean(),
            "accuracy": (p.argmax(1) == d.y).mean(), "gain_vs_S1": (d.b1 - loss).mean(),
            "gain_vs_S15": (d.b15 - loss).mean(), "natural_alpha": _alpha(w[d.natural]),
            "WW_n": int(ww.sum()), "WW_Brier": loss[ww].mean() if ww.any() else None,
            "WW_gain_vs_S1": (d.b1 - loss)[ww].mean() if ww.any() else None,
            "WW_recovery_vs_S15": (d.b15 - loss)[ww].mean() if ww.any() else None,
            "WW_contribution": (d.b1 - loss)[ww].sum() / len(d.y)}


def _folds(components):
    unique, counts = np.unique(components, return_counts=True)
    need(len(unique) >= FOLDS, "Not enough distinct routing components")
    groups = sorted(zip(unique.tolist(), counts.tolist()), key=lambda kv: (-kv[1], digest((42, kv[0]))))
    load = [0] * FOLDS
    owner = {}
    for group, n in groups:
        fold = load.index(min(load))
        load[fold] += n
        owner[group] = fold
    return np.array([owner[c] for c in components])


def _gate_scores(x_train, gain_train, x):
    """Train-only normalization, labels, magnitudes and class balance. Score S1 features only."""
    mu, sd = x_train.mean(0), x_train.std(0)
    sd[sd < 1e-12] = 1.0
    z, v = (x_train - mu) / sd, (x - mu) / sd

    def ridge(design, target):
        # The two conditional subsets generally have nonzero feature means.
        center, intercept = design.mean(0), target.mean()
        design = design - center
        coef = np.linalg.solve(design.T @ design + PENALTY * np.eye(z.shape[1]),
                               design.T @ (target - intercept))
        return intercept + (v - center) @ coef

    pos = gain_train > 0
    if pos.all() or not pos.any():
        prob = np.full(len(x), pos.mean())
    else:
        def logistic(beta):
            logit = beta[0] + z @ beta[1:]
            residual = expit(logit) - pos
            loss = np.sum(np.logaddexp(0, logit) - pos * logit) + PENALTY * (beta[1:] @ beta[1:]) / 2
            return loss, np.r_[residual.sum(), z.T @ residual + PENALTY * beta[1:]]

        fit = minimize(logistic, np.zeros(z.shape[1] + 1), jac=True, method="L-BFGS-B")
        need(fit.success, f"Gain classifier fit failed: {fit.message}")
        prob = expit(fit.x[0] + v @ fit.x[1:])

    def magnitude(ix):
        if not ix.any():
            return np.zeros(len(x))
        return np.clip(ridge(z[ix], abs(gain_train[ix])), 0, 1)

    return {"raw_entropy": x[:, 0], "calibrated_entropy": x[:, 1], "margin": -x[:, 2],
            "ridge": ridge(z, gain_train), "gain_classifier": prob,
            "two_stage": prob * magnitude(pos) - (1 - prob) * magnitude(~pos)}


def _crossfit(x, gain, folds, tie):
    # Each cutoff, including its tie-break, is determined on four folds only.
    scores, actions, audit = {}, {}, []
    for f in range(FOLDS):
        test = folds == f
        train = ~test
        n = int(train.sum())
        fitted = _gate_scores(x[train], gain[train], x)
        cutoffs = {}
        for name, score in fitted.items():
            need(np.isfinite(score).all(), f"Nonfinite scores: {name}")
            if name not in actions:
                scores[name] = np.empty(len(x))
                actions[name] = {pct: np.zeros(len(x), bool) for pct in BUDGETS}
            scores[name][test] = score[test]
            order = np.flatnonzero(train)[np.lexsort((tie[train], -score[train]))]
            cutoffs[name] = {}
            for pct in BUDGETS:
                k = n * pct // 100
                if pct in (0, 100):
                    selected = np.full(len(x), pct == 100)
                else:
                    last = order[k - 1]
                    cutoff, key = score[last], tie[last]
                    selected = (score > cutoff) | ((score == cutoff) & (tie <= key))
                    cutoffs[name][str(pct)] = [float(cutoff), str(key)]
                need(int(selected[train].sum()) == k, "Threshold mismatch")
                actions[name][pct][test] = selected[test]
        audit.append({"fold": f, "train_n": n, "test_n": int(test.sum()), "cutoffs": cutoffs})
    return scores, actions, audit


def _outcomes(d, p):
    # Positive means better than the calibrated S1 on that same row.
    return np.column_stack((d.b1 - _brier(p, d.hard),
                            _brier(d.p1, d.q) - _brier(p, d.q),
                            (p.argmax(1) == d.y).astype(float) - (d.p1.argmax(1) == d.y),
                            d.tokens, d.ww))


def _point(d, changes, selection, ix):
    # A scalar is an analytic uniform random policy. Match actual counts within each
    # reported group, after global allocation. No source-specific reranking.
    if not ix.any():
        return {"n": 0}
    delta = changes[ix]
    random = np.isscalar(selection)
    if random:
        rate = float(selection)
        weights = np.full(len(delta), rate)
    else:
        weights = selection[ix].astype(float)
        rate = weights.mean()
    hard, soft, acc, tokens, ww = weights @ delta / len(delta)
    matched = rate * delta[:, 0].mean()
    b1 = d.b1[ix].mean()
    if random or rate in (0, 1):
        hard = matched
    return {"n": len(delta), "upgrades": rate * len(delta) if random else int(weights.sum()),
            "rate": rate, "H_Brier": b1 - hard, "S_Brier": _brier(d.p1[ix], d.q[ix]).mean() - soft,
            "accuracy": (d.p1[ix].argmax(1) == d.y[ix]).mean() + acc, "tokens": tokens,
            "matched_random_Brier": b1 - matched, "G_absolute": hard, "G_relative": hard - matched,
            "WW_share_of_upgrades": ww / rate if rate else None,
            "WW_contribution": np.mean(weights * delta[:, 0] * delta[:, 4])}


def _curves(d, changes, scores, actions):
    result = {"threshold": {}, "exact_replay": {}}
    # Descriptive only. Never feed this ordering into a train-fold cutoff or A6.
    ranks = {key: np.argsort(np.lexsort((d.tie, -score))) for key, score in scores.items()}
    for pct in BUDGETS:
        k = len(d.y) * pct // 100
        threshold = {"random": pct / 100, **{key: acts[pct] for key, acts in actions.items()}}
        exact = {"random": k / len(d.y), **{key: order < k for key, order in ranks.items()}}
        for kind, policies in (("threshold", threshold), ("exact_replay", exact)):
            result[kind][str(pct)] = {
                group: {key: _point(d, changes, policy, ix) for key, policy in policies.items()}
                for group, ix in d.groups.items()}
    return result


def _arm(d, name, params, folds):
    p, w = _pool(d, name, params)
    changes = _outcomes(d, p)
    scores, actions, audit = _crossfit(d.x, changes[:, 0], folds, d.tie)
    curves = _curves(d, changes, scores, actions)
    summary = _gain_summary(d, p, w)
    for f, record in enumerate(audit):
        test = folds == f
        ww = test & d.ww
        record["WW_n"] = int(ww.sum())
        record["WW_recovery_vs_S15"] = ((d.b15 - _brier(p, d.hard))[ww].mean() if ww.any() else None)
        record["primary"] = {gate: _point(d, changes, masks[20], test) for gate, masks in actions.items()}

    # Stability is descriptive development evidence, never a retrospective G4 verdict.
    improved = sum(int((r["WW_recovery_vs_S15"] or 0) > 0) for r in audit)
    summary["WW_positive_folds"] = improved
    summary["stable_WW_recovery"] = bool((summary["WW_recovery_vs_S15"] or 0) > 0 and improved >= 3)
    evidence = {}
    for gate, masks in actions.items():
        point = curves["threshold"]["20"]["all"][gate]
        selected_alpha = _alpha(w[masks[20] & d.natural])
        by_fold = [r["primary"][gate] for r in audit]
        repeat = sum(int(r["G_absolute"] > 0 and r["G_relative"] > 0) for r in by_fold)
        signal = (0 < point["rate"] <= 0.20 and point["G_absolute"] > 0
                  and point["G_relative"] >= 0.002 and repeat >= 3)
        evidence[gate] = {"selected_natural_alpha": selected_alpha, "dual_positive_folds": repeat,
                          "repeatable_gain": bool(signal),
                          "candidate": bool(signal and summary["stable_WW_recovery"]
                                            and not selected_alpha["near_zero"]
                                            and not summary["natural_alpha"]["near_zero"])}
    return {"summary": summary, "curves": curves, "folds": audit, "A6": evidence}


def _decision(arms):
    candidates, signals, recoveries = [], [], []
    for name, arm in arms.items():
        if arm["summary"]["stable_WW_recovery"] and not arm["summary"]["natural_alpha"]["near_zero"]:
            recoveries.append(name)
        for gate, ev in arm["A6"].items():
            key = f"{name}/{gate}"
            if ev["candidate"]:
                candidates.append(key)
            if ev["repeatable_gain"]:
                signals.append(key)
    if candidates:
        note = "先锁定候选与协议，在独立分区复核。允许全升级收益为负。"
    elif recoveries:
        note = "融合有恢复信号，先复核免费 S1 特征与收益建模。当前组合不足以进验收。"
    elif signals:
        note = "存在条件升级信号，仍须排除融合权重退化或 WW 恢复不稳定。"
    else:
        note = "未见可重复且满足预算的双收益组合，检查 Stage B 的草稿选择偏差。"
    return {"direction": "继续路线 A 进验收" if candidates else "转路线 B 修 Stage B",
            "note": note, "candidates": candidates, "repeatable_gain": signals,
            "nondegenerate_WW_recovery": recoveries,
            "rule": "OOF 20% threshold only. 0 < rate <= .20, G_absolute > 0, G_relative >= .002, "
                    "both gains positive in >=3/5 folds. Fixed WW recovery vs S15 positive overall "
                    "and in >=3/5 folds. Natural mean alpha > .05 overall and on upgrades. "
                    "Development screen only. No formal acceptance or automatic training."}


def _show(report, receipt):
    def fmt(x):
        return "n/a" if x is None else f"{x:+.5f}"

    print("\n[A2] WW 均值收益 = 正确项 + 错误项 | 正确选项排名 | 置信度 AUROC")
    for split, detail in report["A2"].items():
        row = detail["source"]["all"]
        ww = row["WW"]
        rank = (f'{ww["s1"]["rank"]:.2f} → {ww["s15"]["rank"]:.2f}' if ww["n"] else "n/a")
        print(f'{split:11} n={ww["n"]:3} {fmt(ww.get("gain"))} = {fmt(ww.get("gain_true"))} '
              f'+ {fmt(ww.get("gain_wrong"))} | {rank} | '
              f'{fmt(row["s1"]["AUROC"])} → {fmt(row["s15"]["AUROC"])}')
    print(f'Routing WW 草稿抽检 {len(report["routing_WW_review"])} 条，详见报告 routing_WW_review')
    print("\n[A3] Routing      校准集参数             自然 α均值  α≤.05    ΔB vs S1   WW 恢复 vs S15")
    for name, arm in report["arms"].items():
        params = " ".join(f"{k}={v:.4f}" for k, v in report["fits"][name]["params"].items())
        s = arm["summary"]
        a = s["natural_alpha"]
        print(f'{name:14} {params or "fixed":24} {fmt(a["mean"])}   {a.get("near_zero_fraction", 1):6.1%}  '
              f'{fmt(s["gain_vs_S1"])}      {fmt(s["WW_recovery_vs_S15"])} '
              f'({s["WW_positive_folds"]}/5) {"α≈0" if a["near_zero"] else ""}')
    print("\n[A4–A5] Routing 折外阈值 | 每格为实际升级 % / 绝对收益 / 相对收益，收益 ×1000")
    print(f'{"pool / gate":30}' + "".join(f"{k:>18}%" for k in BUDGETS))
    for name, arm in report["arms"].items():
        curve = arm["curves"]["threshold"]
        for gate in curve["0"]["all"]:
            line = []
            for pct in BUDGETS:
                v = curve[str(pct)]["all"][gate]
                line.append(f'{100*v["rate"]:.1f}/{1000*v["G_absolute"]:+.2f}/{1000*v["G_relative"]:+.2f}')
            print(f"{name + ' / ' + gate:30}" + "".join(f"{s:>19}" for s in line))
    print("\n[余量] 行数/组件数 | 剔除工作集组件 → 再剔除长度筛查过的组件，未复核新题长度")
    for split, row in report["inventory"].items():
        print(f'{split:11} {row["after_work_rows"]}/{row["after_work_components"]} → '
              f'{row["eligible_rows"]}/{row["eligible_components"]}')
    verdict = report["A6"]
    print("[A6] 开发建议", verdict["direction"], verdict["note"], *verdict["candidates"])
    print(Path(receipt["path"]).with_name("w1_06a_report.json"))
    print("report SHA-256", receipt["files"]["w1_06a_report.json"])
    print("manifest SHA-256", receipt["manifest_sha256"], flush=True)


def run_w1_06a(tokenizer=None):
    """Read approved Drive artifacts, run on the CPU, publish a fresh verified report."""
    root, pins, data, counts, temps = load_inputs()
    cal = _Batch(data["calibration"], temps)
    route = _Batch(data["routing"], temps)
    params = _fit_pools(cal)
    folds = _folds(route.component)
    fold_meta = []
    for i in range(FOLDS):
        test = folds == i
        groups = set(route.component[test])
        need(groups and groups.isdisjoint(route.component[~test]), "Cross-fold component leak")
        fold_meta.append({"fold": i, "n": int(test.sum()), "components": len(groups),
                          "components_sha256": digest(sorted(groups))})
    print("[A3–A5] Calibration fit complete | Routing fold sizes", [f["n"] for f in fold_meta], flush=True)
    arms = {name: _arm(route, name, par, folds) for name, par in params.items()}
    report = {
        "stage": "W1-06A", "scope": "4B development only", "temperatures": temps,
        "inputs": pins, "inventory": counts, "folds": fold_meta,
        "code_sha256": {p.name: ck.sha256_file(p) for p in (
            Path(__file__), Path(__file__).with_name("diag_inputs.py"), Path(ck.__file__))},
        "protocol": {
            "target": "0.5 * sum((p - one_hot(label))^2). S15 reverts to S1 unless natural.",
            "features": list(FEATURES), "penalty": PENALTY, "margin": "negative raw S1 top gap",
            "entropy": "natural log / log(K) for S1, S15 and q. Adaptive a,b bounded to [-12,12].",
            "folds": "Component size descending, seed 42 digest ties, least loaded fold first.",
            "threshold": "Train-only cutoffs, SHA256(ID) ties. No group reranking.",
            "exact_replay": "OOF score ranking only, floor(n * budget). Not used by A6.",
            "random": "Uniform expectation. G_relative matches each policy's actual subgroup rate.",
            "WW": "Fixed calibrated S1 and effective S15 both wrong. Recovery = B(S15)-B(pool).",
            "inventory": "W1-02 component-disjoint counts only. Untested prompt length and provenance.",
        },
        "A2": {"calibration": _diagnose(cal), "routing": _diagnose(route)},
        "routing_WW_review": _review(route, data["routing"], tokenizer, pins["tokenizer_revision"]),
        "fits": {name: {"params": par, "calibration": _gain_summary(cal, *_pool(cal, name, par))}
                 for name, par in params.items()},
        "arms": arms, "A6": _decision(arms),
    }
    out = root / "w1_06a"
    need(out.resolve() == out, "Unexpected output directory")
    receipt = ck.save_verified_artifact(out, "w1_06a_report.json", report, {"stage": "W1-06A"})
    _show(report, receipt)
    return {"report": report, "receipt": receipt}
