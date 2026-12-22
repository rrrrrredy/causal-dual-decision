"""Paired Train diagnostics. All probabilities are raw, with no fitted temperatures."""

import math
from collections import Counter

import numpy as np
from scipy.stats import rankdata

from . import decision as d, drafts, evaluate as ev


TAGS = tuple(f"{source}{i}" for source in "AB" for i in range(4)) + ("greedy", "empty")
TARGETS = ("q", "y")


def _score(row, before, closed, use):
    k = len(row["options"])
    for p in (before, closed):
        d.need(len(p) == k and all(0 <= v <= 1 for v in p) and abs(sum(p) - 1) < 2e-5,
               "Invalid conditional option probabilities")
    after = closed if use else before
    first, last, y = ev._top1(before), ev._top1(after), row["label"]
    targets = (row["target_distribution"], drafts.hard(row))
    return {"q": drafts.brier(before, targets[0]) - drafts.brier(after, targets[0]),
            "y": drafts.brier(before, targets[1]) - drafts.brier(after, targets[1]),
            "correct": last == y, "quadrant": ("R" if first == y else "W") + ("R" if last == y else "W"),
            "confidence": after[last], "wrong_up": last != y and after[last] > before[last]}


def annotate(item):
    """Keep all draws, failures and otherwise ineligible positives for later reuse."""
    row = item["row"]
    raw = item["s1"]["scale"]
    item["h_raw"] = -sum(p * math.log(max(p, 1e-45)) for p in raw) / math.log(len(raw))
    for g in item["candidates"]:
        valid = g["stop"] in ("natural", "empty")
        g["scores"] = {key: _score(row, p, g["p_closed"][key], valid)
                       for key, p in item["s1"].items()}
        if g["tag"] in ("greedy", "empty"):
            g["scores"]["native"] = _score(row, g["native_s1"], g["native_closed"], valid)
    # Winner is selected only on the named reference. No scale outcome enters R00/R10.
    item["selected"] = {}
    for source, start in enumerate((0, 4)):
        draws = item["candidates"][start:start+4]
        for j, key in enumerate(("A2", "scale")):
            valid = [g for g in draws if g["clean"] and g["scores"][key]["correct"]
                     and g["scores"][key]["q"] > 0]
            winner = max(valid, key=lambda g: g["scores"][key]["q"], default=None)
            item["selected"][f"R{source}{j}"] = winner["tag"] if winner else None


def _matrix(grid, ref, field):
    return np.asarray([[g["scores"][ref][field] for g in group] for group in grid])


def _ci(draws):
    return np.quantile(draws, [.025, .975]).tolist() if len(draws) else None


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def _estimate(v, weights):
    return {"mean": float(v.mean()), "ci95": _ci(weights @ v)}


def _stale(grid, target, weights):
    a2 = _matrix(grid, "A2", target)
    strong = _matrix(grid, "scale", target)
    condition = (a2 > 0) & _matrix(grid, "A2", "correct")
    clean = np.array([[g["clean"] for g in group] for group in grid])

    def rate(mask):
        count = mask.sum(1)
        lost = (mask & (strong <= 0)).sum(1)
        den, num = weights @ count, weights @ lost
        ok = den > 0
        return {"n": int(count.sum()), "stale": int(lost.sum()), "questions": int((count > 0).sum()),
                "rate": float(lost.sum()/count.sum()) if count.sum() else None,
                "ci95": _ci(num[ok]/den[ok]), "mean_scale_gain": _mean(strong[mask])}

    x, y = (rankdata(m, axis=1, method="average") - 2.5 for m in (a2, strong))
    denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    good = denom > 0
    rho = (x*y).sum(1)[good] / denom[good]
    winners = [m == m.max(axis=1, keepdims=True) for m in (a2, strong)]
    unique = (winners[0].sum(1) == 1) & (winners[1].sum(1) == 1)
    same = a2.argmax(1) == strong.argmax(1)
    return {"all": rate(condition), "clean": rate(condition & clean),
            "winner_agreement": float(same.mean()), "unique_winner_n": int(unique.sum()),
            "unique_winner_agreement": _mean(same[unique]),
            "spearman": _mean(rho), "spearman_n": len(rho), "constant_n": int((~good).sum())}


def _negative(records, start, count, ref, target):
    # Keep greedy separate from sampled draws. The unit here is a trajectory.
    samples = [(r, g, g["scores"][ref]) for r in records for g in r["candidates"][start:start+count]]
    failures = sum(g["stop"] != "natural" for _, g, _ in samples)
    pool = [(r, g, p) for r, g, p in samples if p[target] <= 0 and g["stop"] == "natural"]
    n = len(pool)

    def describe(rows):
        loss = [-p[target] for _, _, p in rows]
        return {"n": len(rows), "questions": len({r["id"] for r, _, _ in rows}),
                "clean": sum(g["clean"] for _, g, _ in rows), "share": len(rows)/n if n else None,
                "share_all": len(rows)/len(samples), "mean_loss": _mean(loss),
                "loss_per_draw": sum(loss)/len(samples)}

    groups = {}
    for entry in pool:
        r, g, p = entry
        k, h = len(r["row"]["options"]), r["h_raw"]
        bucket = "K2" if k == 2 else "K3-4" if k <= 4 else "K5-7" if k <= 7 else "K8" if k == 8 else "K9-16"
        entropy = "h>=0.6" if h >= .6 else "h<0.6"
        moderate = not p["correct"] and .45 <= p["confidence"] <= .90
        labels = [bucket, entropy, bucket + "/" + entropy, p["quadrant"]]
        if moderate:
            labels.append("moderate_wrong")
            if p["wrong_up"]:
                labels.append("moderate_wrong_up")
        if not p["correct"] and p["confidence"] >= .95:
            labels.append("wrong_ge95")
        for name in labels:
            groups.setdefault(name, []).append(entry)
    for name in ("moderate_wrong", "moderate_wrong_up", "wrong_ge95", "RW", "WW", "K5-7", "K5-7/h>=0.6",
                 "K2", "K3-4", "K8", "K9-16", "h>=0.6", "h<0.6"):
        groups.setdefault(name, [])
    return {"draws": len(samples), "fallback_zero_excluded": failures, "negative": describe(pool),
            "groups": {k: describe(rows) for k, rows in groups.items()}}


def _support(grid, margin):
    positive = pairs = 0
    for row in grid:
        clean = [g for g in row if g["clean"]]
        pos, neg = [], []
        for g in clean:
            p = g["scores"]["scale"]
            if p["correct"] and min(p["q"], p["y"]) > 0:
                pos.append(g)
            if max(p["q"], p["y"]) <= 0:
                neg.append(g)
        positive += bool(pos)
        pairs += any(min(g["scores"]["scale"][t] for t in TARGETS) >= margin
                     and g["body"] != bad["body"] for g in pos for bad in neg)
    return {"joint_positive_questions": positive, "distinct_pair_questions": pairs}


def _decision(cfg, generators, comparisons, table):
    a, b = generators["A"], generators["B"]
    stale = a["stale"]["q"]["all"]

    def improves(name, threshold):
        diff = comparisons[name]
        return (diff["q"]["mean"] > 0 and diff["y"]["mean"] >= threshold
                and diff["y"]["ci95"][0] > 0)

    enough = min(g["any_natural_rate"] for g in (a, b)) >= cfg["min_natural_coverage"]
    refresh_selector = (stale["questions"] >= cfg["min_condition_questions"]
                        and stale["rate"] is not None and stale["rate"] >= cfg["stale_rate"]
                        and a["joint_positive_questions"] >= cfg["min_positive_questions"]
                        and improves("R01-R00", cfg["material_gain"]))
    refresh_generator = (b["joint_positive_questions"] >= cfg["min_positive_questions"]
                         and improves("B_mean-A_mean", cfg["material_gain"]))
    pref = (b["distinct_pair_questions"] >= cfg["min_distinct_pairs"]
            and table["B_best_q"]["y"]["mean"] >= cfg["preference_gap"]
            and improves("B_best_q-greedy", cfg["preference_gap"])
            and improves("B_best_q-B_mean", cfg["preference_gap"]))
    thin = all(table[f"{src}_oracle_or_skip_{t}"][t]["ci95"][1] < cfg["material_gain"]
               for src in "AB" for t in TARGETS)
    tests = {"REFRESH_SFT": enough and (refresh_selector or refresh_generator),
             "PREFERENCE_REVIEW": enough and pref, "BUDGET_OR_TEACHER": enough and thin,
             "INCONCLUSIVE": True}
    branch = next(key for key in cfg["queue"] if tests[key])
    return {"suggestion": branch, "checks": tests, "adequate_closure": enough,
            "selector_signal": refresh_selector, "generator_signal": refresh_generator,
            "advisory_only": True, "message": {
                "REFRESH_SFT": "建议评审 100–200 步强参照 Refresh-SFT，未启动训练。",
                "PREFERENCE_REVIEW": "建议评审同题偏好优化，须约束强 S1 的绝对收益。",
                "BUDGET_OR_TEACHER": "两源四候选上界均薄，建议先对照长预算或更强教师，不能判定物理上限。",
                "INCONCLUSIVE": "证据不足或闭合覆盖不足，维持冻结。"}[branch]}


def summarize(records, cfg):
    n = len(records)
    d.need(n == 1024 and len({r["row"]["component"] for r in records}) == n
           and all(tuple(g["tag"] for g in r["candidates"]) == TAGS for r in records),
           "Expected 1024 independent, complete grids")
    # One bootstrap multiplicity per UID/component shared across all comparisons and all draws.
    rng = np.random.default_rng(cfg["seed"])
    weights = rng.multinomial(n, np.full(n, 1/n), size=cfg["bootstrap"]) / n
    rows = np.arange(n)
    arrays, table, generators, contrasts = {}, {}, {}, {}
    s1 = {t: np.array([drafts.brier(r["s1"]["scale"], r["row"]["target_distribution"]
                                    if t == "q" else drafts.hard(r["row"])) for r in records]) for t in TARGETS}

    def report(name, values, selected=None):
        arrays[name] = values
        result = {t: {**_estimate(v, weights), "post_brier": float((s1[t] - v).mean())}
                  for t, v in values.items()}
        if selected is not None:
            result.update(selected=int(selected.sum()), coverage=float(selected.mean()),
                          conditional={t: _mean(v[selected]) for t, v in values.items()})
        table[name] = result

    for j, label in ((8, "greedy"), (9, "empty")):
        for ref, suffix in (("native", ""), ("scale", "_replay")):
            scores = [r["candidates"][j]["scores"][ref] for r in records]
            report(label + suffix, {t: np.array([p[t] for p in scores]) for t in TARGETS})

    for source, start in enumerate((0, 4)):
        label = "AB"[source]
        grid = [r["candidates"][start:start+4] for r in records]
        draws = [g for group in grid for g in group]
        generators[label] = {
            "draws": len(draws), "stops": dict(Counter(g["stop"] for g in draws)),
            "natural_rate": sum(g["stop"] == "natural" for g in draws)/len(draws),
            "clean_rate": sum(g["clean"] for g in draws)/len(draws),
            "any_natural_rate": sum(any(g["stop"] == "natural" for g in group) for group in grid)/n,
            "stale": {t: _stale(grid, t, weights) for t in TARGETS},
            **_support(grid, cfg["pair_win_margin"])}
        values = {t: _matrix(grid, "scale", t) for t in TARGETS}
        report(label + "_mean", {t: v.mean(1) for t, v in values.items()})
        for t, v in values.items():
            # Pure Best-of-4 must pick a draw, even when all four are harmful.
            idx = v.argmax(1)
            chosen = {metric: scores[rows, idx] for metric, scores in values.items()}
            report(label + "_best_" + t, chosen)
            keep = chosen[t] > 0
            report(label + "_oracle_or_skip_" + t, {k: col*keep for k, col in chosen.items()}, keep)

        for j in range(2):
            arm = f"R{source}{j}"
            tags = [r["selected"][arm] for r in records]
            take = np.array([tag is not None for tag in tags])
            which = np.array([TAGS.index(tag)-start if tag is not None else 0 for tag in tags])
            d.need(((which >= 0) & (which < 4)).all(), "Generator/selector mismatch")
            report(arm, {t: v[rows, which]*take for t, v in values.items()}, take)

    for left, right in (("R10", "R00"), ("R11", "R01"), ("R01", "R00"), ("R11", "R10"),
                        ("B_mean", "A_mean"), ("B_best_q", "greedy"), ("B_best_q", "B_mean"),
                        ("B_best_q", "greedy_replay"), ("B_best_y", "greedy"), ("greedy", "empty")):
        contrasts[f"{left}-{right}"] = {
            t: _estimate(arrays[left][t] - arrays[right][t], weights) for t in TARGETS}
    negative = {name: {t: _negative(records, start, count, ref, t) for t in TARGETS}
                for name, start, count, ref in (("B", 4, 4, "scale"), ("greedy", 8, 1, "native"))}
    return {"generators": generators, "table": table, "paired": contrasts, "negative": negative,
            "scale_s1": {t: float(v.mean()) for t, v in s1.items()},
            "greedy_stops": dict(Counter(r["candidates"][8]["stop"] for r in records)),
            "decision": _decision(cfg, generators, contrasts, table),
            "protocol": {
                "grid": "A=base, B=step800. Four matched W1-04 style-0 draws each, shared by both scorers.",
                "native": "Greedy and empty use deployment P. Their *_replay rows use block scoring.",
                "readout": "Raw FP32 option slices at P and after the candidate. Half-sum Brier.",
                "R": "R00/R10 use A2. R01/R11 reuse scale labels for selection and evaluation. "
                     "Pick max positive q gain among clean, correct completions. No winner falls back to S1.",
                "fallback": "Non-closure gives delta=0. Forced-closure probabilities are saved for review.",
                "stale": "All four draws before selection. Correct means hard argmax match under A2.",
                "ranking": "First tie by draw order. Average ranks for Spearman. Omit constant rows, report n.",
                "upper_bounds": "Best and oracle use labels. Oracle_or_skip may also stay at S1.",
                "negative": "Natural delta<=0. share within that target's negatives. "
                            "wrong_up compares the final wrong option to the same option before thought.",
                "ci95": "Paired component percentile intervals, fixed models and stored draws only."}}


def show(result, artifact):
    def fmt(v):
        return "n/a" if v is None else f"{v:.4f}"

    print("\nAll 4 draws before selection    stale / eligible   questions    rate     winner   Spearman (n)")
    for src, info in result["generators"].items():
        print(f'{src}: natural={info["natural_rate"]:.2%}, joint positives={info["joint_positive_questions"]}, '
              f'distinct pairs={info["distinct_pair_questions"]}')
        for t, obj in info["stale"].items():
            s = obj["all"]
            print(f'  {src}/{t}   {s["stale"]:4}/{s["n"]:<4}  uid={s["questions"]:4}  '
                  f'{fmt(s["rate"])}  {fmt(obj["winner_agreement"])}  '
                  f'{fmt(obj["spearman"])} (n={obj["spearman_n"]})')
    print("\nAll 1,024 UIDs              Δq         Δhard     final hard Brier   selected")
    for key, point in result["table"].items():
        print(f'{key:23} {point["q"]["mean"]:+.6f}  {point["y"]["mean"]:+.6f}   '
              f'{point["y"]["post_brier"]:.6f}        {point.get("selected", "-")}')
    print("\nPaired contrasts           Δq         Δhard       95% CI hard")
    for key, dif in result["paired"].items():
        lo, hi = dif["y"]["ci95"]
        print(f'{key:24} {dif["q"]["mean"]:+.6f}  {dif["y"]["mean"]:+.6f}  [{lo:+.6f}, {hi:+.6f}]')
    for src, values in result["negative"].items():
        for t, profile in values.items():
            print(f'\n{src}/{t} natural nonpositive={profile["negative"]["n"]}  n / share / mean loss')
            for key in ("moderate_wrong", "moderate_wrong_up", "wrong_ge95", "RW", "WW",
                        "K5-7", "h>=0.6", "K5-7/h>=0.6"):
                x = profile["groups"][key]
                print(f'  {key:20} {x["n"]:4}   {fmt(x["share"])}   {fmt(x["mean_loss"])}')
    tip = result["decision"]
    print("\n", tip["suggestion"], tip["message"])
    name, sha = next(iter(artifact.ref["files"].items()))
    print(artifact.file(name), "\nreport SHA-256", sha, "\nmanifest SHA-256", artifact.sha, flush=True)
