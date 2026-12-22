"""Paired native-prefix evidence. Each independent component contributes one question."""

import math
from collections import Counter
from itertools import combinations

import numpy as np
from scipy.stats import binomtest, rankdata

from . import decision as d, drafts, evaluate as ev, refresh_metrics as prior, train

TAGS = ("greedy", "draw0", "draw1", "draw2", "draw3", "empty")
TARGETS = ("q", "y")
CONTRASTS = {"G_best_fixed": "s1", "D_greedy": "greedy", "D_mean": "mean_4", "D_empty": "empty"}


def annotate(record, row):
    p = record["s1"]
    p1, p2 = sorted(p, reverse=True)[:2]
    record.update(K=len(p), h_raw=-sum(v * math.log(max(v, 1e-45)) for v in p) / math.log(len(p)),
                  duel=4*p1*p2, mapika=train._mapika(row["source_dataset"]),
                  s1_loss={"q": drafts.brier(p, row["target_distribution"]),
                           "y": drafts.brier(p, drafts.hard(row))})
    for g in record["candidates"]:
        use = g["stop"] in ("natural", "empty")
        g["score"] = prior._score(row, p, g["p_closed"], use)
        g["replay"] = prior._score(row, p, g["p_replay"], use)
        d.need(not g["clean"] or (g["stop"] == "natural" and math.isfinite(g["mean_logp"])),
               "Invalid likelihood for a compliant draft")


def _rate(count, n):
    count, n = int(count), int(n)
    if not n:
        return {"count": count, "n": 0, "rate": None, "ci95": None}
    interval = binomtest(count, n).proportion_ci(confidence_level=.95, method="exact")
    return {"count": count, "n": n, "rate": count/n, "ci95": [float(v) for v in interval]}


def _table(records, field, weights=None):
    # Unclosed draws already carry zero gain. Best must take one draw. Only skip adds
    # the option to decline. Take both target scores from the same first winning draw.
    n = len(records)
    if not n:
        return {"n": 0, "policies": {}, "contrasts": {}}
    s1 = np.array([[r["s1_loss"][k] for k in TARGETS] for r in records])
    values = np.array([[[g[field][k] for k in TARGETS] for g in r["candidates"]] for r in records])
    draws = values[:, 1:5]
    policies = {"s1": np.zeros_like(s1), "empty": values[:, -1], "greedy": values[:, 0],
                "mean_4": draws.mean(axis=1)}
    for j, k in enumerate(TARGETS):
        winner = draws[np.arange(n), draws[:, :, j].argmax(axis=1)]
        policies["best_" + k] = winner
        policies["oracle_or_skip_" + k] = winner * (winner[:, j:j+1] > 0)

    def estimate(v):
        return prior._estimate(v, weights) if weights is not None else {"mean": float(v.mean())}

    table = {name: {k: {**estimate(v[:, j]), "brier": float((s1[:, j]-v[:, j]).mean())}
                    for j, k in enumerate(TARGETS)} for name, v in policies.items()}
    contrasts = {name: {k: estimate(policies["best_q"][:, j] - policies[ref][:, j])
                        for j, k in enumerate(TARGETS)} for name, ref in CONTRASTS.items()}
    return {"n": n, "policies": table, "contrasts": contrasts,
            "greedy_at_least_best": {k: int((policies["greedy"][:, j] >= policies["best_" + k][:, j]).sum())
                                     for j, k in enumerate(TARGETS)}}


def _association(gaps):
    # Descriptive only. Within-question comparisons are not independent observations.
    result = {"n": len(gaps), "pearson": None, "spearman": None}
    if gaps:
        x, y = np.array(gaps).T
        result.update(mean_logp_gap=float(x.mean()), mean_gain_gap=float(y.mean()))
        if np.ptp(x) and np.ptp(y):
            result.update(pearson=float(np.corrcoef(x, y)[0, 1]),
                          spearman=float(np.corrcoef(rankdata(x), rankdata(y))[0, 1]))
    return result


def _ranking(pairs):
    # For strict pairs the preferred completion is always on the left.
    gaps = {k: [(a["mean_logp"] - b["mean_logp"], a["score"][k] - b["score"][k])
                for a, b in pairs] for k in TARGETS}
    logp = [x for x, _ in gaps["q"]]
    return {"underestimated": _rate(sum(x < 0 for x in logp), len(logp)),
            "ties": sum(x == 0 for x in logp),
            "association": {k: _association(gaps[k]) for k in TARGETS}}


def _support(records, cfg):
    n = len(records)
    margin = cfg["decision"]["pair_win_margin"]
    ranked = sorted(records, key=lambda r: (-r["duel"], r["id"]))
    high = {r["id"] for r in ranked[:math.floor(n * cfg["high_duel_fraction"])]}
    groups = {k: [] for k in ("moderate_wrong_up_WW", "RW", "K5-7_high_h", "high_duel", "Mapika", "other")}
    pairs = {"draws_only": [], "greedy_negative": []}
    all_clean_pairs, choices = [], []
    raw_counts, clean_counts, outranked = [], [], []

    def eligible(g):
        s = g["score"]
        return s["correct"] and min(s["q"], s["y"]) >= margin

    def negative(g):
        return g["clean"] and max(g["score"]["q"], g["score"]["y"]) <= 0

    for r in records:
        greedy, *four, _ = r["candidates"]
        raw_counts.append(len({tuple(g["body"]) for g in four}))
        # Token-exact duplicates count towards draw frequency, never as a preference pair.
        distinct = {}
        for g in four:
            if g["clean"]:
                distinct.setdefault(tuple(g["body"]), g)
        clean = list(distinct.values())
        clean_counts.append(len(clean))
        all_clean_pairs.extend(combinations(clean, 2))
        positive = [g for g in clean if g["score"]["correct"] and min(g["score"][k] for k in TARGETS) > 0]
        strong = sorted((g for g in clean if eligible(g)),
                        key=lambda g: (-g["score"]["q"], -g["score"]["y"]))
        # A strong draft can be outranked even when the weaker alternative is not a strict loser.
        if strong:
            best = strong[0]
            rivals = [g for g in clean if g["score"]["q"] < best["score"]["q"]]
            if rivals:
                outranked.append(any(g["mean_logp"] > best["mean_logp"] for g in rivals))
        item = {"id": r["id"], "component": r["component"], "clean_distinct": len(clean),
                "unique_bodies": raw_counts[-1], "positive": len(positive), "strong": len(strong)}
        for key, pool in (("draws_only", clean), ("greedy_negative", [greedy])):
            # At most one pair per component and channel. No likelihood enters selection.
            bad = sorted((g for g in pool if negative(g)), key=lambda g: (g["score"]["q"], g["score"]["y"]))
            pair = next(((a, b) for a in strong for b in bad if a["body"] != b["body"]), None)
            item[key] = None
            if pair:
                pairs[key].append(pair)
                item[key] = [g["tag"] for g in pair]
        choices.append(item)
        s = greedy["score"]
        natural = greedy["stop"] == "natural"
        masks = {"moderate_wrong_up_WW": natural and s["quadrant"] == "WW" and s["wrong_up"]
                 and .45 <= s["confidence"] <= .90 and s["y"] <= 0,
                 "RW": natural and s["quadrant"] == "RW",
                 "K5-7_high_h": 5 <= r["K"] <= 7 and r["h_raw"] >= .6, "high_duel": r["id"] in high,
                 "Mapika": r["mapika"], "other": not r["mapika"]}
        for k, include in masks.items():
            if include:
                groups[k].append(item)

    def coverage(items):
        return {k: _rate(sum(bool(x[k]) for x in items), len(items))
                for k in ("positive", "strong", *pairs)}

    # Fixed draw order avoids orienting the descriptive correlations by either metric.
    all_association = {k: _association([(a["mean_logp"] - b["mean_logp"], a["score"][k] - b["score"][k])
                                        for a, b in all_clean_pairs]) for k in TARGETS}
    return {"diversity": {"mean_unique_bodies": float(np.mean(raw_counts)),
                          "histogram": dict(Counter(str(i) for i in raw_counts)),
                          "all_identical": _rate(raw_counts.count(1), n),
                          "two_distinct_clean": _rate(sum(i >= 2 for i in clean_counts), n)},
            "coverage": {"all": coverage(choices), **{k: coverage(v) for k, v in groups.items()}},
            "overlap": sum(all(x[k] for k in pairs) for x in choices),
            "ranking": {k: _ranking(v) for k, v in pairs.items()},
            "strong_outranked_by_lower_q": _rate(sum(outranked), len(outranked)),
            "all_distinct_clean_gap_association": all_association, "by_question": choices}


def _decide(cfg, main, any_natural, support):
    contrasts = main["contrasts"]
    pool = support["coverage"]["all"]
    enough = any_natural >= cfg["min_natural_coverage"]
    enough_pairs = max(pool[k]["rate"] for k in ("draws_only", "greedy_negative")) >= cfg["min_pair_rate"]
    a1 = {"natural_coverage": enough, "either_pair_rate": enough_pairs}
    for key, result in contrasts.items():
        hard = result["y"]
        a1[key + "_soft"] = result["q"]["mean"] > 0
        a1[key + "_hard"] = (hard["mean"] > cfg["empty_gap"] if key == "D_empty"
                             else hard["mean"] >= cfg["preference_gap"])
        if key != "G_best_fixed":
            a1[key + "_lower95"] = hard["ci95"][0] > 0
    a2 = {"natural_coverage": enough, "both_pair_rates_low": not enough_pairs}
    for k in TARGETS:
        upper = main["policies"]["oracle_or_skip_" + k][k]["ci95"][1]
        a2[k + "_oracle_upper_thin"] = upper < cfg["material_gain"]
    passed = {"A1": all(a1.values()), "A2": all(a2.values())}
    passed["A3"] = not any(passed.values())
    branch = next(k for k in cfg["queue"] if passed[k])
    return {"branch": branch, "checks": {"A1": a1, "A2": a2}, "passed": passed,
            "recommendation": {
                "A1": "仅建议评审受控偏好优化。正式训练前仍须在独立 Train 池确认至少 64 对。",
                "A2": "建议先核对四抽多样性，再评审预算或教师对照。不能断言 4B 能力触顶。",
                "A3": "证据不足，建议收束当前路线，保留冻结父模型。"}[branch],
            "automatic_next_stage": False}


def summarize(records, cfg):
    n = len(records)
    d.need(n == len({r["component"] for r in records}) == len({r["id"] for r in records}) == 256
           and all(tuple(g["tag"] for g in r["candidates"]) == TAGS for r in records),
           "Expected complete independent Train grids")
    settings = cfg["decision"]
    rng = np.random.default_rng(settings["seed"])
    # One weight per complete component. Both labels and all six paths use the same draw.
    weights = rng.multinomial(n, np.full(n, 1/n), size=settings["bootstrap"]) / n
    main = _table(records, "score", weights)
    replay = _table(records, "replay", weights)
    support = _support(records, cfg)
    common = [r for r in records if all(g["clean"] for g in r["candidates"][:5])]
    any_natural = sum(any(g["stop"] == "natural" for g in r["candidates"][1:5]) for r in records) / n
    generation = {}
    for key, subset in (("greedy", slice(0, 1)), ("four", slice(1, 5)), ("empty", slice(5, 6))):
        traces = [g for r in records for g in r["candidates"][subset]]
        eligible = [g for g in traces if g["clean"]]
        gaps = [max(abs(a-b) for a, b in zip(g["p_closed"], g["p_replay"], strict=True)) for g in traces]
        generation[key] = {
            "n": len(traces), "stops": dict(Counter(g["stop"] for g in traces)),
            "natural_rate": sum(g["stop"] == "natural" for g in traces)/len(traces),
            "clean": len(eligible), "tokens": drafts._distribution([len(g["suffix"]) for g in traces]),
            "mean_logp_clean": drafts._distribution([g["mean_logp"] for g in eligible]),
            "replay_max_abs_dp": drafts._distribution(gaps),
            "replay_top1_flips": sum(ev._top1(g["p_closed"]) != ev._top1(g["p_replay"]) for g in traces),
            "clean_only_mean_brier": {
                k: prior._mean([r["s1_loss"][k]-g["score"][k] for r in records
                                for g in r["candidates"][subset] if g["clean"]]) for k in TARGETS}}
    return {"protocol": {
                "primary": "Native P, recurrent FP32 option read after newline. Nonclosure falls back to S1.",
                "replay": "Same P cache, entire suffix in one call. Same fallback. Diagnostic only.",
                "selection": "Raw losses. First argmax per target. Both targets scored on that draw. Label-assisted.",
                "mean_4": "Mean of four losses including fallback. No averaging of probabilities.",
                "clean_common": "Conditional on greedy and all four draws being compliant. Empty is exempt.",
                "logp": "Natural log, full vocabulary T=1, body tokens only, arithmetic mean. No controls.",
                "ranking": "One highest-q eligible winner vs lowest-q eligible loser per UID and channel. "
                           "Underestimated means winner mean logp < loser mean logp. Ties separate.",
                "pairs": "Different compliant bodies, winner correct with both gains >= margin, loser both <= 0. "
                         "Intervals are two-sided exact binomial. Never add channel counts.",
                "coverage": "Any correct clean draw improving both targets. Strong also meets the pair margin. "
                            "WW and RW use natural greedy, high duel is the top floor(20% n) by raw 4*p1*p2.",
                "uncertainty": "2000 paired component resamples, fixed completions and adapter. No training variance."},
            "generation": generation, "any_natural_rate": any_natural,
            "primary": main, "clean_common": _table(common, "score"), "whole_suffix_replay": replay,
            "support": support, "decision": _decide(settings, main, any_natural, support)}


def show(report, artifact):
    main, support = report["primary"], report["support"]
    print("\nNative P | B2-scale step 800 | 256 Train | 15080 excluded | overlap 0")
    print("policy               Brier(q/y)           gain(q/y)")
    for name, p in main["policies"].items():
        print(f'{name:20} {p["q"]["brier"]:.6f}/{p["y"]["brier"]:.6f}  '
              f'{p["q"]["mean"]:+.6f}/{p["y"]["mean"]:+.6f}')
    for name, v in main["contrasts"].items():
        print(name, " ".join(f'{t} {v[t]["mean"]:+.5f} [{v[t]["ci95"][0]:+.5f}, {v[t]["ci95"][1]:+.5f}]'
                             for t in TARGETS))
    div = support["diversity"]
    print(f'Any natural {report["any_natural_rate"]:.1%} | unique {div["mean_unique_bodies"]:.2f}/4 '
          f'| identical {div["all_identical"]["rate"]:.1%} | >=2 distinct clean {div["two_distinct_clean"]["rate"]:.1%}')
    print("Common compliant N", report["clean_common"]["n"], "| greedy at least best", main["greedy_at_least_best"])
    print("Strong draw outranked by lower-q-gain draw", support["strong_outranked_by_lower_q"])
    for key, rank in support["ranking"].items():
        p = support["coverage"]["all"][key]
        under = rank["underestimated"]
        print(f'{key:16} {p["count"]}/256 {p["rate"]:.2%} [{p["ci95"][0]:.2%}, {p["ci95"][1]:.2%}] '
              f'| underestimated {under["count"]}/{under["n"]} | corr(y) {rank["association"]["y"]["pearson"]}')
    for key, group in support["coverage"].items():
        print(f'{key:22} positive {group["positive"]["count"]}/{group["positive"]["n"]} '
              f'| strong {group["strong"]["count"]}')
    decision = report["decision"]
    print(decision["branch"], decision["recommendation"])
    print("A1 unmet", [k for k, ok in decision["checks"]["A1"].items() if not ok])
    print(artifact.base, "\nreport SHA-256", artifact.ref["files"]["w1_06b_native_p_diag_report.json"],
          "\nmanifest SHA-256", artifact.sha)
