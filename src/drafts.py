"""W1-04. Resident base proposals and frozen, cache-reusing A2 scoring."""

from __future__ import annotations

import math
from collections import Counter
from statistics import fmean

import torch
import torch.nn.functional as F

from . import checkpoint as ck, data, decision as d, diagnostics, evaluate as ev, objectives, train


def brier(p, q):
    return .5 * sum((x - y) ** 2 for x, y in zip(p, q, strict=True))


def hard(row):
    return [int(i == row["label"]) for i in range(len(row["options"]))]


def batches(records, cfg):
    """Records sorted by prompt length. No valid token is truncated."""
    start = 0
    while start < len(records):
        end = start + 1
        while end < len(records) and end - start < cfg["decode_batch"]:
            width = len(records[end][1])
            if (width - len(records[start][1]) > cfg["decode_pad"]
                    or (width + 64) * (end - start + 1) > cfg["decode_tokens"]):
                break
            end += 1
        yield records[start:end]
        start = end


def _teacher_prompt(tokenizer, row, style):
    # Only the bare generator sees this instruction. No label, probabilities or reference text.
    state = row["state"]
    options = "\n".join(f"{chr(65+i)}. {o['description']}" for i, o in enumerate(row["options"]))
    example = (
        "Compare the two totals. The lower total meets the cost limit and leaves room for fees.",
        "The task needs a reversible change. A preview leaves the original file intact and allows a check.",
    )[style % 2]
    system = (
        "Solve the decision with one very short reasoning note. State one decisive check, then stop. "
        "Use 20–35 tokens. Close with </think> within 48–56 tokens at the latest. "
        "Do not repeat the question, list options or give an answer letter in the note. "
        f"Example format:\n<think>\n{example}\n</think>\n"
    )
    if style >= 2:
        system += ("Exact output format: <think>\nOne short reason with a concrete detail. "
                   "Then state why it matters.\n</think>\n End the note immediately after that.")
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": f"State:\n{state}\nQuestion:\n{row['question']}\nOptions:\n{options}"}]
    prefix = d.build_shared_prefix(tokenizer, messages, {"assistant_prefix_suffix": "<|im_start|>assistant\n"})
    return d.encode(tokenizer, prefix)


class Decoder:
    """Single GPU, text only. A state owns its mutable hybrid cache and left-padding mask."""

    def __init__(self, model, tokenizer, cfg):
        self.model, self.tok, self.cfg = model, tokenizer, cfg
        self.text, self.head = model.model.language_model, model.lm_head
        self.device = self.head.weight.device
        self.projection = objectives.option_projection(self.head, ev._option_ids(tokenizer))
        self.layers = [(name, m) for name, m in model.named_modules() if hasattr(m, "lora_A")]
        self.ctl = d.controls(tokenizer, {"think_open": "<think>\n", "think_close": "</think>\n",
                                         "max_think_tokens": 64})
        self.stops = set(tokenizer.all_special_ids) | {self.ctl.opening[0], tokenizer.eos_token_id}
        self.stops.discard(self.ctl.end)

    def _call(self, ids, mask, cache=None):
        width = 0 if cache is None else d.cache_shape(cache)[1]
        d.need(not self.model.training and mask.shape == (len(ids), width + ids.shape[1]),
               "Invalid prefill or continuation")
        pos = (mask.cumsum(-1) - 1).clamp_min_(0)[:, -ids.shape[1]:]
        out = self.text(input_ids=ids, attention_mask=mask, position_ids=pos, cache=cache, use_cache=True)
        d.need(d.cache_shape(out.cache) == mask.shape and (cache is None or cache is out.cache),
               "Hybrid cache was not extended in place")
        return out.last_hidden_state, (out.cache, mask)

    def prefill(self, sequences):
        ids, mask = d.left_pad(sequences, self.tok.pad_token_id, self.device)
        hidden, state = self._call(ids, mask)
        return hidden[:, -1].clone(), state

    def extend(self, state, suffixes):
        """Continue from a cache. Filler after a short suffix cannot affect its causal readout."""
        cache, mask = state
        lengths = list(map(len, suffixes))
        n = max(lengths)
        ids = torch.tensor([list(seq) + [self.tok.pad_token_id] * (n - len(seq)) for seq in suffixes],
                           device=self.device)
        hidden, updated = self._call(ids, torch.cat((mask, torch.ones_like(ids)), -1), cache)
        index = torch.tensor(lengths, device=self.device) - 1
        return hidden[torch.arange(len(ids), device=self.device), index], updated

    def read(self, hidden, rows):
        sizes = [len(row["options"]) for row in rows]
        logits = F.linear(hidden.float(), *self.projection)
        valid = torch.arange(16, device=self.device)[None, :] < torch.tensor(sizes, device=self.device)[:, None]
        values = logits.masked_fill(~valid, -torch.inf).softmax(-1)
        d.need(bool(values.isfinite().all()), "Non-finite option probabilities")
        return [p[:k] for p, k in zip(values.tolist(), sizes, strict=True)]

    def generate(self, hidden, state, rows, rng=None):
        """With rng sample proposals. Without rng greedily measure actual Dev decisions."""
        ctl, n = self.ctl, len(rows)
        records = [{"body": [], "stop": None} for _ in rows]
        pending = []
        d.need(len(ctl.tail) == 1, "W1-04 requires a single newline token")
        for t in range(ctl.last_body + 2):
            logits = self.head(hidden)
            if rng is None:
                proposed = logits.argmax(-1).tolist()
            else:
                values, ids = logits.topk(self.cfg["top_k"], dim=-1)
                p = (values.float() / self.cfg["temperature"]).softmax(-1)
                sample = torch.multinomial(p, 1, generator=rng)
                proposed = ids.gather(1, sample)[:, 0].tolist()
            sent = [self.tok.pad_token_id] * n
            for i in pending:
                sent[i] = ctl.tail[0]
            ending = []
            for i, (record, token) in enumerate(zip(records, proposed, strict=True)):
                if record["stop"] is not None:
                    continue
                if token == ctl.end:
                    record["stop"] = "natural"
                elif token in self.stops:
                    record["stop"] = "special"
                elif t == ctl.last_body:
                    record["stop"] = "limit"
                else:
                    record["body"].append(token)
                    sent[i] = token
                    continue
                ending.append(i)
                sent[i] = ctl.end
            complete = all(r["stop"] is not None for r in records)
            if rng is not None and complete:
                break
            hidden, state = self.extend(state, [(tok,) for tok in sent])
            # Read a row exactly after its newline. Later dummy slots cannot affect that decision.
            if pending:
                probs = self.read(hidden[pending], [rows[i] for i in pending])
                for i, p in zip(pending, probs, strict=True):
                    records[i]["p_closed"] = p
            pending = ending if rng is None else []
            if complete and not pending:
                break
        d.need(all(r["stop"] and len(r["body"]) <= ctl.last_body for r in records), "Draft budget overflow")
        return records

    @torch.no_grad()
    def dev(self, block):
        rows, sequences = zip(*block, strict=True)
        h, state = self.prefill(sequences)
        s1 = self.read(h, rows)
        h, state = self.extend(state, [self.ctl.opening] * len(rows))
        empty_branch = (d.clone_hybrid_cache(state[0]), state[1])
        empty_state = empty_branch
        for token in self.ctl.closing:
            empty_h, empty_state = self.extend(empty_state, [(token,)] * len(rows))
        empty = self.read(empty_h, rows)
        del empty_branch, empty_state
        generated = self.generate(h, state, rows)
        return [{"id": row["id"], "s1": p1, "empty": pe, **g}
                for row, p1, pe, g in zip(rows, s1, empty, generated, strict=True)]

    @torch.no_grad()
    def sample(self, block, seed):
        rows, sequences = zip(*block, strict=True)
        h, state = self.prefill(sequences)
        p1 = self.read(h, rows)
        traces = []
        for row, p in zip(rows, p1, strict=True):
            b = brier(p, row["target_distribution"])
            entropy = -sum(x * math.log(max(x, 1e-45)) for x in p) / math.log(len(p))
            traces.append({"id": row["id"], "p1": p, "brier": b, "entropy": entropy,
                           "mapika": train._mapika(row["source_dataset"]), "trials": []})
        chosen = _choose(traces)
        index = torch.tensor(chosen, device=self.device)
        cache = d.select_hybrid_cache(state[0], index, preserve=False)
        mask = state[1].index_select(0, index)
        selected = [rows[i] for i in chosen]
        # Two fixed draws for the main estimate. Add up to two rescue draws in low-yield batches.
        fixed = self.cfg["attempts"]
        for attempt in range(fixed + 2):
            if attempt >= fixed and sum(any(g["eligible"] for g in t["trials"]) for t in traces) >= .20 * len(rows):
                break
            rng = torch.Generator(device=self.device).manual_seed(seed + attempt)
            with diagnostics._without_lora(self.layers, {}):
                prompts = [_teacher_prompt(self.tok, row, attempt) + self.ctl.opening for row in selected]
                gen_h, gen_state = self.prefill(prompts)
                drafts = self.generate(gen_h, gen_state, selected, rng)
                del gen_state, gen_h
            # No teacher instructions in A2. Every trial forks the *same* pristine P cache.
            working = d.clone_hybrid_cache(cache)
            suffixes = [self.ctl.opening + tuple(g["body"]) + self.ctl.closing for g in drafts]
            last, updated = self.extend((working, mask), suffixes)
            scored = self.read(last, selected)
            del working, updated
            for i, g, p in zip(chosen, drafts, scored, strict=True):
                row, trace = rows[i], traces[i]
                gain = trace["brier"] - brier(p, row["target_distribution"])
                body = g["body"]
                content = self.tok.decode(body, skip_special_tokens=False).strip()
                clean = (len(body) >= self.cfg["min_body"] and len(set(body)) > 3
                         and Counter(body).most_common(1)[0][1] < .5 * len(body)
                         and bool(content) and "\ufffd" not in content
                         and "<think>" not in content and "</think>" not in content)
                g.update(attempt=attempt, p_closed=p, delta_b=gain, correct=ev._top1(p) == row["label"],
                         eligible=g["stop"] == "natural" and clean and gain > 0)
                trace["trials"].append(g)
        return traces


def _choose(traces):
    """Stratify locally so a full Train S1 cache never has to be saved or replayed."""
    ranked = sorted(range(len(traces)), key=lambda i: -(
        traces[i]["brier"] + .25 * traces[i]["entropy"] + .08 * (not traces[i]["mapika"])))
    cut = math.ceil(.5 * len(ranked))
    hard_rows = ranked[:cut]
    medium = ranked[cut:math.ceil(.75 * len(ranked))]
    for i in hard_rows:
        traces[i]["stratum"] = "hard"
    for i in medium:
        traces[i]["stratum"] = "medium"
    return hard_rows + medium


def _distribution(values):
    return {"n": len(values), "mean": fmean(values) if values else None, **d.stats(values)}


def _raw(trials):
    natural = [g for g in trials if g["stop"] == "natural"]
    return {"n": len(trials), "stops": dict(Counter(g["stop"] for g in trials)),
            "natural_rate": len(natural) / len(trials),
            "natural_delta_b": _distribution([g["delta_b"] for g in natural]),
            "fallback_delta_b": _distribution([g["delta_b"] if g["stop"] == "natural" else 0 for g in trials]),
            "including_forced_delta_b": _distribution([g["delta_b"] for g in trials]),
            "eligible": sum(g["eligible"] for g in trials)}


def _ranked(traces):
    winners = []
    for trace in traces:
        valid = [g for g in trace["trials"] if g["eligible"]]
        if valid:
            best = max(valid, key=lambda g: (g["correct"], g["delta_b"]))
            winners.append({"id": trace["id"], "mapika": trace["mapika"], "stratum": trace["stratum"],
                            **best})
    return sorted(winners, key=lambda g: (not g["correct"], -g["delta_b"], g["id"]))


def collect(run, decoder, rows, cfg):
    """Publish all proposals, including failures, before selecting one draft per Train ID."""
    items = [(r, train._original(decoder.tok, r)[0]) for r in rows]
    items.sort(key=lambda item: len(item[1]))
    traces, parts = [], []
    for i, shard in enumerate(data._chunks(items, cfg["shard_size"])):
        artifact = data._Artifact(run, f"proposals-{i:03d}",
                                  {"experiment": run.name, "ids": [r["id"] for r, _ in shard]})
        if not artifact.ref:
            records = []
            for j, block in enumerate(batches(shard, cfg)):
                records.extend(decoder.sample(block, cfg["seed"] + i * 10000 + j * 10))
            artifact.publish([("traces.jsonl", data._jsonl(records))])
        records = list(data._rows([artifact.file("traces.jsonl")]))
        d.need([r["id"] for r in records] == [r["id"] for r, _ in shard], "Proposal ID mismatch")
        traces.extend(records)
        parts.append(artifact.ref)
        draws = [g for t in records for g in t["trials"]]
        print(f"[Train] {len(traces)}/{len(rows)} | shard {i} attempts={len(draws)} "
              f"natural={_raw(draws)['natural_rate']:.1%} eligible IDs so far={len(_ranked(traces))}",
              flush=True)

    trials = [g for t in traces for g in t["trials"]]
    ranked = _ranked(traces)
    count = min(cfg["target_drafts"], len(ranked)) // 4 * 4
    # Keep medium-difficulty coverage and favor non-Mapika without duplicating any question.
    chosen = {}
    for quota, predicate in (
        (count // 4, lambda x: x["stratum"] == "medium"),
        (2 * count // 3, lambda x: not x["mapika"]),
        (count, lambda x: True),
    ):
        needed = quota - sum(predicate(g) for g in chosen.values())
        for g in ranked:
            if needed <= 0 or len(chosen) == count:
                break
            if g["id"] not in chosen and predicate(g):
                chosen[g["id"]] = g
                needed -= 1
    kept = list(chosen.values())
    report = {
        "screened": len(traces), "candidates": sum(bool(t["trials"]) for t in traces),
        "candidate_strata": dict(Counter(t["stratum"] for t in traces if t["trials"])),
        "fixed_draws": _raw([g for g in trials if g["attempt"] < cfg["attempts"]]),
        "all_draws": _raw(trials), "eligible_ids": len(ranked), "selected_ids": len(kept),
        "selected_correct": sum(g["correct"] for g in kept),
        "selected_non_mapika": sum(not g["mapika"] for g in kept),
        "selected_medium": sum(g["stratum"] == "medium" for g in kept),
        "selected_delta_b": _distribution([g["delta_b"] for g in kept]),
        "selected_body_tokens": _distribution([len(g["body"]) for g in kept]),
    }
    frozen = data._Artifact(run, "drafts", {"parts": [p["manifest_sha256"] for p in parts]})
    if not frozen.ref:
        frozen.publish([("drafts.jsonl", data._jsonl(kept)), ("sampling.json", ck._json_bytes(report))])
    d.need(frozen.json("sampling.json") == report, "Sampling summary mismatch")
    for label in ("fixed_draws", "all_draws"):
        r = report[label]
        print(f"[{label}] n={r['n']} natural={r['natural_rate']:.2%} | "
              f"ΔB(fallback)={r['fallback_delta_b']} | ΔB(natural)={r['natural_delta_b']}")
    print(f"[selected] {count}/{len(ranked)} IDs, non-Mapika={report['selected_non_mapika']} "
          f"medium={report['selected_medium']} ΔB={report['selected_delta_b']}\n{frozen.marker}", flush=True)
    return kept, {**report, "parts": parts, "artifact": frozen.ref}
