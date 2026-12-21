"""Pinned W1-06B Oracle inputs. No discovery, pool inventory or model dependencies."""

import json
import re
from pathlib import Path

import yaml

from . import checkpoint as ck, cpu_diag as diag, diag_inputs as inputs
from .diag_inputs import digest, need


SPLITS = ("calibration", "routing")
ARMS = ("B0", "B1", "B2")


def _work(store, split, pin):
    need(split in SPLITS, "Unexpected work split")
    folder, meta = inputs._manifest(store, "plan-" + split, pin)
    plan = json.loads(inputs._read(folder, meta, "selection.json"))
    need(plan["split"] == split and plan["rows"] == 512 and len(plan["shards"]) == 4,
         f"Wrong selection: {split}")
    rows = {}
    stage = "work-" + split
    for i, part in enumerate(plan["shards"]):
        sha = part["input_sha256"]
        run = digest({"stage": stage, "inputs": {"plan": pin[1], "index": i, "input_sha256": sha}})
        base = store / stage / run
        need(base.resolve() == base and part["index"] == i, "Unexpected work shard")
        projected = inputs._project(ck._member(base, "rows.jsonl"), sha, inputs.SUPERVISION)
        need([r["id"] for r in projected] == part["ids"], "Work ID order changed")
        rows.update((r["id"], r) for r in projected)
    need(len(rows) == 512 and digest(list(rows)) == plan["ordered_ids_sha256"]
         and all(r["component"] for r in rows.values()), "Incomplete work set")
    return rows


def load_work():
    mount = Path("/content/drive")
    need(mount.is_mount() and (mount / "MyDrive").is_dir(), "Mount Drive first")
    root = (mount / "MyDrive").resolve() / "causal_dual_decision"
    path = Path(__file__).resolve().parents[1] / "configs" / "w1_06b_oracle.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    need(re.fullmatch("[0-9a-f]{64}", cfg["experiment"]), "Unexpected experiment ID")
    for name in ("cpu_diag.py", "diag_inputs.py", "checkpoint.py"):
        need(ck.sha256_file(Path(__file__).with_name(name)) == cfg["diagnostic_code"][name],
             f"W1-06B replay source changed: {name}")
    store = root / "data_w1" / "w1_02"
    work = {s: _work(store, s, cfg["plans"][s]) for s in SPLITS}
    for key in ("id", "component"):
        a, b = ({r[key] for r in work[s].values()} for s in SPLITS)
        need(a.isdisjoint(b), f"Development {key} overlap")
    return root, cfg, work


def _pairs(store, split, rows, pins, parent):
    need(split in SPLITS and len(pins) == 4, "Unexpected pair set")
    pairs = {}
    for i, pin in enumerate(pins):
        base, meta = inputs._manifest(store, f"{split}/paired-{i:02d}", pin)
        part = [json.loads(line) for line in inputs._read(base, meta, "pairs.jsonl").splitlines()]
        need(meta["inputs"]["parent"] == parent and len(part) == 128
             and [p["id"] for p in part] == meta["inputs"]["ids"], "Unbound predictions")
        pairs.update((p["id"], p) for p in part)
    need(len(pairs) == 512 and pairs.keys() == rows.keys(), f"UID mismatch: {split}")
    return [pairs[uid] for uid in rows]  # Undo batching by prompt length.


def load_arm(root, cfg, work, name):
    need(name in ARMS, "Unexpected arm")
    spec = cfg["arms"][name]
    if name == "B0":
        store = root / "w1_05"
        base, meta = inputs._manifest(store, "temperatures", spec["fit"])
        temps = json.loads(inputs._read(base, meta, "temperatures.json"))
        params = spec["adaptive_log"]
        parent = meta["inputs"]["protocol"]
    else:
        store = root / "w1_06b" / cfg["experiment"] / name
        base, meta = inputs._manifest(store, "fit", spec["fit"])
        fit = json.loads(inputs._read(base, meta, "fit.json"))
        temps, params = fit["temps"], fit["params"]["adaptive_log"]
        parent = spec["checkpoint"]  # Compare the digest only. Never open the checkpoint.
        need(meta["inputs"]["checkpoint"] == parent, "Unexpected Stage B parent")
    need(meta["inputs"]["pairs"] == [pin[1] for pin in spec["calibration"]]
         and temps["n1"] == 512 and min(temps["T1"], temps["T2"]) > 0, "Wrong frozen fit")
    batches, pairs = {}, {}
    for split in SPLITS:
        rows = work[split]
        bound = parent if split == "calibration" else spec["fit"][1]
        pairs[split] = _pairs(store, split, rows, spec[split], bound)
        batches[split] = diag._Batch(list(zip(rows.values(), pairs[split], strict=True)), temps)
    need(int(batches["calibration"].natural.sum()) == temps["n2"], "T2 count changed")
    return batches, pairs, temps, params
