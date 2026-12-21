"""W1-06A input boundary. No model imports, prediction discovery or W1-05 report."""

import hashlib
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.json as paj
import yaml

from . import checkpoint as ck


INDEX = pa.schema([("id", pa.string()), ("component", pa.string())])
SUPERVISION = pa.schema([*INDEX, ("source_dataset", pa.string()), ("label", pa.int64()),
                         ("target_distribution", pa.list_(pa.float64()))])
SIZES = {"calibration": (2500, 512), "routing": (1875, 512), "holdout": (1875, 1024)}
FIT_SPLITS = ("calibration", "routing")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(obj):
    return hashlib.sha256(ck._json_bytes(obj)).hexdigest()


def _manifest(store, stage, pin):
    # Never follow a path from a receipt. Open only explicitly named members below.
    run, sha = pin
    need(re.fullmatch("[0-9a-f]{64}", run), "Invalid run ID")
    base = store / stage / run
    need(base.resolve() == base, f"Unexpected Drive path: {stage}")
    marker = base / ck.MANIFEST
    need(not marker.is_symlink(), f"Invalid manifest: {stage}")
    raw = marker.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == sha, f"Manifest mismatch: {stage}")
    meta = json.loads(raw)
    need(meta["schema"] == 1 and meta["run_id"] == run and meta["stage"] == stage,
         f"Stage mismatch: {stage}")
    return base, meta


def _read(base, meta, name):
    raw = ck._member(base, name).read_bytes()
    need(hashlib.sha256(raw).hexdigest() == meta["files"][name], f"Modified member: {name}")
    return raw


def _project(path, sha, schema):
    # W1-02 stores JSONL. Stream the checksum and let Arrow project the declared
    # columns directly from the path. Never load full rows into Python.
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    need(actual == sha, f"Pool/work checksum mismatch: {path.name}")
    table = paj.read_json(str(path),
                          read_options=paj.ReadOptions(use_threads=False, block_size=8 << 20),
                          parse_options=paj.ParseOptions(explicit_schema=schema,
                                                         unexpected_field_behavior="ignore"))
    need(table.schema.names == schema.names and all(c.null_count == 0 for c in table.columns),
         f"Invalid index columns: {path.name}")
    return table.to_pylist()


def _inventory(store, cfg):
    # W1-02 assigns entire components to a single split. No Train or Dev files needed.
    base, pool = _manifest(store, "clean-pool", cfg["pool"])
    counts, work = {}, {}
    seen_ids, seen_components = set(), set()
    for split, (n, used) in SIZES.items():
        folder, meta = _manifest(store, "plan-" + split, cfg["plans"][split])
        need(meta["inputs"]["pool"] == cfg["pool"][1], "Wrong clean pool")
        plan = json.loads(_read(folder, meta, "selection.json"))
        picked = [uid for part in plan["shards"] for uid in part["ids"]]
        need(plan["split"] == split and len(set(picked)) == len(picked) == plan["rows"] == used
             and digest(picked) == plan["ordered_ids_sha256"], f"Selection mismatch: {split}")

        index = {}
        for name, sha in pool["files"].items():
            if re.fullmatch(split + r"-[0-9]{6}\.jsonl", name):
                for row in _project(ck._member(base, name), sha, INDEX):
                    uid, group = row["id"], row["component"]
                    need(uid and group and uid not in index, f"Bad pool index: {split}")
                    index[uid] = group
        groups = set(index.values())
        need(len(index) == n and seen_ids.isdisjoint(index) and seen_components.isdisjoint(groups),
             f"Pool size or component overlap: {split}")
        seen_ids.update(index)
        seen_components.update(groups)

        # Reconstruct the length-screen prefix exactly as data._work did, from IDs alone.
        tested = sorted(index, key=lambda uid: digest((42, "work-" + split, uid)))[:plan["tested"]]
        chosen = set(picked)
        need(len(tested) == used + plan["overlength"] == plan["tested"]
             and [uid for uid in tested if uid in chosen] == picked, f"Exposure mismatch: {split}")
        exposed = {index[uid] for uid in picked}
        screened = {index[uid] for uid in tested}
        counts[split] = {
            "pool_rows": n, "pool_components": len(groups), "work_rows": used,
            "work_components": len(exposed), "unselected_rows": n - used,
            "after_work_rows": sum(c not in exposed for c in index.values()),
            "after_work_components": len(groups - exposed),
            "length_skips": plan["overlength"],
            "eligible_rows": sum(c not in screened for c in index.values()),
            "eligible_components": len(groups - screened),
        }
        if split in FIT_SPLITS:
            work[split] = (plan["shards"], {uid: index[uid] for uid in picked})
    return counts, work


def _supervision(store, split, plan_sha, parts, index):
    need(split in FIT_SPLITS and len(parts) == 4, "Unexpected supervised split")
    rows = {}
    for i, spec in enumerate(parts):
        sha = spec["input_sha256"]
        stage = "work-" + split
        run = digest({"stage": stage, "inputs": {"plan": plan_sha, "index": i, "input_sha256": sha}})
        base = store / stage / run
        need(base.resolve() == base, f"Wrong work directory: {split}")
        part = _project(ck._member(base, "rows.jsonl"), sha, SUPERVISION)
        need(spec["index"] == i and [r["id"] for r in part] == spec["ids"], "Work order mismatch")
        for row in part:
            uid = row["id"]
            need(index[uid] == row["component"], "Work component mismatch")
            rows[uid] = row
    need(rows.keys() == index.keys(), "Incomplete supervision")
    return rows


def load_inputs():
    mount = Path("/content/drive")
    need(mount.is_mount() and (mount / "MyDrive").is_dir(), "Mount Drive first")
    root = (mount / "MyDrive").resolve() / "causal_dual_decision"
    store, prev = root / "data_w1" / "w1_02", root / "w1_05"
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "w1_06a.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    counts, work = _inventory(store, cfg)
    base, meta = _manifest(prev, "temperatures", cfg["temperatures"])
    temps = json.loads(_read(base, meta, "temperatures.json"))
    need((temps["n1"], temps["n2"]) == (512, 492) and min(temps["T1"], temps["T2"]) > 0,
         "Unexpected W1-05 temperatures")
    pins = {"calibration": list(zip(cfg["calibration"], meta["inputs"]["pairs"], strict=True)),
            "routing": cfg["routing"]}
    parent = {"calibration": meta["inputs"]["protocol"], "routing": cfg["temperatures"][1]}
    data = {}
    for split in FIT_SPLITS:
        rows = _supervision(store, split, cfg["plans"][split][1], *work[split])
        pairs = {}
        need(len(pins[split]) == 4, "Expected four paired shards")
        for i, pin in enumerate(pins[split]):
            folder, shard = _manifest(prev, f"{split}/paired-{i:02d}", pin)
            part = [json.loads(line) for line in _read(folder, shard, "pairs.jsonl").splitlines()]
            need(shard["inputs"]["parent"] == parent[split] and len(part) == 128
                 and [p["id"] for p in part] == shard["inputs"]["ids"], "Pair binding mismatch")
            pairs.update((p["id"], p) for p in part)
        need(len(pairs) == 512 and pairs.keys() == rows.keys(), f"Pair ID mismatch: {split}")
        # Paired shards were length-sorted. Restore work order by ID.
        data[split] = [(row, pairs[uid]) for uid, row in rows.items()]
        print(f"[A1] {split} | 512 unique pairs | work IDs, components and hashes OK", flush=True)
    need(sum(p["stop"] == "natural" for _, p in data["calibration"]) == temps["n2"],
         "Unexpected Calibration closures")
    cfg["calibration"] = pins["calibration"]
    return root, cfg, data, counts, temps
