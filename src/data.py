"""W1-02 source audit, leakage isolation, grouped splits and frozen S1 baseline.

Drive artifacts are single-writer and publish-last. Local readback is not a
remote durability test. Importing this module starts neither downloads nor inference.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import unicodedata
from array import array
from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import chain, combinations, islice
from pathlib import Path

import numpy as np
import yaml
from huggingface_hub import hf_hub_download

from . import checkpoint as ck
from . import evaluate as ev


SPLITS = ("train", "dev", "calibration", "routing", "holdout")
PERCENT = dict(zip(SPLITS, (85, 5, 4, 3, 3)))
WORK_SIZE = dict(zip(SPLITS, (4000, 512, 512, 512, 1024)))
ORDERS = ("original", "shuffled", "canonical")
LICENSES = frozenset(("apache-2.0", "mit", "cc0-1.0", "cc-by-3.0", "cc-by-4.0"))
EXTERNAL_KEYS = ("full", "sq", "id_sha256", "group_sha256", "source_id", "source_group")

G1 = {
    "original": "FAIL", "revised": "PASS", "scope": "W1-02 only",
    "protocol": "BF16 backbone, native FP32 option rows, no-cache bucketed S1",
    "evidence": "results/week1.md",
    "smoke_sha256": "95a9b5b6efe429351e8cecbd2936c0d116cdc3633625a608b29a0b7337d1468c",
    "diagnostics_sha256": "3002063a4796eed6209db044f1496c620e803d712d952fbbb0c00dc5eddc8957",
}

_CJK = re.compile(
    r"[\u1100-\u11ff\u2e80-\u2fdf\u3005\u3007\u3040-\u30ff"
    r"\u3100-\u31bf\u31f0-\u31ff\u3400-\u9fff\ua960-\ua97f"
    r"\uac00-\ud7ff\uf900-\ufaff\U0001b000-\U0001b16f\U00020000-\U000323af]"
)
_TOKEN = re.compile(r"[^\W_]+|_|[^\w\s]")
_EMPTY_CONTEXT = frozenset(("", "null", "none", "n/a", "{}", "[]", "-", "yes", "no", "true", "false"))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _digest(value):
    return _sha(ck._json_bytes(value))


def _nonfinite(value):
    raise ValueError(f"Nonfinite JSON constant: {value}")


def _loads(raw):
    return json.loads(raw, object_pairs_hook=ck._unique_object, parse_constant=_nonfinite)


def _scan(paths, select=None):
    """Yield zero-based file-order indices. Unselected lines are not decoded."""
    i = 0
    for path in paths:
        with path.open("rb") as stream:
            for line_no, line in enumerate(stream, 1):
                if select is None or i in select:
                    try:
                        row = _loads(line)
                        _require(isinstance(row, dict), "Expected a JSON object")
                    except ValueError as exc:
                        raise ValueError(f"Invalid JSONL: {path.name}:{line_no}") from exc
                    yield i, row
                i += 1


def _rows(paths):
    return (row for _, row in _scan(paths))


def _jsonl(rows):
    return b"".join(ck._json_bytes(row) for row in rows)


def _chunks(rows, size):
    it = iter(rows)
    while batch := list(islice(it, size)):
        yield batch


def _shards(prefix, rows, size):
    for i, batch in enumerate(_chunks(rows, size)):
        yield f"{prefix}-{i:06d}.jsonl", _jsonl(batch)


class _Artifact:
    """One deterministic locator per binding. The verified manifest is the commit."""

    def __init__(self, root, stage, inputs):
        self.meta = {"stage": stage, "inputs": inputs}
        self.base = root / stage / _digest(self.meta)
        _require(not self.base.is_symlink() and self.base.resolve().is_relative_to(root),
                 f"Artifact path escapes store: {self.base}")
        self.marker = self.base / ck.MANIFEST
        self.ref = self._verify() if self.marker.exists() or self.marker.is_symlink() else None

    def _verify(self, expected=None):
        ref = ck.verify_manifest(self.marker, expected)
        manifest = _loads(self.marker.read_bytes())
        _require(all(manifest.get(k) == v for k, v in self.meta.items()),
                 f"Artifact binding mismatch: {self.marker}")
        return ref

    @property
    def sha(self):
        return self.ref["manifest_sha256"]

    def file(self, name):
        _require(name in self.ref["files"], f"Unlisted artifact member: {name}")
        return ck._member(self.base, name)

    def json(self, name):
        return _loads(self.file(name).read_bytes())

    def parts(self, prefix):
        return [self.file(name) for name in sorted(self.ref["files"])
                if name.startswith(prefix + "-") and name.endswith(".jsonl")]

    def publish(self, blobs):
        _require(self.ref is None and not self.marker.exists() and not self.marker.is_symlink(),
                 f"Artifact already committed: {self.marker}")
        self.base.mkdir(parents=True, exist_ok=True)
        files = {}
        for name, raw in blobs:
            _require(name not in files, f"Duplicate artifact member: {name}")
            path = ck._member(self.base, name)
            if path.exists():  # Interruption after an atomic shard write, before manifest publication.
                digest = _sha(raw)
                _require(ck.sha256_file(path) == digest, f"Incomplete stage has a different shard: {path}")
                files[name] = digest
            else:
                files[name] = ck._publish_bytes(path, raw)
        _require(bool(files), "Cannot publish an empty artifact")
        manifest = {"schema": 1, "run_id": self.base.name, "files": files, **self.meta}
        expected = ck._publish_bytes(self.marker, ck._json_bytes(manifest))
        self.ref = self._verify(expected)


def _config(path):
    with Path(path).open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    _require(isinstance(cfg, dict), "Expected a YAML mapping")
    for key in ("max_tokens", "batch_size", "batch_tokens", "ece_bins", "shard_size", "pool_shard_size"):
        _require(type(cfg[key]) is int and cfg[key] > 0, f"Invalid {key}")
    _require(type(cfg["seed"]) is int and type(cfg["max_pad"]) is int and cfg["max_pad"] >= 0,
             "Invalid seed or max_pad")
    _require(cfg["max_tokens"] <= cfg["batch_tokens"], "Prompt limit exceeds batch token budget")
    _require(cfg["decisionbank_repo"] == "jgeuter/DecisionBank"
             and cfg["decisionbank_config"] == "DecisionBank-260k"
             and cfg["decisionbank_sums"] == "SHA256SUMS"
             and cfg["decisionbank_rows"] == 261561, "Invalid DecisionBank scope")
    _require(cfg["opendecisions_repo"] == "jgeuter/OpenDecisions"
             and cfg["opendecisions_file"] == "opendecisions.jsonl"
             and cfg["opendecisions_readme"] == "README.md"
             and cfg["opendecisions_rows"] == 2352, "Invalid OpenDecisions scope")
    for key in ("decisionbank_revision", "opendecisions_revision"):
        _require(re.fullmatch(r"[0-9a-f]{40}", cfg[key]), f"Unpinned dataset revision: {key}")
    files = {f"data/DecisionBank-260k/train-{i:05d}-of-00006.jsonl" for i in range(6)}
    pins = cfg["decisionbank_sha256"]
    _require(set(pins) == files | {"README.md"}
             and all(re.fullmatch(r"[0-9a-f]{64}", sha) for sha in pins.values()),
             "Expected exactly the six DecisionBank-260k shards and README checksums")
    return cfg


def _drive(path):
    mount = Path("/content/drive")
    my_drive = mount / "MyDrive"
    if not mount.is_mount() or not my_drive.is_dir():
        raise RuntimeError("Mount Google Drive before running W1-02")
    root = Path(path).resolve()
    _require(root.is_relative_to(my_drive.resolve()) and root != my_drive.resolve(),
             "drive_root must be a subdirectory of mounted MyDrive")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _download(cfg, key, name, scratch):
    return Path(hf_hub_download(
        repo_id=cfg[f"{key}_repo"], repo_type="dataset", filename=name,
        revision=cfg[f"{key}_revision"], cache_dir=scratch, token=False,
    ))


def _card(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    _require(end is not None, "Dataset card front matter is not closed")
    meta = yaml.safe_load("\n".join(lines[1:end])) or {}
    _require(isinstance(meta, dict), "Invalid dataset card metadata")
    return {k: meta[k] for k in ("license", "license_name", "license_link")
            if isinstance(meta.get(k), str)}


def _norm(text):
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(unicodedata.normalize("NFKC", folded).split())


def _unbox(value, required=False):
    if required:
        _require(isinstance(value, str), "Expected serialized JSON")
        value = _loads(value)
    # Also align an object with the same object supplied as a JSON-in-string.
    for _ in range(4):
        if not isinstance(value, str) or value.lstrip()[:1] not in ('{', '[', '"'):
            break
        try:
            value = _loads(value)
        except ValueError:
            break
    return value


def _canonical_json(value):
    """Sort normalized keys without dropping distinct keys that fold together."""
    if isinstance(value, dict):
        pairs = sorted((_canonical_json(k), _canonical_json(v)) for k, v in value.items())
        return "{" + ",".join(k + ":" + v for k, v in pairs) + "}"
    if isinstance(value, list):
        return "[" + ",".join(map(_canonical_json, value)) + "]"
    if isinstance(value, str):
        value = _norm(value)
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        value = int(value)
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _state_text(value, serialized=False):
    value = _unbox(value, serialized)
    if value is None:
        return ""
    return _norm(value) if isinstance(value, str) else _canonical_json(value)


def _option_text(key, description):
    key, text = _norm(key), _norm(description)
    _require(bool(key), "Empty option ID")
    while text.startswith(key) and text[len(key):].lstrip().startswith(":"):
        text = text[len(key):].lstrip()[1:].strip()
    return text or key


def _db_content(row):
    state, flag, question = row["state"], row["state_is_json"], row["question"]
    _require(isinstance(state, str) and type(flag) is bool and isinstance(question, str),
             "Invalid DecisionBank state or question")
    opts = row["options"]
    _require(isinstance(opts, list) and len(opts) >= 2, "Invalid DecisionBank options")
    descs = []
    ids = set()
    for opt in opts:
        _require(isinstance(opt, dict) and isinstance(opt.get("id"), str)
                 and isinstance(opt.get("description"), str), "Invalid DecisionBank option")
        _require(opt["id"] not in ids, "Duplicate DecisionBank option ID")
        ids.add(opt["id"])
        descs.append(_option_text(opt["id"], opt["description"]))
    return _state_text(state, flag), _norm(question), tuple(sorted(descs))


def _od_content(row):
    question = row["question"]
    qtype = _norm(question["type"])
    criteria = _unbox(question["criteria"])
    instructions = question["instructions"]
    _require(isinstance(instructions, str), "Invalid OpenDecisions instructions")
    if qtype == "noul" and isinstance(criteria, dict):
        by_key = {_norm(k): v for k, v in criteria.items()}
        options = [(k, by_key.get(k, f"The proposition is {k}.")) for k in ("true", "false")]
    elif qtype == "choice" and isinstance(criteria, dict):
        options = [(k, v or k) for k, v in criteria.items()]
    elif qtype == "choice" and isinstance(criteria, list):
        options = [(str(k), str(k)) for k in criteria]
    elif qtype == "score" and isinstance(criteria, list):
        options = [(str(i), v) for i, v in enumerate(criteria)]
    else:
        raise ValueError(f"Unsupported OpenDecisions criteria for {qtype}")
    _require(len(options) >= 2, "OpenDecisions row has fewer than two options")
    descs = [_option_text(k, v if isinstance(v, str) else _canonical_json(v)) for k, v in options]
    return _state_text(row["state"]), _norm(instructions), tuple(sorted(descs))


def _fingerprints(content):
    state, question, options = content
    return {
        "state": _digest(state),
        "question": _digest(question),
        "options": _digest(options),
        "sq": _digest((state, question)) if state not in _EMPTY_CONTEXT and question else None,
        "full": _digest(content),
    }


def _gram_blob(content):
    state, question, options = content
    tokens = []
    for role, text in chain((("s", state), ("q", question)), (("o", opt) for opt in options)):
        part = _TOKEN.findall(_CJK.sub(r" \g<0> ", text.replace("\0", " ")))
        if part:
            if tokens:
                tokens.append("\x01" + role)
            tokens.extend(part)
    _require(bool(tokens), "No fingerprintable tokens")
    width = min(5, len(tokens))
    grams = {hashlib.sha256("\0".join(tokens[i:i + width]).encode("utf-8")).digest()
             for i in range(len(tokens) - width + 1)}
    return b"".join(sorted(grams))


def _ident(value):
    if value is None:
        return ""
    _require(isinstance(value, str), "Expected a string identifier")
    return value.strip()


def _source_keys(source, row_id, group):
    source = _norm(source)
    return {
        "id_sha256": _digest(row_id) if row_id else None,
        "group_sha256": _digest(group) if group else None,
        "source_id": _digest((source, row_id)) if source and row_id else None,
        "source_group": _digest((source, group)) if source and group else None,
    }


def _freeze_external(stage, cfg):
    with tempfile.TemporaryDirectory(prefix="w1-02-od-", dir="/tmp") as scratch:
        readme = cfg["opendecisions_readme"]
        name = cfg["opendecisions_file"]
        card = _download(cfg, "opendecisions", readme, scratch)
        path = _download(cfg, "opendecisions", name, scratch)
        sources = Counter()
        records, ids = [], set()
        for row in _rows([path]):
            row_id, group = _ident(row["id"]), _ident(row.get("group"))
            _require(row_id and row_id not in ids, "Empty or duplicate OpenDecisions ID")
            ids.add(row_id)
            source = _ident((row.get("provenance") or {}).get("source"))
            sources[source or "(unspecified)"] += 1
            content = _od_content(row)
            records.append({
                "source": source or None,
                **_source_keys(source, row_id, group),
                **_fingerprints(content),
                "grams": base64.b64encode(_gram_blob(content)).decode("ascii"),
            })
        _require(len(records) == cfg["opendecisions_rows"], "OpenDecisions row count mismatch")
        info = {
            "repo": cfg["opendecisions_repo"], "revision": cfg["opendecisions_revision"],
            "sha256": {readme: ck.sha256_file(card), name: ck.sha256_file(path)},
            "card": _card(card), "rows": len(records), "sources": dict(sources),
            "use": "frozen label-free leakage reference only",
        }
        stage.publish(chain(
            [("source.json", ck._json_bytes(info))],
            _shards("fingerprints", records, cfg["pool_shard_size"]),
        ))


class _Union:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, i):
        p = self.parent
        while p[i] != i:
            p[i] = p[p[i]]
            i = p[i]
        return i

    def union(self, i, j):
        i, j = self.find(i), self.find(j)
        if i != j:
            if self.size[i] < self.size[j]:
                i, j = j, i
            self.parent[j] = i
            self.size[i] += self.size[j]


def _link(uf, owners, key, i):
    if key is not None:
        uf.union(owners.setdefault(key, i), i)


def _ref_key(source, value):
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    ref = _unbox(value)

    def present(x):
        if isinstance(x, dict):
            return any(map(present, x.values()))
        if isinstance(x, list):
            return any(map(present, x))
        if isinstance(x, str):
            return _norm(x) not in ("", "null", "none", "n/a", "{}", "[]")
        return x is not None

    return _digest((_norm(source), _canonical_json(ref))) if present(ref) else None


def _license_exclusion(license_text):
    text = _norm(license_text)
    if text.startswith("unknown") or not text:
        return "unknown"
    if "cc-by-nc" in text or "non-commercial" in text or "noncommercial" in text:
        return "noncommercial"
    if "research" in text or "educational" in text:
        return "restricted_purposes"
    if "gpl" in text:
        return "gpl_copyleft"
    if "cc-by-sa" in text or "sharealike" in text or "share-alike" in text:
        return "sharealike"
    return "special_terms"


def _screen(row):
    scope = {_norm(row["part"]), _norm(row["source_dataset"])}
    if "j11_generator" in scope:
        return "j11_generator", False, False
    if scope & {"j11_written", "jeff10_llm"}:
        return "own_cc_by_sa_part", False, False
    if row["source_license"] not in LICENSES:
        return _license_exclusion(row["source_license"]), False, False
    try:
        _db_content(row)
        k = len(row["options"])
        if not 2 <= k <= 16:
            return "unsupported_option_count", False, False
        label = row["label"]
        _require(row["qtype"] in ("choice", "noul", "score")
                 and type(label) is int and 0 <= label < k, "Invalid question type or label")
    except (KeyError, TypeError, ValueError, OverflowError):
        return "invalid_schema", False, False

    target = row.get("target_distribution")
    if target is None:
        return "missing_target", False, False
    if not isinstance(target, list) or len(target) != k or any(type(x) not in (int, float) for x in target):
        return "invalid_target", False, False
    try:
        probs = list(map(float, target))
        total = math.fsum(probs)
    except (ValueError, OverflowError):
        return "invalid_target", False, False
    if (not all(math.isfinite(p) and p >= 0 for p in probs)
            or not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=0.001)):
        return "invalid_target", False, False
    row["target_distribution"] = [p / total for p in probs]
    return "eligible", total != 1.0, probs[label] < max(probs) - 1e-12


def _db_files(cfg, scratch):
    sums_name = cfg["decisionbank_sums"]
    sums = _download(cfg, "decisionbank", sums_name, scratch)
    pins = cfg["decisionbank_sha256"]
    official = {}
    for line in sums.read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            continue
        sha, name = parts
        name = name.removeprefix("*").removeprefix("./")
        if name in pins:
            _require(name not in official, f"Duplicate official checksum: {name}")
            official[name] = sha.lower()
    _require(official == pins, "Official DecisionBank SHA256SUMS disagrees with the frozen checksums")
    paths = {}
    for name in sorted(pins):
        path = _download(cfg, "decisionbank", name, scratch)
        _require(ck.sha256_file(path) == pins[name], f"DecisionBank checksum mismatch: {name}")
        paths[name] = path
    info = {
        "repo": cfg["decisionbank_repo"], "revision": cfg["decisionbank_revision"],
        "config": cfg["decisionbank_config"],
        "sha256": {**official, sums_name: ck.sha256_file(sums)},
        "card": _card(paths.pop("README.md")),
        "card_terms": "Research only. Preserve attribution and review original terms before redistribution.",
    }
    return list(paths.values()), info


def _audit(stage, cfg):
    with tempfile.TemporaryDirectory(prefix="w1-02-db-", dir="/tmp") as scratch:
        paths, source = _db_files(cfg, scratch)
        expected = cfg["decisionbank_rows"]
        origin = _Union(expected)
        group_owners, ref_owners = {}, {}
        candidates, seen_ids = [], set()
        audit, licenses, by_reason = Counter(), Counter(), Counter()
        n = renormalized = nonmax = 0
        for i, row in _scan(paths):
            _require(i < expected, "Too many DecisionBank rows")
            row_id = _ident(row["id"])
            group = _ident(row.get("group_id"))
            dataset, license_text, part = row["source_dataset"], row["source_license"], row["part"]
            _require(all(isinstance(x, str) and x.strip() for x in (dataset, license_text, part)),
                     f"Invalid source metadata at DecisionBank row {i}")
            _require(row_id and row_id not in seen_ids, f"Empty or duplicate DecisionBank ID at row {i}")
            seen_ids.add(row_id)
            group_key = _digest(group) if group else None
            ref = _ref_key(dataset, row.get("source_ref"))
            # Build the complete original relation before discarding any row.
            _link(origin, group_owners, group_key, i)
            _link(origin, ref_owners, ref, i)
            reason, normalized, label_differs = _screen(row)
            n += 1
            licenses[license_text] += 1
            by_reason[reason] += 1
            audit[dataset, license_text, reason, part] += 1
            if reason == "eligible":
                renormalized += normalized
                nonmax += label_differs
                candidates.append({
                    "origin": i, "group": group_key, "ref": ref,
                    **_source_keys(dataset, row_id, group), "row": row,
                })
        _require(n == expected, f"DecisionBank row count mismatch: {n}/{expected}")
        _require(sum(licenses.values()) == sum(by_reason.values()) == n, "Incomplete license audit")
        eligible_indices = {item["origin"] for item in candidates}
        for item in candidates:
            item["origin"] = origin.find(item["origin"])
        eligible_origins = {item["origin"] for item in candidates}
        linked = {}
        for i in range(n):
            if i not in eligible_indices:
                root = origin.find(i)
                if root in eligible_origins:
                    linked[i] = root

        def probes():
            # Linked excluded rows can veto that origin, never enter the training pool.
            for i, row in _scan(paths, linked):
                try:
                    content = _db_content(row)
                    yield {
                        "origin": linked[i],
                        **_source_keys(row["source_dataset"], _ident(row["id"]), _ident(row.get("group_id"))),
                        **_fingerprints(content),
                        "grams": base64.b64encode(_gram_blob(content)).decode("ascii"),
                    }
                except (KeyError, TypeError, ValueError, OverflowError):
                    yield {"origin": linked[i], "unprofiled": True}

        info = {
            "source": {**source, "rows": n},
            "license_allowlist_exact": sorted(LICENSES),
            "all_raw_license_counts": dict(licenses),
            "license_whitelist_rows": sum(licenses[lic] for lic in LICENSES),
            "counts_by_reason": dict(by_reason),
            "counts_by_source_license_reason_part": [
                {"source_dataset": d, "source_license": lic, "reason": reason, "part": part, "rows": count}
                for (d, lic, reason, part), count in sorted(audit.items())
            ],
            "eligible_origins": len(eligible_origins),
            "linked_excluded_rows": len(linked),
            "renormalized_targets": renormalized,
            "stored_label_not_soft_argmax": nonmax,
            "null_targets": "excluded, not filled with one-hot targets",
        }
        stage.publish(chain(
            [("audit.json", ck._json_bytes(info))],
            _shards("candidate", candidates, cfg["pool_shard_size"]),
            _shards("linked", probes() if linked else (), cfg["pool_shard_size"]),
        ))


def _print_audit(info):
    sources = defaultdict(lambda: defaultdict(Counter))
    for row in info["counts_by_source_license_reason_part"]:
        sources[row["source_dataset"]][row["source_license"]][row["reason"]] += row["rows"]
    print(f"[W1-02] DecisionBank-260k | 总数 {info['source']['rows']} | "
          f"许可白名单 {info['license_whitelist_rows']} | 候选 {info['counts_by_reason'].get('eligible', 0)}",
          flush=True)
    print("筛选统计", info["counts_by_reason"], flush=True)
    for source, licenses in sorted(sources.items()):
        n = sum(sum(reasons.values()) for reasons in licenses.values())
        cols = []
        for lic, reasons in sorted(licenses.items()):
            retained = reasons.get("eligible", 0)
            excluded = ",".join(f"{k}:{v}" for k, v in sorted(reasons.items()) if k != "eligible")
            cols.append(f"{lic}={sum(reasons.values())}/{retained}" + (f" [{excluded}]" if excluded else ""))
        print(f"  {source} n={n} | 原始/候选 | " + " | ".join(cols), flush=True)


def _decode_grams(row):
    raw = base64.b64decode(row["grams"], validate=True)
    _require(raw and len(raw) % 32 == 0, "Invalid gram fingerprint blob")
    return raw


def _near_pairs(docs, wanted, stats):
    """Exact prefix join on SHA-256 gram sets.

    Kind 0: eligible, 1: external, 2: linked excluded (external probes only).
    Prefix postings are length-ordered and contain packed document/term positions.
    """
    if not docs:
        return
    docs.sort(key=lambda d: len(d[2]))
    stats["join_documents"] = len(docs)
    kinds, anchors, lengths = zip(*((kind, anchor, len(raw) // 32) for kind, anchor, raw in docs))
    raw = np.frombuffer(b"".join(doc[2] for doc in docs), dtype="V32")
    docs.clear()
    keys, inverse, df = np.unique(raw, return_inverse=True, return_counts=True)
    del raw, keys
    _require(len(df) < 2**32 and max(lengths) < 2**32 and len(lengths) < 2**32,
             "Near-duplicate index exceeds packed ID capacity")
    rank = np.empty(len(df), dtype=np.uint32)
    # Stable sorting uses the same hash ordering to break frequency ties in all documents.
    rank[np.argsort(df, kind="stable")] = np.arange(len(df), dtype=np.uint32)
    singleton_ranks = int(np.count_nonzero(df == 1))
    dense = rank[inverse.reshape(-1)]
    del rank, inverse, df

    postings = ({}, {}, {})
    compatible = ((0, 1), (0, 2), (1,))
    gram_sets, offset = [], 0
    for i, (kind, anchor, n) in enumerate(zip(kinds, anchors, lengths)):
        doc = dense[offset:offset + n]
        offset += n
        doc.sort()
        gram_sets.append(doc)
        min_size = (4 * n + 4) // 5
        stop = n - min_size + 1
        first = bisect_left(doc, singleton_ranks, 0, stop)
        lo = bisect_left(lengths, min_size, 0, i)
        prefix = doc[first:stop].tolist()
        seen = set()
        for p, term in enumerate(prefix, first):
            for other_kind in compatible[kind]:
                post = postings[other_kind].get(term)
                if post is None:
                    continue
                for h in range(bisect_left(post, lo << 32), len(post)):
                    packed = post[h]
                    j, q = packed >> 32, packed & 0xffffffff
                    if j in seen:
                        continue
                    seen.add(j)
                    if not wanted(kind, anchor, other_kind, anchors[j]):
                        continue
                    m = lengths[j]
                    # The first shared prefix term is the first shared term overall.
                    required = (4 * (n + m) + 8) // 9
                    if min(n - p, m - q) < required:
                        continue
                    stats["exact_jaccard_checks"] += 1
                    other = gram_sets[j]
                    positions = np.searchsorted(doc, other)
                    valid = positions < n
                    overlap = int(np.count_nonzero(doc[positions[valid]] == other[valid]))
                    if 9 * overlap >= 4 * (n + m):
                        yield kind, anchor, other_kind, anchors[j]
        own = postings[kind]
        for p, term in enumerate(prefix, first):
            post = own.get(term)
            if post is None:
                post = own[term] = array("Q")
            post.append((i << 32) | p)
        if (i + 1) % 10000 == 0:
            print(f"[W1-02] D4 prefix join {i + 1}/{len(lengths)}", flush=True)


def _rank(seed, namespace, value):
    return _digest((seed, namespace, value))


def _assign(groups, entries, cfg):
    n = sum(map(len, groups.values()))
    _require(n >= sum(WORK_SIZE.values()), f"Clean pool too small: {n} rows")
    targets = {s: n * PERCENT[s] // 100 for s in SPLITS}
    remainders = sorted(SPLITS, key=lambda s: -(n * PERCENT[s] % 100))
    for s in remainders[:n - sum(targets.values())]:
        targets[s] += 1
    _require(all(targets[s] >= WORK_SIZE[s] for s in SPLITS),
             f"Insufficient rows for the requested proportions and frozen work sets: {targets}")

    component_ids = {
        root: _digest(("component", min(entries[i]["row"]["id"] for i in members)))
        for root, members in groups.items()
    }
    order = sorted(groups, key=lambda root: (
        -len(groups[root]), _rank(cfg["seed"], "split", component_ids[root]),
    ))
    assignment, counts = {}, Counter()
    for root in order:
        # Balance whole groups by relative fill, including multi-row families in small splits.
        split = min(SPLITS, key=lambda s: (counts[s] / targets[s], -targets[s]))
        assignment[root] = split
        counts[split] += len(groups[root])
    _require(all(counts[s] >= WORK_SIZE[s] for s in SPLITS),
             f"Whole-component split cannot supply the required work sets: {dict(counts)}")
    return assignment, component_ids, targets


def _intersections(sets, ext_keys, bad_origins, bad_components, near_origins):
    pairs = {}
    for a, b in combinations(SPLITS, 2):
        pairs[f"{a}/{b}"] = {k: len(sets[a][k] & sets[b][k]) for k in sets[a]}
    external = {
        s: {
            **{k: len(sets[s][k] & ext_keys[k]) for k in EXTERNAL_KEYS},
            "tainted_origin": len(sets[s]["origin"] & bad_origins),
            "tainted_component": len(sets[s]["component"] & bad_components),
            "external_near_origin": len(sets[s]["origin"] & near_origins),
        }
        for s in SPLITS
    }
    for table in (pairs, external):
        for name, values in table.items():
            _require(not any(values.values()), f"Leakage assertion failed for {name}: {values}")
    return {"between_splits": pairs, "against_external": external}


def _clean(stage, audit, external, cfg):
    entries = list(_rows(audit.parts("candidate")))
    n = len(entries)
    print(f"[W1-02] D3/D4 | {n} candidates | building fingerprints", flush=True)
    duplicates, family = _Union(n), _Union(n)
    origin_owner, sq_owner, full_owner = {}, {}, {}
    exact_external, bad_probe, near_external = set(), set(), set()
    ext_keys = {k: set() for k in EXTERNAL_KEYS}
    docs, profiles = [], []
    ext_blobs = set()

    def ext_match(record, profile):
        return any((profile.get(k) if k in ("full", "sq") else record.get(k)) in ext_keys[k]
                   for k in EXTERNAL_KEYS)

    for row in _rows(external.parts("fingerprints")):
        for k in EXTERNAL_KEYS:
            if row[k] is not None:
                ext_keys[k].add(row[k])
        blob = _decode_grams(row)
        if blob not in ext_blobs:
            ext_blobs.add(blob)
            docs.append((1, -1, blob))
    del ext_blobs

    for i, item in enumerate(entries):
        content = _db_content(item["row"])
        fp = _fingerprints(content)
        profiles.append(fp)
        _link(family, origin_owner, item["origin"], i)
        _link(family, sq_owner, fp["sq"], i)
        j = full_owner.setdefault(fp["full"], i)
        if j == i:
            docs.append((0, i, _gram_blob(content)))
        else:
            duplicates.union(i, j)
            family.union(i, j)
        if ext_match(item, fp):
            exact_external.add(i)

    probe_stats = Counter()
    for record in _rows(audit.parts("linked")):
        i = origin_owner[record["origin"]]
        if record.get("unprofiled"):
            probe_stats["unprofiled"] += 1
            bad_probe.add(i)
        elif ext_match(record, record):
            probe_stats["exact_external"] += 1
            exact_external.add(i)
        else:
            docs.append((2, i, _decode_grams(record)))

    blocked = exact_external | bad_probe

    def wanted(ka, a, kb, b):
        if ka == kb == 0:
            return duplicates.find(a) != duplicates.find(b)
        anchor = b if ka == 1 else a
        return anchor not in blocked and anchor not in near_external

    near_stats = Counter(join_documents=0, exact_jaccard_checks=0, duplicate_unions=0)
    for ka, a, kb, b in _near_pairs(docs, wanted, near_stats):
        if ka == kb == 0:
            duplicates.union(a, b)
            family.union(a, b)
            near_stats["duplicate_unions"] += 1
        else:
            near_external.add(b if ka == 1 else a)

    bad_components = {family.find(i) for i in blocked | near_external}
    bad_origins, safe_full, representatives = set(), set(), {}
    safe = 0
    for i, item in enumerate(entries):
        if family.find(i) in bad_components:
            bad_origins.add(item["origin"])
            continue
        safe += 1
        safe_full.add(profiles[i]["full"])
        cluster = duplicates.find(i)
        score = _rank(cfg["seed"], "dedup", item["row"]["id"])
        if cluster not in representatives or score < representatives[cluster][0]:
            representatives[cluster] = (score, i)

    groups = defaultdict(list)
    for _, i in representatives.values():
        groups[family.find(i)].append(i)
    assignment, component_ids, targets = _assign(groups, entries, cfg)
    fields = ("id", "group", "ref", "origin", "component", "duplicate_cluster", *EXTERNAL_KEYS)
    sets = {s: {k: set() for k in fields} for s in SPLITS}
    retained = {s: [] for s in SPLITS}
    by_source = {s: Counter() for s in SPLITS}
    for root, members in groups.items():
        split = assignment[root]
        for i in members:
            item, fp = entries[i], profiles[i]
            row = item["row"]
            values = {
                "id": row["id"], "group": item["group"], "ref": item["ref"],
                "origin": item["origin"], "component": root, "duplicate_cluster": duplicates.find(i),
                "full": fp["full"], "sq": fp["sq"],
                "id_sha256": item["id_sha256"], "group_sha256": item["group_sha256"],
                "source_id": item["source_id"], "source_group": item["source_group"],
            }
            for k, value in values.items():
                if value is not None:
                    sets[split][k].add(value)
            retained[split].append({**row, "split": split, "component": component_ids[root]})
            by_source[split][row["source_dataset"]] += 1

    clean_n = sum(map(len, retained.values()))
    _require(clean_n == len(representatives), "Clean-pool count mismatch")
    checks = _intersections(sets, ext_keys, bad_origins, bad_components,
                            {entries[i]["origin"] for i in near_external})
    info = {
        "candidate_rows": n,
        "external_exact_witness_anchors": len(exact_external),
        "external_near_witness_anchors": len(near_external),
        "linked_probe_counts": dict(probe_stats),
        "tainted_components": len(bad_components),
        "tainted_origins": len(bad_origins),
        "external_or_unprofiled_rows_removed": n - safe,
        "exact_duplicate_rows_removed": safe - len(safe_full),
        "near_duplicate_rows_removed": len(safe_full) - clean_n,
        "retained_rows": clean_n,
        "retained_components": len(groups),
        "largest_retained_component": max(map(len, groups.values())),
        "split_requested_percent": PERCENT,
        "split_target_rows": targets,
        "split_rows": {s: len(retained[s]) for s in SPLITS},
        "split_components": {s: len(sets[s]["component"]) for s in SPLITS},
        "split_by_source": {s: dict(counts) for s, counts in by_source.items()},
        "intersections": checks,
        "d3": (
            "Field hashes do not link by themselves. Full content uses state, question "
            "and the unordered description multiset. Contextual state+question and "
            "original source relations isolate families without selecting one row per family."
        ),
        "d4": {
            "threshold": "4/5",
            "text": "normalized state, question, sorted option descriptions with field boundaries",
            "short_text": "one whole-token-sequence gram below five tokens. CJK characters split",
            "search": "global DF order, exact prefix candidates and exact overlap of SHA-256 gram sets",
            "scope": "within and between candidate groups and against frozen external rows",
            "action": "one representative per duplicate cluster. Veto entire externally linked component",
            "semantic_review": "not performed. No claim about semantic paraphrases or base-model overlap",
            **dict(near_stats),
        },
        "d7": "No order variants generated before split assignment.",
        "d8": "No teacher outputs. Future outputs, including failures, must inherit the original split.",
        "d9": "No additional OOD set. Future OOD isolation must include original problem families across languages.",
    }
    stage.publish(chain(
        [("pool.json", ck._json_bytes(info))],
        *(_shards(s, retained[s], cfg["pool_shard_size"]) for s in SPLITS),
    ))


def _model_identity(model, tokenizer, model_revision):
    config = model.config
    tokenizer_revision = (getattr(tokenizer, "init_kwargs", None) or {}).get("_commit_hash")
    # W1-01 Cell 2 keeps the resolved Hub SHA even when config._commit_hash is None.
    observed = getattr(config, "_commit_hash", None)
    model_revision = model_revision or observed or tokenizer_revision
    _require(isinstance(model_revision, str) and re.fullmatch(r"[a-f0-9]{40}", model_revision),
             "Supply the resolved W1-01 SHA with model_revision=revision")
    for sha in (observed, tokenizer_revision):
        if isinstance(sha, str) and re.fullmatch(r"[a-f0-9]{40}", sha):
            _require(sha == model_revision, "Inconsistent model/tokenizer revisions")
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        encoding = _loads(backend.to_str())
        # Encoding uses neither backend padding nor backend truncation.
        encoding.pop("padding", None)
        encoding.pop("truncation", None)
    else:
        encoding = tokenizer.get_vocab()
    tokenizer_sha = _digest({
        "type": type(tokenizer).__qualname__, "encoding": encoding,
        "chat_template": getattr(tokenizer, "chat_template", None),
        "special_tokens": tokenizer.special_tokens_map,
    })
    return {
        "model_revision": model_revision,
        "model_type": getattr(config, "model_type", None),
        "model_class": type(model).__qualname__,
        "attention": getattr(config, "_attn_implementation", None),
        "tokenizer_revision": tokenizer_revision,
        "tokenizer_sha256": tokenizer_sha,
        "runtime_versions": {
            k: str(getattr(sys.modules.get(k), "__version__", "unreported"))
            for k in ("torch", "transformers", "peft")
        },
    }


def _work(store, pool, split, tokenizer, cfg, model_key):
    plan = _Artifact(store, f"plan-{split}", {"pool": pool.sha, "model_and_code": model_key})
    by_id = None

    def pool_rows():
        items = {row["id"]: row for row in _rows(pool.parts(split))}
        _require(all(row["split"] == split for row in items.values()), f"Wrong split in pool: {split}")
        return items

    if plan.ref is None:
        by_id = pool_rows()
        picked, too_long, tested, longest = [], 0, 0, 0
        for row_id in sorted(by_id, key=lambda x: _rank(cfg["seed"], f"work-{split}", x)):
            row = by_id[row_id]
            # The views here are transient length checks. Only native rows are published.
            encoded = ev.encode_orders(tokenizer, row, cfg)
            _require(set(encoded) == set(ORDERS), "Invalid encode_orders keys")
            length = max(len(ids) for ids, _ in encoded.values())
            _require(length > 0, "Empty encoded prompt")
            tested += 1
            if length > cfg["max_tokens"]:
                too_long += 1
                continue
            longest = max(longest, length)
            picked.append(row_id)
            if len(picked) == WORK_SIZE[split]:
                break
        _require(len(picked) == WORK_SIZE[split],
                 f"{split}: only {len(picked)}/{WORK_SIZE[split]} length-eligible rows | "
                 f"tested={tested}, overlength={too_long} | no cross-split fill")
        specs, combined = [], hashlib.sha256()
        for i, ids in enumerate(_chunks(picked, cfg["shard_size"])):
            raw = _jsonl(by_id[row_id] for row_id in ids)
            combined.update(raw)
            specs.append({"index": i, "ids": ids, "input_sha256": _sha(raw)})
        selection = {
            "split": split, "rows": len(picked), "ordered_ids_sha256": _digest(picked),
            "rows_sha256": combined.hexdigest(), "tested": tested, "overlength": too_long,
            "max_selected_prompt_tokens": longest, "shards": specs,
        }
        plan.publish([("selection.json", ck._json_bytes(selection))])

    selection = plan.json("selection.json")
    flat_ids = [row_id for spec in selection["shards"] for row_id in spec["ids"]]
    _require(selection["split"] == split
             and selection["rows"] == len(flat_ids) == len(set(flat_ids)) == WORK_SIZE[split]
             and _digest(flat_ids) == selection["ordered_ids_sha256"], f"Invalid selection: {split}")
    work = []
    for i, spec in enumerate(selection["shards"]):
        _require(spec["index"] == i and 0 < len(spec["ids"]) <= cfg["shard_size"],
                 f"Invalid work shard specification: {split}/{i}")
        shard = _Artifact(store, f"work-{split}", {
            "plan": plan.sha, "index": i, "input_sha256": spec["input_sha256"],
        })
        if shard.ref is None:
            if by_id is None:
                by_id = pool_rows()
            raw = _jsonl(by_id[row_id] for row_id in spec["ids"])
            _require(_sha(raw) == spec["input_sha256"], f"Work input changed: {split}/{i}")
            shard.publish([("rows.jsonl", raw)])
        _require(shard.ref["files"]["rows.jsonl"] == spec["input_sha256"],
                 f"Invalid resumed work input: {split}/{i}")
        work.append(shard)
    print(f"[W1-02] work {split}: {selection['rows']} rows, {selection['overlength']} overlength skipped, "
          f"{len(work)} verified shards", flush=True)
    return work, {
        **{k: v for k, v in selection.items() if k != "shards"},
        "plan": plan.ref, "shards": [shard.ref for shard in work],
    }


def _check_predictions(rows, preds):
    _require(isinstance(preds, list) and len(rows) == len(preds), "Prediction count mismatch")
    for row, pred in zip(rows, preds):
        _require(pred["id"] == row["id"] and pred["label"] == row["label"]
                 and pred["target_distribution"] == row["target_distribution"],
                 f"Prediction/input mismatch: {row['id']}")
        views, k = pred["views"], len(row["options"])
        _require(set(views) == set(ORDERS), "Prediction views mismatch")
        for name in ORDERS:
            view = views[name]
            p, order, mass = view["probs"], list(view["order"]), view["mass"]
            identity = list(range(k))
            _require(sorted(order) == identity
                     and (name != "original" or order == identity)
                     and (name != "shuffled" or order != identity), "Invalid prediction permutation")
            _require(len(p) == k and all(math.isfinite(x) and x >= 0 for x in p)
                     and math.isclose(math.fsum(p), 1.0, abs_tol=1e-5)
                     and math.isfinite(mass) and 0 <= mass <= 1.0 + 1e-6,
                     "Invalid prediction probability or vocabulary mass")


def _evaluate(store, split, work, model, tokenizer, cfg, model_key):
    predictions, refs = [], []
    for i, shard in enumerate(work):
        artifact = _Artifact(store, f"pred-{split}", {
            "model_and_code": model_key, "work_manifest": shard.sha,
            "input_sha256": shard.ref["files"]["rows.jsonl"],
        })
        rows = list(_rows([shard.file("rows.jsonl")]))
        resumed = artifact.ref is not None
        if resumed:
            preds = artifact.json("predictions.json")
        else:
            preds = ev.predict_shard(model, tokenizer, rows, cfg)
        _check_predictions(rows, preds)
        if not resumed:
            artifact.publish([("predictions.json", ck._json_bytes(preds))])
        predictions.extend(preds)
        refs.append(artifact.ref)
        print(f"[W1-02] S1 {split} {i + 1}/{len(work)}: {'resumed' if resumed else 'published'}", flush=True)
    _require(len(predictions) == WORK_SIZE[split], f"Incomplete predictions: {split}")
    metrics = ev.summarize(predictions, cfg)
    ev.print_summary(split, metrics)
    return {"metrics": metrics, "prediction_shards": refs}


def _publish_report(root, store, report):
    name = "w1_02_report.json"
    raw = ck._json_bytes(report)
    digest = _sha(raw)
    artifact = _Artifact(store, "report", {"content_sha256": digest})
    if artifact.ref is None:
        artifact.publish([(name, raw)])
    _require(artifact.ref["files"][name] == digest, "Report artifact checksum mismatch")
    dst = root / name
    _require(not dst.is_symlink(), "Refusing to publish a report through a symlink")
    if not dst.is_file() or ck.sha256_file(dst) != digest:
        with tempfile.TemporaryDirectory(dir=root, prefix=".w1-02-report-") as temp:
            tmp = Path(temp) / name
            ck._publish_bytes(tmp, raw)
            os.replace(tmp, dst)
    readback = dst.read_bytes()
    _require(_sha(readback) == digest, f"Report readback checksum mismatch: {dst}")
    print(f"[W1-02] {dst} sha256={digest} | manifest={artifact.ref['path']}", flush=True)
    return _loads(readback)


def run_w1_02(model, tokenizer, cfg_path="configs/w1_02.yaml", *, model_revision=None):
    """Audit and freeze data, then evaluate the supplied, already-resident base."""
    cfg = _config(cfg_path)
    root = _drive(cfg["drive_root"])
    store = (root / "w1_02").resolve()
    _require(store.is_relative_to(root) and store != root, "Invalid W1-02 artifact store")
    base = ev.check_base(model, tokenizer, cfg)

    src = Path(__file__).parent
    code = {name: ck.sha256_file(src / name)
            for name in ("data.py", "checkpoint.py", "evaluate.py", "decision.py")}
    model_key = {"identity": _model_identity(model, tokenizer, model_revision),
                 "implementation_sha256": code}
    data_key = {
        "config_sha256": _digest(cfg),
        "implementation_sha256": {k: code[k] for k in ("data.py", "checkpoint.py")},
        "python": list(sys.version_info[:3]), "unicode": unicodedata.unidata_version,
        "numpy": np.__version__, "pyyaml": yaml.__version__,
    }

    external = _Artifact(store, "external", data_key)
    if external.ref is None:
        _freeze_external(external, cfg)
    external_info = external.json("source.json")
    print(f"[W1-02] OpenDecisions frozen | {external_info['rows']} rows, "
          f"revision={external_info['revision']} | leakage checks only", flush=True)

    audit = _Artifact(store, "source-audit", {"data": data_key, "external_manifest": external.sha})
    if audit.ref is None:
        _audit(audit, cfg)
    audit_info = audit.json("audit.json")
    _print_audit(audit_info)

    pool = _Artifact(store, "clean-pool", {"audit_manifest": audit.sha, "external_manifest": external.sha})
    if pool.ref is None:
        _clean(pool, audit, external, cfg)
    clean = pool.json("pool.json")
    for table in clean["intersections"].values():
        _require(all(not any(values.values()) for values in table.values()), "Nonzero saved leakage count")
    print(f"[W1-02] 许可白名单 {audit_info['license_whitelist_rows']} | "
          f"可用候选 {clean['candidate_rows']} | 去重留存 {clean['retained_rows']} | "
          f"external/unprofiled removed={clean['external_or_unprofiled_rows_removed']} | "
          f"exact/near removed={clean['exact_duplicate_rows_removed']}/{clean['near_duplicate_rows_removed']} | "
          "all 10 split-pair and 5 external intersections zero", flush=True)
    print(f"[W1-02] split rows {clean['split_rows']} | components {clean['split_components']}", flush=True)

    work, work_info = {}, {}
    for split in SPLITS:
        work[split], work_info[split] = _work(store, pool, split, tokenizer, cfg, model_key)
    baselines = {
        split: _evaluate(store, split, work[split], model, tokenizer, cfg, model_key)
        for split in ("dev", "holdout")
    }
    report = {
        "schema": 1, "gate": G1, "config": cfg, "config_sha256": data_key["config_sha256"],
        "model": model_key, "base_check": base,
        "external": {"source": external_info, "artifact": external.ref},
        "audit": {"statistics": audit_info, "artifact": audit.ref},
        "clean_pool": {"statistics": clean, "artifact": pool.ref},
        "work": work_info,
        "w1_05_holdout": {
            "rows": WORK_SIZE["holdout"],
            "selection_manifest": work_info["holdout"]["plan"],
            "ordered_ids_sha256": work_info["holdout"]["ordered_ids_sha256"],
            "rows_sha256": work_info["holdout"]["rows_sha256"],
            "work_shards": work_info["holdout"]["shards"],
        },
        "baseline_s1": baselines,
    }
    return _publish_report(root, store, report)
