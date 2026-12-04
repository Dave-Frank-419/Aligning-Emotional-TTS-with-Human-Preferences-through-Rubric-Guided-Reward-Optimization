# Derived from experiments/emphasis_dpo/portable_inputs.py, commit 8078e42265905cc7b93ee751e7d0bdb100b35bd7, SHA-256 92d292b36d434c0cabe12fb13b0a207e084f005ced23f51cf887c64e44528c2e. Differences: long-pool storage roots and complete recipe validation.
"""Verified, portable inputs for the word-emphasis preference fits."""

import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath

EMOTIONS = ("neutral", "angry", "happy", "sad", "surprise")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def logical_path(value):
    text = str(value)
    parts = PurePosixPath(text).parts
    require(parts and not text.startswith("/") and chr(92) not in text and ":" not in text and
            ".." not in parts and str(PurePosixPath(text)) == text, "Invalid logical input path")
    return text


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline=chr(10)) as target:
        json.dump(value, target, sort_keys=True, separators=(",", ":"))
        target.write(chr(10))
        target.flush()
        os.fsync(target.fileno())
    os.replace(temp, path)


class PortableInputs:
    """Map unchanged sample identities to host storage and verify their content."""

    def __init__(self, bundle, pool):
        self.bundle = Path(bundle).resolve(strict=True)
        require(pool == "long", "This input reader accepts only the long pool")
        self.pool = pool
        base = self.bundle.parent
        self.roots = {
            "bundle": self.bundle,
            "esd": Path(os.environ.get("EMPHASIS_ESD", base / "assets/esd")),
            "esd_vectors": base / "assets/esd_vectors",
            "shifted": base / "assets/shifted",
            "first_waves": base / "assets/first_waves",
            "first_vectors": base / "assets/first_vectors",
            "original": base / "original",
            "wide_waves": base.parent / "emphasis_pool_wide_20261202/generated",
            "wide_bundle": base.parent / "emphasis_pool_wide_20261202/bundle",
            "parent": base.parent / "emphasis_pool_wide_20261202",
        }
        shared = base.parent / "emphasis_runs_20261203"
        for key in ("esd_vectors", "shifted"):
            self.roots[key] = shared / "assets" / key
        self.roots["original"] = shared / "original"
        long_pool = base.parent / "emphasis_pool_long_20261204"
        self.roots.update(long_waves=long_pool / "generated", long_bundle=long_pool / "bundle")
        local = base / "local_roots.json"
        if local.exists():
            roots = read_json(local)
            require(set(roots) == set(self.roots), "Unexpected local roots")
            self.roots = {key: Path(value) for key, value in roots.items()}
        self.esd = self.roots["esd"]
        self.dataset_dir = self.bundle / "replay"
        self.labels = self.bundle / "labels/approved_emphasis_markers.csv"
        self.parent = self.resolve("parent/marker_step_16000.pt")
        self.legacy_state = self.resolve("original/state.pt")
        self.tables = [self.bundle / pool / (name + ".csv") for name in EMOTIONS]
        self.record = read_json(self.bundle / pool / "receipt.json")
        self.common = read_json(self.bundle / "common_receipt.json")
        require(self.record["schema"] == 1 and self.record["pool"] == pool, "Wrong pool receipt")
        require(self.common["schema"] == 1 and self.common["local_gate"]["released"] is True,
                "Missing local listening release")
        require(self.record["common_sha256"] == sha256(self.bundle / "common_receipt.json"),
                "Changed common receipt")
        self.digest = sha256(self.bundle / pool / "receipt.json")
        self.original_labels_hash = self.common["labels_original_sha256"]
        self.ancestry = self.record["historical_provenance"]
        self.gate = {key: self.ancestry[key] for key in ("gate_release_sha256", "pair_count_sha256")}
        self.splits = {name: set(texts) for name, texts in self.record["splits"].items()}
        require(set(self.splits) == {"train", "validation"} and not self.splits["train"] & self.splits["validation"],
                "Overlapping or invalid pair texts")
        self.records = {}
        for folder, document in [(self.bundle, self.common), (self.bundle / pool, self.record)]:
            catalog = folder / "assets.csv"
            require(sha256(catalog) == document["assets_sha256"], "Changed input file catalog")
            with catalog.open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    key = logical_path(row["key"])
                    require(key not in self.records, "Duplicate file in input catalogs")
                    self.records[key] = (int(row["bytes"]), row["sha256"])
        for path in [*self.tables, self.labels, self.dataset_dir / "vocab.txt", self.labels.with_suffix(".approval.json")]:
            key = "bundle/" + path.relative_to(self.bundle).as_posix()
            self.check_one(key)
        require(self.records["parent/marker_step_16000.pt"][1] == self.ancestry["parent_sha256"] ==
                self.common["local_gate"]["supervised_checkpoint_sha256"], "Parent identities disagree")

    def logical(self, path):
        text = str(path).replace(chr(92), "/")
        if not text.startswith("/") and ":" not in text:
            return logical_path(text)
        for marker, key in [("/data/ESD/", "esd"), ("/data/ESD_pitch_shifted/", "shifted")]:
            if marker in text:
                return logical_path(key + "/" + text.split(marker, 1)[1])
        raise ValueError("Unknown historical recording path")

    def resolve(self, logical):
        root, fragment = logical_path(logical).split("/", 1)
        if root == "esd" and fragment.endswith(".emo.npy"):
            root = "esd_vectors"
        require(root in self.roots, "Unknown portable storage root")
        return self.roots[root] / fragment

    def check_one(self, key):
        path = self.resolve(key)
        size, expected = self.records[key]
        require(path.is_file() and path.stat().st_size == size and sha256(path) == expected,
                "Missing or changed input: " + key)

    def verify_files(self):
        for key in self.records:
            self.check_one(key)

    def verify_recipe(self, args):
        # Original preference_markers.py, SHA-256 2a15e4116b3b8d2de83acf75315d900fc9f858d11aa16a4a24d49311ad612bc1.
        required = {"slot_draw", "monitor_times", "val_max", "pairs_per_step", "min_free_gb",
                    "level_match", "beta", "lr", "warmup", "seed", "sft_items", "sft_weight",
                    "sft_mix", "val_every", "couple_slots", "separate_clipping", "dataset",
                    "anchor", "anchor_items", "anchor_weight", "mem_gb", "steps", "state_every", "save"}
        require(required <= self.common["recipe"].keys(), "Incomplete long-run recipe")
        for key, expected in self.common["recipe"].items():
            require(key in args and args[key] == expected, "Changed training recipe: " + key)

    def is_legacy_state(self, path):
        path = Path(path)
        if self.pool != "first":
            return False
        witness = self.witness(path)
        if witness.exists():
            receipt = read_json(witness)
            initial = self.records["original/state.pt"][1]
            if receipt["pool_receipt_sha256"] != self.digest or initial not in receipt["allowed_sha256"]:
                return False
        return self.has_legacy_hash(path)

    def has_legacy_hash(self, path):
        size, expected = self.records["original/state.pt"]
        return path.is_file() and path.stat().st_size == size and sha256(path) == expected

    @staticmethod
    def witness(path):
        return Path(path).with_name(Path(path).name + ".receipt.json")

    def verify_resume(self, path, legacy=False):
        path = Path(path)
        if legacy:
            require(self.is_legacy_state(path), "Original state content differs from initial receipt")
            return
        record = read_json(self.witness(path))
        require(record["pool_receipt_sha256"] == self.digest and sha256(path) in record["allowed_sha256"],
                "State differs from its pool or verified save")

    def commit_state(self, temp, final):
        temp, final = Path(temp), Path(final)
        pending = sha256(temp)
        allowed = [pending]
        if final.exists():
            previous = sha256(final)
            witness = self.witness(final)
            if witness.exists():
                old = read_json(witness)
                require(old["pool_receipt_sha256"] == self.digest and previous in old["allowed_sha256"],
                        "Refusing to overwrite an unverified state")
            else:
                require(self.pool == "first" and previous == self.records["original/state.pt"][1],
                        "State has no valid predecessor")
            allowed.append(previous)
        witness = self.witness(final)
        atomic_json(witness, {"pool_receipt_sha256": self.digest, "allowed_sha256": allowed})
        os.replace(temp, final)
        atomic_json(witness, {"pool_receipt_sha256": self.digest, "allowed_sha256": [pending]})
