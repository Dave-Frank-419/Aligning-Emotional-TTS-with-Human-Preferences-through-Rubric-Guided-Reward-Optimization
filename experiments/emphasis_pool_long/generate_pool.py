"""Derived from experiments/emphasis_pool/generate_pool.py at 8078e42265905cc7b93ee751e7d0bdb100b35bd7 (SHA-256 c8f2ae89303c14c45cd993f0643bbf402f9981a8108bc06cc7bfab9d4688c640). Supports the six-speaker pool with a required receipt and a separate output identity."""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile

import numpy as np
import soundfile as sf


SAMPLE_RATE = 24000
SUPERVISED_CHECKPOINT = "685f017cb526964692cbbf57d69cc1291bdda5f67305eaee3b59460192a78cef"
EMOTIONS = ("neutral", "angry", "happy", "sad", "surprise")
POOL_VOICES = (11, 13, 15, 16, 18, 20)
SHARED_RENDERER = Path(__file__).resolve().parents[1] / "emphasis_pool"


def sha256_file(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8") + bytes([10])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def shard_number(value):
    match = re.fullmatch("([1-9][0-9]*)/([1-9][0-9]*)", value)
    if not match or int(match[1]) > int(match[2]):
        raise argparse.ArgumentTypeError("Use a one-based shard K/N, with K at most N")
    return int(match[1]), int(match[2])


def dataset_file(root, relative):
    require(isinstance(relative, str) and relative and chr(92) not in relative and ":" not in relative
            and all(part not in ("", ".", "..") for part in relative.split("/")),
            f"Expected a relative dataset path: {relative}")
    path = (root / PurePosixPath(relative)).resolve(strict=True)
    require(path.is_relative_to(root) and path.is_file(), f"Not a file inside the dataset: {relative}")
    return path


def validate_requests(path, vectors_dir, esd, word_spans):
    requests, row_hashes, prompts, vectors, prompt_hashes = [], {}, {}, {}, {}
    used_ids = set()
    with path.open("rb") as stream:
        for line_number, raw in enumerate(stream, start=1):
            try:
                row = json.loads(raw)
                ident = row["id"]
                require(isinstance(ident, str) and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,119}", ident)
                        and ident.upper() not in {"CON","PRN","AUX","NUL",*(f"COM{i}" for i in range(1,10)),*(f"LPT{i}" for i in range(1,10))},
                        "Unsafe recording ID")
                require(ident.casefold() not in used_ids, f"Duplicate ID: {ident}")
                used_ids.add(ident.casefold())
                require(type(row["voice"]) is int and row["voice"] in POOL_VOICES
                        and row["emotion"] in EMOTIONS, f"Unknown voice or emotion: {ident}")
                require(type(row["seed"]) is int and 0 <= row["seed"] < 2**63, f"Invalid seed: {ident}")
                require(all(isinstance(row[k], str) and row[k].strip() and row[k].isprintable()
                            for k in ("text", "prompt_text")), f"Invalid text: {ident}")
                span = row["emphasis_span"]
                require(isinstance(span, list) and len(span) == 2 and all(type(v) is int for v in span)
                        and tuple(span) in word_spans(row["text"]), f"Marker must cover one whole word: {ident}")
                require(type(row["marker_guidance"]) in (int,float) and row["marker_guidance"] == 128
                        and row["ctrl"] == [3,3,3] and all(type(x) is int for x in row["ctrl"]),
                        f"Unexpected control or marker guidance: {ident}")
                for key in ("prompt_seconds", "target_seconds", "total_seconds_budget"):
                    value = row[key]
                    require(type(value) in (float,int) and math.isfinite(value) and value > 0,
                            f"Invalid {key}: {ident}")
                require(math.isclose(row["prompt_seconds"] + row["target_seconds"],
                                     row["total_seconds_budget"], rel_tol=0, abs_tol=1e-9),
                        f"Duration budget differs from the original lengths: {ident}")
                relative = row["prompt"]
                if relative not in prompts:
                    prompts[relative] = dataset_file(esd, relative)
                    prompt_hashes[relative] = sha256_file(prompts[relative])
                if "prompt_sha256" in row:
                    require(row["prompt_sha256"] == prompt_hashes[relative], f"Prompt hash mismatch: {ident}")
                digest = row["vector_sha256"]
                require(isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest)
                        and row["vector"] == digest + ".npy", f"Invalid vector name: {ident}")
                if digest not in vectors:
                    source = dataset_file(vectors_dir, row["vector"])
                    require(sha256_file(source) == digest, f"Vector hash mismatch: {ident}")
                    vector = np.load(source, allow_pickle=False)
                    require(vector.shape == (1024,) and vector.dtype == np.float32 and np.isfinite(vector).all(),
                            f"Invalid emotion vector: {ident}")
                    vectors[digest] = vector
                requests.append(row)
                row_hashes[ident] = hashlib.sha256(raw.rstrip(bytes([13,10]))).hexdigest()
            except (KeyError, TypeError, ValueError, OSError) as exc:
                raise ValueError(f"{path.name}, line {line_number}: {exc}") from exc
    require(requests, "Empty request list")
    return requests, row_hashes, prompts, vectors, prompt_hashes


@contextmanager
def locked(path, wait):
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            flags = fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB
            fcntl.flock(stream, flags)
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def atomic_bytes(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".part", delete=False) as tmp:
        if os.name == "posix":
            os.fchmod(tmp.fileno(), 0o644)
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        pending = Path(tmp.name)
    os.replace(pending, path)


def bind_output(out, identity):
    out.mkdir(parents=True, exist_ok=True)
    with locked(out / ".pool.lock", wait=True):
        marker = out / "run.json"
        if marker.exists():
            require(json.loads(marker.read_bytes()) == identity,
                    "Output already belongs to different inputs, code, or shard count")
        else:
            require(not any(out.glob("generated_*of*.jsonl")), "Unidentified output journals")
            atomic_bytes(marker, json_bytes(identity))


def wave_stats(wave):
    require(wave.ndim == 1 and wave.size and np.isfinite(wave).all(), "Empty or non-finite waveform")
    peak = float(np.max(np.abs(wave)))
    require(peak > 0, "Silent waveform")
    return wave.size, peak


def committed_records(journal, expected, hashes):
    records, repeated = {}, set()
    if journal.exists():
        with journal.open("rb") as stream:
            for raw in stream:
                try:
                    row = json.loads(raw)
                    ident = row["id"]
                    require(isinstance(ident, str) and ident in expected, "Foreign ID in shard journal")
                    if ident in records:
                        repeated.add(ident)
                    records[ident] = row
                except (KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError):
                    continue
    valid = {}
    for ident,row in records.items():
        path = journal.parent / (ident + ".wav")
        if ident in repeated or not path.is_file() or row.get("request_sha256") != hashes[ident]:
            continue
        if row.get("sha256") != sha256_file(path):
            continue
        try:
            info = sf.info(path)
            if info.format != "WAV" or info.subtype != "FLOAT" or info.channels != 1 or info.samplerate != SAMPLE_RATE:
                continue
            wave, _ = sf.read(path, dtype="float32")
            samples, peak = wave_stats(wave)
        except (OSError, RuntimeError, ValueError):
            continue
        if row.get("samples") == samples and row.get("peak") == peak:
            valid[ident] = row
    return valid


def shard_requests(requests, shard):
    """Keep the two word placements of an acoustic context on the same card."""
    number, count = shard
    groups = {}
    selected = []
    for row in requests:
        key = (row["voice"], row["text"], row["emotion"], row["seed"])
        if key not in groups:
            groups[key] = len(groups) % count + 1
        if groups[key] == number:
            selected.append(row)
    return selected


def generate_shard(out, requests, hashes, shard, limit, synthesize):
    number, count = shard
    assigned = shard_requests(requests, shard)
    journal = out / f"generated_{number}of{count}.jsonl"
    selected = assigned[:limit]
    with locked(out / f".shard_{number}of{count}.lock", wait=False):
        records = committed_records(journal, {r["id"] for r in assigned}, hashes)
        verified = b"".join(json_bytes(row) for row in records.values())
        if journal.exists() and journal.read_bytes() != verified:
            atomic_bytes(journal, verified)
        fresh = 0
        with journal.open("ab", buffering=0) as stream:
            for row in selected:
                ident = row["id"]
                if ident in records:
                    continue
                try:
                    wave = np.asarray(synthesize(row), dtype=np.float32)
                    samples, peak = wave_stats(wave)
                    dest = out / (ident + ".wav")
                    pending = out / (ident + ".wav.part")
                    with pending.open("wb") as file:
                        sf.write(file, wave, SAMPLE_RATE, format="WAV", subtype="FLOAT")
                        file.flush()
                        os.fsync(file.fileno())
                    digest = sha256_file(pending)
                    os.replace(pending, dest)
                    record = dict(id=ident, sha256=digest, samples=int(samples), peak=peak, request_sha256=hashes[ident])
                    stream.write(json_bytes(record))
                    os.fsync(stream.fileno())
                    fresh += 1
                except Exception as exc:
                    raise RuntimeError(f"Generation failed for {ident}: {exc}") from exc
    print(f"Shard {number}/{count}: {len(selected)} selected, {fresh} newly generated, {len(selected)-fresh} verified earlier", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("requests", "vectors", "vocab", "checkpoint", "esd", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--shard", type=shard_number, default=(1,1))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    require(args.limit is None or args.limit >= 0, "Limit must be nonnegative")
    if args.check:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(SHARED_RENDERER))
    from emphasis_inference import SAMPLING_SETTINGS, load_model, load_offline_vocoder, marked_tokens, read_prompt, render_clip, word_spans

    requests, hashes, prompts, vectors, prompt_hashes = validate_requests(
        args.requests, args.vectors.resolve(strict=True), args.esd.resolve(strict=True), word_spans)
    require({row["voice"] for row in requests} == set(POOL_VOICES), "Incomplete six-speaker pool")
    durations = {}
    checked_texts = set()
    for row in requests:
        relative = row["prompt"]
        if relative not in durations:
            audio, rate = read_prompt(prompts[relative])
            durations[relative] = audio.size(-1) / rate
        require(durations[relative] == row["prompt_seconds"], f"Different trimmed duration: {row['id']}")
        text_key = (row["prompt_text"], row["text"], tuple(row["emphasis_span"]))
        if text_key not in checked_texts:
            marked_tokens(*text_key)
            checked_texts.add(text_key)
    receipt = args.requests.parent / "bundle_receipt.json"
    require(receipt.is_file(), "The six-speaker pool needs its input receipt")
    bundle = json.loads(receipt.read_bytes())
    require(bundle.get("pool") == "long", "Different pool receipt")
    expected = {args.requests.name: sha256_file(args.requests), args.vocab.name: sha256_file(args.vocab)}
    expected.update({"vectors/" + key + ".npy": key for key in vectors})
    require(bundle["files"] == expected and bundle["checkpoint_sha256"] == SUPERVISED_CHECKPOINT,
            "Files differ from the prepared bundle receipt")
    require(sha256_file(args.checkpoint) == SUPERVISED_CHECKPOINT, "Wrong supervised checkpoint hash")
    model = load_model(args.checkpoint, args.vocab)
    device = "cpu" if args.check else "cuda"
    vocoder = load_offline_vocoder(device)
    shard = shard_requests(requests, args.shard)
    summary = dict(total=len(requests), shard=f"{args.shard[0]}/{args.shard[1]}", assigned=len(shard),
                   selected=len(shard[:args.limit]), voices=dict(Counter(r["voice"] for r in shard)),
                   emotions=dict(Counter(r["emotion"] for r in shard)))
    print(json.dumps(summary, sort_keys=True), flush=True)
    if args.check:
        return
    model.to(device).eval()
    entry = Path(__file__).resolve()
    generator_files = [entry, SHARED_RENDERER / "emphasis_inference.py", SHARED_RENDERER / "emphasis_backbone.py"]
    code_hashes = {path.relative_to(entry.parents[1]).as_posix(): sha256_file(path) for path in generator_files}
    identity = dict(requests_sha256=sha256_file(args.requests), checkpoint_sha256=SUPERVISED_CHECKPOINT,
                    vocab_sha256=sha256_file(args.vocab), prompts_sha256=hashlib.sha256(json_bytes(prompt_hashes)).hexdigest(),
                    shards=args.shard[1], sampling=SAMPLING_SETTINGS,
                    code_sha256=code_hashes)
    bind_output(args.out, identity)
    generate_shard(args.out, requests, hashes, args.shard, args.limit,
                   lambda row: render_clip(model, vocoder, row, prompts[row["prompt"]], vectors[row["vector_sha256"]]))


if __name__ == "__main__":
    main()
