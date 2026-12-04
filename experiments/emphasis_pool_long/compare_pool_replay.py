"""Derived from experiments/emphasis_pool/generate_pool.py (8078e42, SHA-256 c8f2ae89303c14c45cd993f0643bbf402f9981a8108bc06cc7bfab9d4688c640); audits completed waveforms and compares the two generations.

Run after all six new shards have finished and before any instrument reads a new clip.
The original requests, output identity and journals are pinned to the December 2 pool.
The new request list, code and expected lengths must match the approved input receipt.
"""
import argparse
from datetime import datetime, timezone
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import soundfile as sf


OLD_REQUESTS = "49e780a4bf6489fd61c7524a4bfb1c6c7ed03fa50c06fe6f6c953706446a834f"
OLD_RUN = "5350bc2bd874cd86bb293af60264c656aa5061cc7670e6befd26f2d755afa939"
OLD_JOURNALS = {
    "generated_1of2.jsonl": "2e69dd08195f95c855f6719ad587616e37fd93484b1251f5c19d1232efbc317e",
    "generated_2of2.jsonl": "0030736cfd08889897fe2f541f39402516b9b0c2f9f9fcd76e32b5d22d4948fc",
}
SAMPLES_PER_BLOCK = 65536


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def read_requests(path, historical):
    """Retain the original bytes because IDs alone do not identify conditioning or a seed."""
    rows = {}
    seen = set()
    with path.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            name = row["id"]
            require(isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,119}", name)
                    and name.casefold() not in seen, f"Unsafe or duplicate request identifier: {name}")
            seen.add(name.casefold())
            frames = row["duration_frames"]
            prompt = row["prompt_cut_frames"]
            require(type(frames) is int and type(prompt) is int and 0 < prompt < frames - 1,
                    f"Invalid decoder frame budget: {name}")
            require(frames == int(row["total_seconds_budget"] * 24000 / 256),
                    f"Total frame budget disagrees with duration: {name}")
            samples = (frames - prompt - 1) * 256
            is_historical = historical is None or name in historical
            require(type(row["expected_samples"]) is int and
                    row["expected_samples"] == samples + (256 if is_historical else 0),
                    f"Expected length disagrees with decoder: {name}")
            if historical is not None and is_historical:
                require(historical[name]["line"] == line, f"Changed bytes of historical request: {name}")
            context = (row["voice"], row["text"], row["emotion"], row["seed"])
            rows[name] = dict(line=line, request_sha256=hashlib.sha256(line.rstrip(bytes([13,10]))).hexdigest(),
                              samples=samples, context=context, source=(row["voice"], row["sentence"], row["emotion"]))
    return rows


def verify_identity(bundle, receipt_digest, old_output, new_output, new_requests):
    receipt_path = bundle / "bundle_receipt.json"
    old_identity = old_output / "run.json"
    new_identity = new_output / "run.json"
    require(digest(receipt_path) == receipt_digest, "New bundle receipt digest differs from approved digest")
    receipt = json.loads(receipt_path.read_bytes())
    require(receipt.get("pool") == "long", "Wrong pool in new receipt")
    require(receipt["replay_verifier_sha256"] == digest(Path(__file__)), "Replay reader differs from receipt")
    require(digest(old_identity) == OLD_RUN, "Changed historical run identity")
    old, new = (json.loads(path.read_bytes()) for path in (old_identity, new_identity))
    require(new["requests_sha256"] == receipt["files"]["requests.jsonl"] == digest(bundle/"requests.jsonl"),
            "New output does not belong to the approved requests")
    for field in ("sampling", "vocab_sha256", "checkpoint_sha256"):
        require(old[field] == new[field], f"Historical and new outputs differ in {field}")
    require(new["checkpoint_sha256"] == receipt["checkpoint_sha256"] and
            new["vocab_sha256"] == receipt["files"]["vocab.txt"], "Receipt and output model/vocabulary differ")
    require(old["shards"] == 2 and new["shards"] == 6, "Unexpected number of shards in a run identity")
    required = ("emphasis_pool/emphasis_inference.py", "emphasis_pool/emphasis_backbone.py",
                "emphasis_pool_long/generate_pool.py")
    require(set(new["code_sha256"]) == set(required), "New generator source set differs from approved set")
    for key in required:
        if key.startswith("emphasis_pool/"):
            require(new["code_sha256"][key] == old["code_sha256"][key.split("/")[1]],
                    f"Historical shared model/renderer changed: {key}")
        else:
            require(new["code_sha256"][key] == receipt["source_code_sha256"]["experiments/" + key],
                    "New generator code differs from approved receipt")
    # Match the generator's JSON encoding of the prompt-to-digest dictionary.
    prompt_hashes = {}
    for rec in new_requests.values():
        r = json.loads(rec["line"])
        prev = prompt_hashes.setdefault(r["prompt"], r["prompt_sha256"])
        require(prev == r["prompt_sha256"], f"Different hashes assigned to {r['prompt']}")
    prompt_bytes = (json.dumps(prompt_hashes, ensure_ascii=False, sort_keys=True, allow_nan=False) + chr(10)).encode()
    require(new["prompts_sha256"] == hashlib.sha256(prompt_bytes).hexdigest(),
            "Prompts mounted for the new run differ from its issued requests")
    return {"old_run_sha256": OLD_RUN, "new_run_sha256": digest(new_identity),
            "old_requests_sha256": OLD_REQUESTS, "new_requests_sha256": new["requests_sha256"],
            "receipt_sha256": receipt_digest}


def scan_pool(output, requests, shard_count, pinned_journals=None):
    """Check all journal lines, their membership, and every WAV against its own bytes."""
    expected_shards, groups = {}, {}
    for name, request in requests.items():
        group = request["context"]
        expected_shards[name] = groups.setdefault(group, len(groups) % shard_count + 1)
    journal_paths = [output/f"generated_{s}of{shard_count}.jsonl" for s in range(1,shard_count+1)]
    require(set(output.glob("generated_*of*.jsonl")) == set(journal_paths), "Missing or unexpected shard journal")
    records, hashes, sizes = {}, {}, {}
    for shard, path in enumerate(journal_paths, 1):
        content = path.read_bytes()
        hashes[path.name] = hashlib.sha256(content).hexdigest()
        if pinned_journals is not None:
            require(hashes[path.name] == pinned_journals[path.name], f"Changed historical journal {path.name}")
        count = 0
        for line, raw in enumerate(content.splitlines(), 1):
            row = json.loads(raw)
            name = row["id"]
            require(expected_shards.get(name) == shard,
                    f"Unknown or wrong-shard journal ID at {path.name}:{line}: {name}")
            require(name not in records, f"Duplicate journal ID: {name}")
            require(row["request_sha256"] == requests[name]["request_sha256"], f"Request hash mismatch: {name}")
            require(isinstance(row["sha256"], str) and re.fullmatch("[a-f0-9]{64}",row["sha256"]),
                    f"Malformed WAV hash in journal: {name}")
            records[name] = row
            count += 1
        sizes[path.name] = count
    problems = []
    actual_wavs = {f.name for f in output.glob("*.wav")}
    unexpected = sorted(actual_wavs - {name+".wav" for name in requests})
    if unexpected:
        problems.append({"unexpected_wavs":unexpected})
    valid = {}
    total_samples = 0
    for name, request in requests.items():
        path = output/(name+".wav")
        if name not in records:
            problems.append(dict(id=name, problem="no journal row", wav_exists=path.is_file()))
            continue
        row = records[name]
        try:
            require(digest(path) == row["sha256"], "WAV file hash differs from journal")
            with sf.SoundFile(path) as audio:
                require(audio.format == "WAV" and audio.subtype == "FLOAT" and audio.samplerate == 24000
                        and audio.channels == 1, "Expected mono 24 kHz IEEE float WAV")
                require(type(row["samples"]) is int and len(audio) == row["samples"] == request["samples"],
                        f"Sample length: WAV {len(audio)}, journal {row['samples']}, expected {request['samples']}")
                peak, decoded = 0., 0
                for block in audio.blocks(blocksize=SAMPLES_PER_BLOCK, dtype="float32"):
                    require(np.isfinite(block).all(), "Nonfinite waveform")
                    peak = max(peak, float(np.max(np.abs(block))))
                    decoded += len(block)
                require(decoded == request["samples"], f"Decoded {decoded} of {request['samples']} samples")
                require(type(row["peak"]) in (int,float) and peak > 0 and peak == row["peak"],
                        f"Silent clip or peak mismatch: measured {peak}, journal {row['peak']}")
            valid[name] = row
            total_samples += decoded
        except (OSError, RuntimeError, TypeError, ValueError, KeyError) as error:
            problems.append(dict(id=name, problem=str(error)))
    return valid, dict(assigned=len(requests), journal_rows=len(records), verified_wavs=len(valid),
                       verified_samples=total_samples, shard_rows=sizes, journal_sha256=hashes, problems=problems)


def compare_samples(old_path, new_path):
    with sf.SoundFile(old_path) as old, sf.SoundFile(new_path) as new:
        require(len(old) == len(new), "Different sample counts for common ID")
        count, largest, different, different_bits = 0, 0., 0, 0
        for old_block in old.blocks(blocksize=SAMPLES_PER_BLOCK,dtype="float32"):
            new_block = new.read(len(old_block),dtype="float32")
            require(old_block.shape == new_block.shape, "Incomplete replay waveform")
            delta = np.abs(old_block.astype("float64") - new_block)
            largest = max(largest, float(delta.max()))
            different += int(np.count_nonzero(delta))
            different_bits += int(np.count_nonzero(old_block.view(np.uint32) != new_block.view(np.uint32)))
            count += len(old_block)
        require(count == len(old), "Incomplete historical waveform")
        return {"samples":count, "different_samples":different, "max_abs_delta":largest,
                "different_float32_bit_patterns":different_bits}


def compare_common(historical, old_output, new_output, old_valid, new_valid):
    details = []
    for name in historical:
        old = old_valid.get(name)
        new = new_valid.get(name)
        if old is None or new is None:
            details.append(dict(id=name, status="unverified", historical_verified=old is not None,
                                new_verified=new is not None))
        elif old["sha256"] == new["sha256"]:
            details.append(dict(id=name, status="equal_file", samples=old["samples"], max_abs_delta=0.,
                                different_samples=0, different_float32_bit_patterns=0))
        else:
            delta = compare_samples(old_output/(name+".wav"), new_output/(name+".wav"))
            status = "equal_samples" if delta["different_samples"] == 0 else "different_samples"
            details.append(dict(id=name,status=status,**delta))
    read = [r for r in details if r["status"]!="unverified"]
    result = dict(assigned=len(details), compared=len(read), status_counts=dict(Counter(r["status"] for r in details)),
                  samples_compared=sum(r["samples"] for r in read), different_samples=sum(r["different_samples"] for r in read),
                  different_float32_bit_patterns=sum(r["different_float32_bit_patterns"] for r in read),
                  max_abs_delta=max((r["max_abs_delta"] for r in read), default=None), by_id=details)
    return result


def compare(args):
    bundle = args.bundle.resolve(strict=True)
    require(digest(args.old_requests) == OLD_REQUESTS, "Historical requests do not match released file")
    require(digest(bundle/"bundle_receipt.json") == args.receipt_sha256, "Receipt differs from approved hash")
    old_requests = read_requests(args.old_requests, None)
    new_requests = read_requests(bundle/"requests.jsonl", old_requests)
    require(len(old_requests)==1440 and len(new_requests)==17280 and old_requests.keys() <= new_requests.keys(),
            "Expected 1,440 unchanged assignments inside 17,280")
    provenance = verify_identity(bundle,args.receipt_sha256,args.old_output,args.new_output,new_requests)
    old_valid, old_scan = scan_pool(args.old_output,old_requests,2,OLD_JOURNALS)
    new_valid, new_scan = scan_pool(args.new_output,new_requests,6)
    result = compare_common(old_requests,args.old_output,args.new_output,old_valid,new_valid)
    complete = not old_scan["problems"] and not new_scan["problems"] and result["compared"] == 1440
    # Compare numerical float32 samples; report any signed-zero bit differences separately.
    passed = complete and result["different_samples"] == 0
    for output, scan in ((args.old_output,old_scan),(args.new_output,new_scan)):
        for name, h in scan["journal_sha256"].items():
            require(digest(output/name) == h, f"Journal changed during replay: {name}")
    return dict(passed=passed, provenance=provenance, historical=old_scan, new=new_scan, replay=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old-requests","old-output","bundle","new-output","report"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--receipt-sha256",required=True)
    args = parser.parse_args()
    dest = args.report.resolve()
    for path in (args.old_requests.parent,args.old_output,args.bundle,args.new_output):
        require(not dest.is_relative_to(path.resolve()),"Write the report outside the input folders")
    require(not dest.exists(), "Use a fresh output report")
    started = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    try:
        report = compare(args)
    except (ValueError,TypeError,KeyError,OSError,RuntimeError) as exc:
        report = {"passed":False,"error":str(exc)}
    report["execution"] = {"started_utc": started, "elapsed_seconds": time.perf_counter()-start,
                           "device":"cpu", "reader_sha256":digest(Path(__file__)),
                           "approved_receipt_sha256":args.receipt_sha256,
                           "expected_old":1440, "expected_new":17280, "expected_repeats":1440,
                           "numpy_version":np.__version__, "soundfile_version":sf.__version__}
    with dest.open("x", encoding="utf-8", newline=chr(10)) as out:
        json.dump(report,out,allow_nan=False,indent=2)
        out.write(chr(10))
    print(json.dumps({k:v for k,v in report.items() if k in ("passed","error")},allow_nan=False))
    return 0 if report["passed"] else 1


if __name__=="__main__":
    sys.exit(main())
