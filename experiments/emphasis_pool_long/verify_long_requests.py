"""Derived from experiments/emphasis_pool/generate_pool.py at 8078e42265905cc7b93ee751e7d0bdb100b35bd7 (SHA-256 c8f2ae89303c14c45cd993f0643bbf402f9981a8108bc06cc7bfab9d4688c640). Independently checks the six-voice request design and exact historical overlap on CPU."""
import argparse
import ast
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import re
import struct


VOICES = (11, 13, 15, 16, 18, 20)
EMOTIONS = ("neutral", "angry", "happy", "sad", "surprise")
OFFSETS = (85, 86, 87, 88)
HOP = 256
SAMPLE_RATE = 24000
HISTORICAL = "49e780a4bf6489fd61c7524a4bfb1c6c7ed03fa50c06fe6f6c953706446a834f"
VOCABULARY = "b384a9fc78f6db153dd200d63a23789338c8881d9e6bbff75d331599a7972449"
CHECKPOINT = "685f017cb526964692cbbf57d69cc1291bdda5f67305eaee3b59460192a78cef"
TEXT_PLAN = "48436a69cc77458f1a88235e928fbb71ad17c995b398043e23b7763db4881f6d"
HELD_PANEL = "195c5cb41374f142ff1e6242d75bca9b14054e5c9ff0e515643453682b5f49ba"
HEX = re.compile("[0-9a-f]{64}")
ROSTER_FILES = {"wide_text_plan.csv", "targets.csv", "context_sources.csv", "transcript_deviations.csv"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def decode_object(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result), "Repeated JSON field")
    return result


def load_requests(path, historical):
    original = historical.read_bytes()
    require(digest(original) == HISTORICAL, "Historical pool digest differs")
    data = path.read_bytes()
    require(data.startswith(original) and original.endswith(bytes([10])),
            "The original 1,440 complete lines must be the byte-identical prefix")
    require(bytes([13]) not in data and data.endswith(bytes([10])), "Unexpected request line endings")
    rows = [json.loads(line, object_pairs_hook=decode_object) for line in data.splitlines()]
    require(len(rows) == 17280, "Expected 17,280 requests")
    return rows


def signature(text):
    # Match the word roster's lexical definition across typography and punctuation.
    normalized = []
    for token in text.split():
        word = "".join(c for c in token.casefold().replace("’", "'") if c.isalnum() or c in "'-").strip("-'")
        if word:
            normalized.append(word)
    return tuple(normalized)


def source_name(voice, emotion, split, number):
    number += 350 * EMOTIONS.index(emotion)
    return f"{voice:04}/{emotion.capitalize()}/{split}/{voice:04}_{number:06}.wav"


def expected_contexts(plan, panel, contexts, deviations):
    active = [r for r in plan if r["split"] in ("fit", "monitor")]
    held = {signature(r["text"]) for r in plan if r["split"] not in ("fit", "monitor")}
    panel_texts = {signature(r["text"]) for r in panel}
    require(Counter(r["split"] for r in active) == {"fit": 60, "monitor": 12}
            and len(held) == 16 and len(panel_texts) == 6, "Wrong fixed sentence rosters")
    require(not (held | panel_texts).intersection(signature(r["text"]) for r in active),
            "An excluded sentence is present")
    plan_by_sentence = {int(r["sentence"]): (i, r) for i, r in enumerate(active)}
    require(len(plan_by_sentence) == 72, "Duplicate planned sentence")
    require(len(contexts) == 2160, "Wrong number of context sources")
    changed = [r for r in contexts if r["transcript_status"] != "exact"]
    require(changed == deviations and Counter(r["transcript_status"] for r in changed)
            == {"case_only": 30, "words": 13}, "The 43 transcript deviations do not match the context sources")
    sources = {}
    prompts, vectors = {}, {}
    for c in contexts:
        v, sentence, emotion = int(c["speaker"]), int(c["sentence"]), c["emotion"]
        key = v, sentence, emotion
        require(key not in sources and v in VOICES and emotion in EMOTIONS, f"Invalid context {key}")
        i, planned = plan_by_sentence[sentence]
        require(int(c["position"]) == i and c["slot"] == planned["slot"] and c["split"] == planned["split"]
                and c["text"] == planned["text"], f"Wrong sentence assignment in context {key}")
        text, reference = c["text"], c["reference_text"]
        status = "exact" if text == reference else "case_only" if text.casefold() == reference.casefold() else "words"
        require(status == c["transcript_status"], f"Wrong transcript difference class in context {key}")
        require(c["prompt"] == source_name(v, "neutral", "test", 21 + i % 30)
                and c["emotion_reference"] == source_name(v, emotion, "test", 21 + (i + 10) % 30)
                and c["duration_reference"] == source_name(v, emotion, "train", sentence + 1),
                f"Wrong prompt, vector source or duration donor in context {key}")
        for field in ("prompt_sha256", "reference_sha256", "vector_source_sha256", "vector_sha256",
                      "input_vector_float32_sha256"):
            require(HEX.fullmatch(c[field]), f"Invalid source digest {field} in context {key}")
        pn, pr = int(c["prompt_trimmed_padded_samples"]), int(c["prompt_source_rate"])
        tn, tr = int(c["target_trimmed_samples"]), int(c["target_source_rate"])
        require(min(pn, pr, tn, tr) > 0, f"Invalid source lengths in context {key}")
        psec, tsec = pn / pr, tn / tr
        frames = int((psec + tsec) * SAMPLE_RATE / HOP)
        cut = ((pn * SAMPLE_RATE + pr - 1) // pr) // HOP
        decoder_samples = (frames - cut - 1) * HOP
        require(0 < decoder_samples and frames < 4096 and
                (frames, cut, decoder_samples) == tuple(int(c[f]) for f in ("duration_frames", "prompt_cut_frames", "decoder_samples")),
                f"Incorrect decoder geometry in context {key}")
        prompt_identity = (c["prompt_text"], c["prompt_sha256"], pn, pr)
        vector_identity = (c["vector_source_sha256"], c["vector_sha256"], c["input_vector_float32_sha256"])
        require(prompts.setdefault(c["prompt"], prompt_identity) == prompt_identity and
                vectors.setdefault(c["emotion_reference"], vector_identity) == vector_identity,
                f"One source has conflicting conditioning in context {key}")
        sources[key] = (planned, i, c, psec, tsec, frames, cut, decoder_samples)
    require(len(sources) == 2160 and len(prompts) == 180 and len(vectors) == 900, "Incomplete unique sources")
    return sources


def verify_row(row, sources):
    key = row["voice"], row["sentence"], row["emotion"]
    planned, position, source, prompt_seconds, target_seconds, frames, cut, decoder = sources[key]
    voice, sentence, emotion = key
    role, offset = row["role"], row["seed_offset"]
    require(type(voice) is int and type(sentence) is int and type(offset) is int and offset in OFFSETS
            and role in ("a", "b"), f"Invalid request coordinates at {key}")
    is_original = voice in (11, 13) and offset == 85
    group = f"{planned['split']}_sentence{sentence}_voice{voice}_{emotion}"
    if not is_original:
        group += f"_d{offset}"
    expected_id = group + "_" + role
    target = planned["word_" + role]
    start, end = int(planned["start_" + role]), int(planned["end_" + role])
    expected = dict(id=expected_id, pair_id=group, split=planned["split"], slot=int(planned["slot"]),
                    text=planned["text"], word_class=planned["class_" + role], target_word=target,
                    word_index=int(planned["index_" + role]), sentence_third=int(planned["third_" + role]),
                    emphasis_span=[start, end], seed=offset * 1000 + VOICES.index(voice) * 100 + position,
                    vector=source["vector_sha256"] + ".npy", ctrl=[3, 3, 3], marker_guidance=128,
                    duration_frames=frames, prompt_cut_frames=cut, expected_samples=decoder + HOP * is_original,
                    total_seconds_budget=prompt_seconds + target_seconds, prompt_seconds=prompt_seconds,
                    target_seconds=target_seconds)
    for name in ("prompt", "prompt_text", "prompt_sha256", "emotion_reference", "duration_reference",
                 "vector_sha256", "input_vector_float32_sha256"):
        expected[name] = source[name]
    for name, value in expected.items():
        require(row[name] == value, f"{expected_id}: wrong {name}")
    require(planned["text"][start:end].casefold().replace("’", "'") == target,
            f"Target does not cover its registered word in {expected_id}")
    return (*key, offset), decoder


def validate_grid(rows, sources):
    coordinates, seen_ids = set(), set()
    shards = [[] for _ in range(6)]
    shard_of_draw = {}
    decoder_sizes = {}
    for row in rows:
        key, decoder = verify_row(row, sources)
        assignment = (*key, row["role"])
        require(row["id"] not in seen_ids and assignment not in coordinates, f"Duplicate request {row['id']}")
        seen_ids.add(row["id"])
        coordinates.add(assignment)
        if key not in shard_of_draw:
            shard_of_draw[key] = len(shard_of_draw) % 6
        shards[shard_of_draw[key]].append(row)
        decoder_sizes[row["id"]] = decoder
    expected = {(*c, offset, role) for c in sources for offset, role in product(OFFSETS, ("a", "b"))}
    require(coordinates == expected, "Missing or extra request in the full Cartesian grid")
    counts = {}
    for number, shard in enumerate(shards, 1):
        split = Counter(r["split"] for r in shard)
        require(len(shard) == 2880 and split == {"fit": 2400, "monitor": 480}, f"Wrong size or split of shard {number}")
        result = dict(clips=len(shard), pairs=len({r["pair_id"] for r in shard}),
                      estimated_pcm_bytes=4 * sum(decoder_sizes[r["id"]] for r in shard),
                      assigned_ids_sha256=digest(bytes([10]).join(r["id"].encode() for r in shard)))
        for key, label in (("split","split"), ("voice","voice"), ("emotion","emotion"), ("text","sentence"),
                           ("target_word","target_word"), ("word_class","word_class"), ("role","role")):
            result["by_" + label] = dict(Counter(str(r[key]) for r in shard))
        counts[f"{number}/6"] = result
    return counts


def verify_vectors(bundle, rows, expected_files):
    vector_sources = {}
    for r in rows:
        old = vector_sources.setdefault(r["vector_sha256"], r["input_vector_float32_sha256"])
        require(old == r["input_vector_float32_sha256"], f"Inconsistent vector payload hash in {r['id']}")
    require(len(vector_sources) == 900, "Expected 900 distinct input vectors")
    actual_names = {p.name for p in (bundle / "vectors").iterdir()}
    require(actual_names == {key + ".npy" for key in vector_sources}, "Vector directory differs from used vectors")
    files = {"requests.jsonl": digest((bundle / "requests.jsonl").read_bytes()),
             "vocab.txt": digest((bundle / "vocab.txt").read_bytes())}
    require(files["vocab.txt"] == VOCABULARY, "Vocabulary differs from the original")
    for sha, payload_sha in vector_sources.items():
        name = "vectors/" + sha + ".npy"
        blob = (bundle / name).read_bytes()
        require(digest(blob) == sha and blob[:8] == bytes([147]) + b"NUMPY" + bytes([1, 0]),
                f"Invalid vector or NPY prefix: {name}")
        header_end = 10 + int.from_bytes(blob[8:10], "little")
        header = ast.literal_eval(blob[10:header_end].decode("ascii").strip())
        samples = blob[header_end:]
        require(header == {"descr":"<f4", "fortran_order":False, "shape":(1024,)}
                and len(samples) == 4096 and digest(samples) == payload_sha
                and all(math.isfinite(x) for x in struct.unpack("<1024f", samples)),
                f"Invalid vector payload: {name}")
        files[name] = sha
    require(files == expected_files, "The receipt does not match the full payload file inventory")


def validate(bundle, historical):
    receipt = json.loads((bundle / "bundle_receipt.json").read_bytes(), object_pairs_hook=decode_object)
    require(receipt["pool"] == "long" and receipt["checkpoint_sha256"] == CHECKPOINT, "Wrong pool or model")
    require(receipt["request_verifier_sha256"] == digest(Path(__file__).read_bytes()), "Verifier hash changed")
    repository = Path(__file__).resolve().parents[2]
    program_paths = ("cluster/emphasis_pool.sh", "experiments/emphasis_pool_long/generate_pool.py",
                     "experiments/emphasis_pool_long/verify_long_requests.py",
                     "experiments/emphasis_pool_long/compare_pool_replay.py",
                     "experiments/emphasis_pool/emphasis_inference.py", "experiments/emphasis_pool/emphasis_backbone.py")
    for relative in program_paths:
        require(digest((repository / relative).read_bytes()) == receipt["source_code_sha256"][relative],
                f"Checkout differs from the verified release: {relative}")
    require(receipt["replay_verifier_sha256"] == receipt["source_code_sha256"][program_paths[3]],
            "Replay verifier digest differs from its source record")
    verification = bundle.parent / "verification"
    roster_hashes = {name:digest((verification / name).read_bytes()) for name in ROSTER_FILES}
    require(roster_hashes == receipt["verification_files"] and roster_hashes["wide_text_plan.csv"] == TEXT_PLAN
            and roster_hashes["targets.csv"] == HELD_PANEL, "Rosters differ from the approved sources")
    sources = expected_contexts(*(read_table(verification / name) for name in
                                  ("wide_text_plan.csv", "targets.csv", "context_sources.csv", "transcript_deviations.csv")))
    rows = load_requests(bundle / "requests.jsonl", historical)
    counts = validate_grid(rows, sources)
    for key, count in counts.items():
        require(all(receipt["shards"][key][k] == v for k,v in count.items()), f"Receipt disagrees on shard {key}")
    require(set(counts) == set(receipt["shards"]), "Unexpected shard receipt")
    verify_vectors(bundle, rows, receipt["files"])
    return dict(clips=len(rows), historic_identical=1440, contexts=len(sources), draws=8640,
                fit_clips=14400, monitor_clips=2880, fit_slots=28800, monitor_slots=5760,
                transcript_deviations=43, non_case_transcript_deviations=13,
                shard_clips={k:v["clips"] for k,v in counts.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--old-requests", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = validate(args.bundle, args.old_requests)
    except (OSError, ValueError, KeyError, TypeError, IndexError, SyntaxError) as err:
        parser.exit(1, f"Pool request check failed: {err}{chr(10)}")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
