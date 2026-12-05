"""Measure registered marked words and return numeric evidence for one model."""
import argparse
import itertools
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pool_scores as scores
from grid_requests import PARENT
from pack_return import RENDER_DOCS, STAGES, package

def marked_requests(rows, checkpoint):
    from word_acoustics import word_spans
    guidance = 128 if checkpoint == PARENT else 0
    chosen, cells = [], set()
    for row in rows:
        role = row["role"]
        if row["seed_offset"] != 61 or role not in ("usual", "alternate") or row["marker_guidance"] != guidance:
            continue
        key = (row["voice"], row["slot"], row["emotion"], role)
        index = row["word_index"]
        words = word_spans(row["text"])
        scores.require(key not in cells and row["speaker"] == row["voice"] and
                       row["usual_position"] != row["alternate_position"] and
                       index == row[role + "_position"] and 0 <= index < len(words), "Ambiguous marked word")
        start, end, word = words[index]
        scores.require(row["emphasis_span"] == [start, end] and not row["second_emphasis_span"], "Wrong character span")
        chosen.append(dict(row, target_word=word, char_start=start, char_end=end))
        cells.add(key)
    voices = {key[0] for key in cells}
    slots = {key[1] for key in cells}
    emotions = ("neutral", "happy", "sad", "angry", "surprise")
    scores.require(len(voices) == len(slots) == 6 and
                   cells == set(itertools.product(voices, slots, emotions, ("usual", "alternate"))) and
                   len({r["id"] for r in chosen}) == 360, "Incomplete first-draw marked grid")
    return chosen

def score_root(conf):
    draws = "_".join(map(str, conf["draws"]))
    return Path(conf["release_dir"]) / "scores/export" / conf["state"]["checkpoint_sha256"][:16] / ("draws_" + draws)

def measure(config):
    conf = scores.read(config)
    wide, records, base, factory = scores.preflight(SimpleNamespace(config=config, stage="words", pool="wide", shard=1, shards=1))
    scores.require(len(records) == 1440, "Incomplete calibration pool")
    scores.assert_wide_instrument(wide.parent, "words", base["implementation"], base["replay_sha256"])
    grid, proof = scores.export_roster(conf)
    chosen = marked_requests(grid, conf["state"]["checkpoint_sha256"])
    issued_hash = scores.sha(Path(conf["export_inputs"]) / "requests.jsonl")
    metadata = dict(base, pool="export", assigned=len(chosen), export=proof, generated_requests_sha256=issued_hash,
                    selection="marked_first_draw", selection_code_sha256=scores.sha(Path(__file__)))
    folder = score_root(conf) / "words/shard_1of1"
    folder.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (folder / "writer.lock").open("ab") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        count = scores.score_records(folder, chosen, metadata, factory)
    print(f"{count} of {len(chosen)} marked recordings measured", flush=True)

def stage_files(folder, stage, planned, proof, replay, issued):
    chunks = sorted((folder / stage).glob("shard_*of*"))
    scores.require(len(chunks) == 1 and chunks[0].name == "shard_1of1", "Expected one complete export shard for " + stage)
    shard = chunks[0]
    meta = scores.read(shard / "identity.json")
    done = scores.read(shard / "complete.json")
    identity = scores.sha(shard / "identity.json")
    scores.require(meta["pool"] == "export" and meta["instrument"] == stage and meta["export"] == proof and
                   meta["generated_requests_sha256"] == issued and meta["replay_sha256"] == replay and
                   meta["shards"] == meta["shard"] == 1 and done["identity"] == identity and
                   done["assigned"] == done["measured"] == meta["assigned"] == len(planned), "Foreign or incomplete scores")
    segments = sorted(shard.glob("part_*.jsonl"))
    scores.require(done["segments"] == {p.name: scores.sha(p) for p in segments}, "Modified score segments")
    saved = scores.restore(shard, {r["id"]: r["audio_sha256"] for r in planned}, identity)
    scores.require(len(saved) == len(planned) and all(saved[r["id"]]["text"] == r["text"] and
                   saved[r["id"]]["word_index"] == r["word_index"] for r in planned), "Wrong words or recordings")
    if stage == "words":
        for r in planned:
            measured = saved[r["id"]]["result"]
            scores.require(all(measured[k] == r[k] for k in ("id", "audio_sha256", "target_word", "word_index", "voice", "emotion")),
                           "Wrong marked word in measurement")
    files = [shard / "identity.json", shard / "complete.json", *segments]
    scores.require(all(p.is_file() and not p.is_symlink() for p in files), "Expected regular score files")
    return files

def pack(config):
    conf = scores.read(config)
    stamp = conf["state"]["checkpoint_sha256"]
    grid, proof = scores.export_roster(conf)
    chosen = marked_requests(grid, stamp)
    replay = scores.sha(scores.open_replay(conf))
    issued = scores.sha(Path(conf["export_inputs"]) / "requests.jsonl")
    root = score_root(conf)
    prefix = "export_returns/" + stamp + "/"
    files = {}
    stages = ("words",) if stamp == PARENT else STAGES
    for stage in stages:
        for path in stage_files(root, stage, chosen if stage == "words" else grid, proof, replay, issued):
            files[prefix + "scores/" + path.relative_to(root).as_posix()] = path
    render = Path(conf["export_output"])
    scores.require(proof["sample_table_sha256"] == scores.sha(render / "samples_sha256.json"), "Changed sample table")
    for name in RENDER_DOCS:
        files[prefix + "render/" + name] = render / name
    out = Path(conf["release_dir"]) / "numeric_exports" / stamp / root.name / "marked_words_and_render.tar.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    registration = out.parent / "registration.json"
    scores.publish(registration, conf["state"])
    files[prefix + "render/registration.json"] = registration
    package(files, out)
    print(json.dumps({"path": str(out), "sha256": scores.sha(out), "bytes": out.stat().st_size,
                      "word_rows": len(chosen), "instruments": list(stages)}))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    scores.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "-1" and os.environ.get("HF_HUB_OFFLINE") == "1"
                   and os.environ.get("TRANSFORMERS_OFFLINE") == "1", "Offline CPU runtime required")
    (pack if args.pack else measure)(args.config)
