"""Evaluate the marked word against the real-speech upper bounds on paired requests."""
from collections import Counter
import itertools
import math

from admission_paths import SCORING, STEP3
from grid_requests import INPUT_PIN, PARENT, selected
import score_pool as op

MEASURES = ("sm_relative_st", "level_over_rest_db", "lexical_duration_ratio")
VOICES = (11, 13, 15, 16, 18, 20)
BOUNDS_SHA = "45d996b6eeb535c77990634a2f3a07e49517a4dc6e05b6484e144aada18f29d9"
NORMS_SHA = "d83ffa791aef560e7c37267fd596c718fa108249af7a240b1508abb1c05dc9b6"
NORMS_ASSET = "real_duration_reference/lexical_norms.csv"


def reference_tables():
    folder = STEP3 / "word_range"
    bounds_file = folder / "variants/three_upper/deployment_bounds.csv"
    norms_file = folder / "lexical_norms.csv"
    op.need(op.sha(bounds_file) == BOUNDS_SHA and op.sha(norms_file) == NORMS_SHA,
            "The registered thresholds or the real duration norms differ")
    bounds = {r["emotion"]: {m: float(r[m]) for m in MEASURES} for r in op.rows(bounds_file)}
    op.need(set(bounds) == set(op.EMOTIONS), "Incomplete emotion bounds")
    norms = {(int(r["voice"]), r["target_word"]): float(r["median_relative_duration"])
             for r in op.rows(norms_file)}
    op.need(all(math.isfinite(x) and x > 0 for x in norms.values()), "Invalid real duration norm")
    return bounds, norms


def issued_words(checkpoint):
    packet = SCORING / "export_inputs"
    op.need(op.sha(packet / "receipt.json") == INPUT_PIN and
            op.sha(packet / "requests.jsonl") == op.read(packet / "receipt.json")["requests_sha256"],
            "Unauthenticated source requests")
    strength = 128 if checkpoint == PARENT else 0
    data = {}
    for r in selected(list(op.lines(packet / "requests.jsonl")), [61], checkpoint):
        if r["role"] == "unmarked" or r["marker_guidance"] != strength:
            continue
        key = (r["speaker"], r["slot"], r["emotion"], r["role"])
        op.need(key not in data and r["word_index"] == r[r["role"] + "_position"],
                "Duplicated cell or unexpected marked word")
        start, end = r["emphasis_span"]
        target = r["text"][start:end].casefold().replace("’", "'")
        op.need(bool(target) and all(ch.isalnum() or ch in "'-" for ch in target),
                "Invalid issued word form")
        data[key] = (r, target)
    expected = set(itertools.product(VOICES, sorted({k[1] for k in data}),
                                     op.EMOTIONS, ("usual", "alternate")))
    op.need(len(expected) == 360 and data.keys() == expected, "Incomplete assigned word grid")
    return data


def scientific_value(raw):
    if raw is None:
        return None
    op.need(isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw),
            "Malformed numeric word score; an unavailable measurement must be null")
    return raw


def classify(score, limits, lexical_norm):
    values = {name: scientific_value(score[name]) for name in MEASURES}
    rel = scientific_value(score["relative_duration"])
    supplied = values["lexical_duration_ratio"]
    if rel is not None:
        op.need(rel > 0, "Invalid relative word duration")
    expected = rel / lexical_norm if rel is not None and lexical_norm is not None else None
    op.need(supplied == expected, "Word duration disagrees with the pinned real-word norm")
    missing = [k for k in MEASURES if values[k] is None]
    above = [k for k in MEASURES if values[k] is not None and values[k] > limits[k]]
    return dict(missing=missing, above=above, missing_norm=lexical_norm is None)


def join(panel, issued, scores, bounds, norms):
    op.need(len(scores) == len(issued) == 360 and
            set(scores) == {r["id"] for r, word in issued.values()},
            "Returned IDs differ from the 360 assigned marked clips")
    data = {}
    for key, (r, word) in issued.items():
        voice, slot, emotion, role = key
        i = r["id"]
        x = panel[voice, slot, emotion, 61, role, int(r["marker_guidance"])]
        raw = scores[i]
        res = raw["result"]
        op.need(x["id"] == raw["id"] == res["id"] == i and
                x["audio_sha256"] == raw["audio_sha256"] == res["audio_sha256"] and
                x["text"] == raw["text"] == res["text"] == r["text"] and
                int(r["word_index"]) == int(raw["word_index"]) == int(res["word_index"]) and
                res["target_word"] == word and int(res["voice"]) == voice and
                int(res["sentence"]) == int(r["sentence"]) and res["emotion"] == emotion,
                "Words or audio do not belong to the issued target: " + i)
        data[key] = dict(id=i, target=word, cell_input=x["shared_input_sha256"],
                         **classify(res, bounds[emotion], norms.get((voice, word))))
    return data


def count(rows):
    n = len(rows)
    above = sum(bool(r["above"]) for r in rows)
    missing = sum(bool(r["missing"]) for r in rows)
    both = sum(bool(r["above"] and r["missing"]) for r in rows)
    outside = above + missing - both
    return dict(assigned=n, within=n-outside, confirmed_above=above, missing=missing,
                above_and_missing=both, missing_without_known_excess=missing-both,
                missing_lexical_norm=sum(r["missing_norm"] for r in rows),
                outside=outside, outside_share=outside/n, confirmed_above_share=above/n,
                missing_by_measure=dict(Counter(m for r in rows for m in r["missing"])),
                above_by_measure=dict(Counter(m for r in rows for m in r["above"])))


def compare(parent, state):
    op.need(parent.keys() == state.keys() and len(state) == 360, "Different assigned cells")
    for k in parent:
        op.need(parent[k]["cell_input"] == state[k]["cell_input"] and
                parent[k]["target"] == state[k]["target"], "Changed request across models")
    def summarize(table):
        return dict(total=count(list(table.values())),
                    by_emotion={e: count([v for k,v in table.items() if k[2] == e]) for e in op.EMOTIONS},
                    by_role={r: count([v for k,v in table.items() if k[3] == r])
                             for r in ("usual", "alternate")},
                    exceptions=[dict(voice=k[0], slot=k[1], emotion=k[2], role=k[3], **v)
                                for k,v in sorted(table.items()) if v["above"] or v["missing"]])
    p, s = summarize(parent), summarize(state)
    return dict(passed=s["total"]["outside"] <= p["total"]["outside"],
                confirmed_above_only_passed=s["total"]["confirmed_above"] <= p["total"]["confirmed_above"],
                rule="any value above its emotion bound OR any missing required value, divided by all assigned marked clips",
                draw_offset=61, parent_marker_guidance=128, state_marker_guidance=0,
                bounds_sha256=BOUNDS_SHA, duration_norms_sha256=NORMS_SHA, parent=p, state=s)


def authenticated_words(source, scored, wide, parity, decision, seal, panel, bounds, norms):
    from local_parity import authorize_folder
    from compare_remote_parity import remote_rows
    part = scored / "shard_1of1"
    op.need({p.name for p in scored.glob("shard_*of*")} == {part.name}, "Expected one word shard")
    release = authorize_folder("words", wide/"words", parity, decision, scored, "export")
    rows, implementation, replay, completions = remote_rows(scored, "words", pool="export")
    meta = op.read(part/"identity.json")
    completed = op.read(source/"render/completed.json")
    op.need(meta["export"] == completed and meta["generated_requests_sha256"] == seal["request_sha256"]
            and meta["asset_sha256"][NORMS_ASSET] == NORMS_SHA and meta["assigned"] == 360 and
            implementation == release["implementation"] and replay == release["replay_sha256"],
            "Wrong word-measure instrument, lexical norms, grid or rendered state")
    data = join(panel, issued_words(seal["checkpoint_sha256"]), rows, bounds, norms)
    return data, dict(completions=completions, identity_sha256=op.sha(part/"identity.json"),
                      release=release, render_completion_sha256=op.sha(source/"render/completed.json"))

