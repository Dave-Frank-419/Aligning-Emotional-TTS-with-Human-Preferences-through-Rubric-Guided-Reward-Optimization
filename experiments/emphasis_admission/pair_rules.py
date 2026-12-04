"""Evaluate the fixed word, word-error and emotion rules on every cross-draw slot."""
from collections import defaultdict
from itertools import product

SEEDS = {85,86,87,88}
SHARED = ("text","split","prompt_sha256","vector_sha256","duration_frames","prompt_cut_frames","samples")
CONDITIONS = ("both_marked_words","zero_word_errors","both_emotions")


def slot_records(requests, verdicts):
    contexts=defaultdict(lambda:{"a":{},"b":{}})
    ids=set()
    for r in requests:
        key=(int(r["voice"]),int(r["sentence"]),r["emotion"])
        role=r["role"]
        seed=int(r["seed_offset"])
        if r["id"] in ids or seed in contexts[key][role]:
            raise ValueError("Duplicate recording or draw")
        contexts[key][role][seed]=r
        ids.add(r["id"])
    if not set(verdicts)<=ids:
        raise ValueError("Foreign verdict")
    for key,sides in contexts.items():
        if any(set(g)!=SEEDS for g in sides.values()):
            raise ValueError("Incomplete assigned draws or marker placements")
        for (i,a),(j,b) in product(sorted(sides["a"].items()),sorted(sides["b"].items())):
            if a["word_index"]==b["word_index"] or any(a[c]!=b[c] for c in SHARED):
                raise ValueError("Incompatible opposite-marker slot: "+a["id"]+" / "+b["id"])
            guard=[verdicts.get(r["id"],{}) for r in (a,b)]
            flags=dict(both_marked_words=all(str(g.get("marked_unique_top",""))=="1" for g in guard),
                       zero_word_errors=all(str(g.get("errors",""))=="0" for g in guard),
                       both_emotions=all(g.get("wavlm_named")==g.get("audiojev_named")==key[2] for g in guard))
            yield dict(voice=key[0],sentence=key[1],emotion=key[2],first=a["id"],second=b["id"],
                       first_draw=i,second_draw=j,split=a["split"],**flags,
                       passed_before_real_range=all(flags.values()),
                       first_failed=next((k for k in CONDITIONS if not flags[k]),"none"))


def directed_uses(slot):
    return ((slot["first"],slot["second"]),(slot["second"],slot["first"]))
