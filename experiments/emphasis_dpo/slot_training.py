# Derived from slot_training.py, SHA-256 31a9f8e1c15b55d819734ff5a452ce5c6454aa267f078dc68342621a007bd189. The numerical operations are unchanged.
"""Sample matched word-marker slots and measure the same held pair under each mask."""
from collections import defaultdict
import hashlib
import torch

EMOTIONS = ("neutral", "angry", "happy", "sad", "surprise")
TIMES = (.02, .05, .1)


def paired_slots(records):
    """Validate both directed rows, including the actual conditioning that reaches F5."""
    grouped = defaultdict(dict)
    for i, record in enumerate(records):
        slot, role = record["slot_id"], record["role"]
        if not slot or role not in ("usual", "alternate") or role in grouped[slot] or record["kind"] != "opposite":
            raise ValueError(f"Unpaired, duplicate or unregistered use of slot {slot!r}")
        if record["pair_id"] != f"{slot}|{role}":
            raise ValueError("Slot key does not identify this use")
        grouped[slot][role] = i
    partners = {}
    ordinary = [[] for _ in EMOTIONS]
    for slot, uses in sorted(grouped.items()):
        if set(uses) != {"usual", "alternate"}:
            raise ValueError("Missing opposite use of " + slot)
        i, j = uses["usual"], uses["alternate"]
        a, b = records[i], records[j]
        if (a["group"] != b["group"] or not 0 <= a["group"] < len(EMOTIONS) or
                a["split"] != b["split"] or a["pf"] != b["pf"] or a["text"] != b["text"] or
                a["winner_sha256"] != b["loser_sha256"] or a["loser_sha256"] != b["winner_sha256"] or
                not torch.equal(a["emo"], b["emo"]) or not torch.equal(a["ctrl"], b["ctrl"]) or
                not torch.equal(a["w"], b["l"]) or not torch.equal(a["l"], b["w"])):
            raise ValueError("Slot audio or common conditioning differs: " + slot)
        masks = a["marker_mask"], b["marker_mask"]
        if any(m.ndim != 2 or m.shape[1] != 2 or not m[:,0].any() or m[:,1].any() for m in masks):
            raise ValueError("Both slot uses require a word emphasis")
        if masks[0].shape != masks[1].shape or (masks[0][:,0].bool() & masks[1][:,0].bool()).any():
            raise ValueError("The two word masks overlap: " + slot)
        ordinary[a["group"]].append(i)
        partners[i], partners[j] = j, i
    return ordinary, partners


def take_slots(groups, order, quota, rng):
    """Keep the saved within-emotion queues; a slot occurs at most once in the same update."""
    chosen = []
    for group, candidates in enumerate(groups):
        if len(candidates) < quota:
            raise ValueError("Not enough distinct slots for the requested per-emotion quota")
        queue = order[group]
        if len(queue) < quota:
            fresh = list(candidates)
            rng.shuffle(fresh)
            left = set(queue)
            needed = quota - len(queue)
            extend = [i for i in fresh if i not in left][:needed]
            selected = set(extend)
            queue.extend(extend + [i for i in fresh if i not in selected])
        chosen.extend(queue[:quota])
        del queue[:quota]
    return chosen


# Derived from marker_exposure.py, SHA-256 aaa9445d1c9cdf4015cc56f3241b6410074415c19e2264513a689381ab57e411. Portable recording keys use forward slashes.
def categories(paths):
    result=[]
    for p in paths:
        parts=str(p).split("/")
        if len(parts)<4 or parts[-2]!="train" or parts[-3].lower() not in EMOTIONS:
            raise ValueError(f"Unknown training target category: {p}")
        result.append(parts[-3].lower())
    return result

def labelled_pools(data, allowed):
    emotions = categories(data.ids)
    labelled = sorted(set(data.labeled_indices) & set(allowed))
    pools = [[i for i in labelled if emotions[i] == e] for e in EMOTIONS]
    if not all(pools):
        raise ValueError("All five emotions need explicitly labelled eligible replay recordings")
    return pools


def real_draws(allowed, pools, size, rng):
    if size < 2 or size % 2:
        raise ValueError("The replay needs an even number of real recordings per update")
    # Half from the ordinary eligible population (including labels), half from the five equiprobable label pools.
    draws = [(i, False) for i in rng.sample(allowed, size // 2)]
    draws += [(rng.choice(rng.choice(pools)), True) for _ in range(size // 2)]
    rng.shuffle(draws)
    return draws


@torch.no_grad()
def held_mask_reading(items, margin, device):
    """For the same noise, swapping both clips negates the margin. Two passes give both masks for both roles."""
    groups, partners = paired_slots(items)
    sums = defaultdict(list)
    for group, indices in enumerate(groups):
        for i in indices:
            a = items[i]
            b = items[partners[i]]
            for t in TIMES:
                seed = int.from_bytes(hashlib.sha256(f"{a['slot_id']}:{t}".encode()).digest()[:8], "big") % (2**63)
                du, eu, _ = margin(a, torch.Generator(device=device).manual_seed(seed), t)
                do, eo, _ = margin(b, torch.Generator(device=device).manual_seed(seed), t)
                for role, right, other, p, q in (
                    ("usual", float(du), -float(do), float(eu[0]-eu[1]), float(eo[1]-eo[0])),
                    ("alternate", float(do), -float(du), float(eo[0]-eo[1]), float(eu[1]-eu[0]))):
                    prefix = f"val_mask_{EMOTIONS[group]}_{role}_t{t:g}"
                    sums[prefix].append((right, other, other-right, right<0, other<0, p, q))
    results = {}
    for prefix, vals in sums.items():
        results[prefix+"_n"] = len(vals)
        for key, column in zip(("D_right","D_swapped","D_swapped_minus_right","ordered_right","ordered_swapped",
                                "policy_error_margin_right","policy_error_margin_swapped"), zip(*vals)):
            results[prefix+"_"+key] = sum(column) / len(column)
    return results

