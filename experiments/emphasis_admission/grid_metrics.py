"""Historical per-utterance measurement and within-context contrasts."""
import hashlib
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from first_look_data import require,index,target_positions,validated_scores,metric
from score_pool import EMOTIONS

CONTEXT = ("speaker", "slot", "emotion", "seed_offset")
SHARED = (*CONTEXT, "text", "position", "sentence", "prompt", "source", "target", "prompt_text", "seed",
          "push_scale", "ctrl", "ctrl_guidance", "length_scale", "pause_span", "pause_budget_ms",
          "input_vector_sha256", "target_seconds", "prompt_seconds", "total_seconds_budget", "sample_rate", "output_samples")
STEPS = (8000,16000)
ROLES = ("usual","alternate")
STRENGTHS = {8000:(0,4,12,32,64,128), 16000:(0,32,64,128)}
SLOTS = (0,6,7,8,13,18)

def measure_trials(trials, rendered, raw, targets, generation, stamp, state, allow_dual=False):
    require(set(raw)==set(index(trials)) and set(rendered)<=set(raw), "Foreign or omitted assigned detector rows")
    details = []
    for trial in trials:
        identifier = trial["id"]
        generated, scored = rendered.get(identifier), raw[identifier]
        usual_other, text = targets[trial["speaker"], trial["slot"], trial["emotion"]]
        usual, other = usual_other
        positions = target_positions(trial)
        if not positions:
            role = "unmarked"
        elif positions == [usual]:
            role = "usual"
        elif positions == [other]:
            role = "alternate"
        else:
            require(sorted(positions) == sorted(usual_other) and allow_dual, "Unissued marked word")
            role = "dual"
        audio = generated["audio_sha256"] if generated else None
        require(scored["text"] == trial["text"] == text and scored["audio_sha256"] == audio, f"Different scored clip: {identifier}")
        if generated:
            require(all(generated[k] == v for k,v in trial.items()) and generated["request_sha256"] == stamp["request_sha256"]
                    and generated["checkpoint_sha256"] == stamp["checkpoint_sha256"]
                    and Path(generated["path"]).resolve() == (generation/(identifier+".wav")).resolve(),
                    "Manifest row differs from the issued assignment")
            probabilities, status = validated_scores(scored, text)
            require(status != "missing_generation", "False missing generation")
            identity = hashlib.sha256(json.dumps([generated[k] for k in SHARED], ensure_ascii=False, separators=(",",":")).encode()).hexdigest()
        else:
            require(scored["status"] == "missing_generation" and not scored["scores"], "Score on a missing clip")
            probabilities, status, identity = [], "missing_generation", None
        result = metric(probabilities, positions)
        row = dict(id=identifier, training_step=state, **{k:trial[k] for k in CONTEXT}, text=text, role=role,
                   marker_guidance=int(trial["marker_guidance"]), usual_position=usual, alternate_position=other,
                   source=generated["path"] if generated else "", shared_input_sha256=identity, audio_sha256=audio,
                   **{k:stamp[k] for k in ("checkpoint_sha256", "request_sha256", "generated_manifest_sha256")},
                   assigned=1, measured=int(bool(probabilities)), status=status,
                   top_set_match=int(result["top"]), strict_set_match=int(result["strict"]),
                   all_targets_at_least_point75=int(result["both_high"]), unique_top_position=result["unique_top"],
                   target_min_score=result["requested_min"], target_minus_max_competitor=result["gap"])
        for site, pos in (("usual", usual), ("alternate", other)):
            row[site+"_score"] = probabilities[pos] if probabilities else None
            row["unique_top_"+site] = int(result["unique_top"] == pos)
            row["strict_"+site] = int(metric(probabilities,[pos])["strict"])
        details.append(row)
    return details
def coordinates(row):
    return int(row["speaker"]), int(row["slot"]), row["emotion"], int(row["seed_offset"])


def group_rows(rows, strict_panel=True):
    groups = defaultdict(dict)
    for r in rows:
        ctx = coordinates(r)
        arm = int(r["training_step"]), r["role"], int(r["marker_guidance"])
        require(arm not in groups[ctx], f"Duplicate state/condition within {ctx}")
        groups[ctx][arm] = r
    if strict_panel:
        require(set(groups) == set(product((11,13), SLOTS, EMOTIONS, (61,62))), "Missing or foreign context")
        expected = {(s,"unmarked",0) for s in STEPS} | {(s,r,g) for s in STEPS for r in ROLES for g in STRENGTHS[s]}
        for ctx,arms in groups.items():
            dual = {(8000,"dual",12)} if ctx[:2]==(11,7) else set()
            require(set(arms) == expected | dual, f"Missing or extra member in {ctx}")
            identities = {r["shared_input_sha256"] for r in arms.values() if r["audio_sha256"]}
            sites = {(r["text"],int(r["usual_position"]),int(r["alternate_position"])) for r in arms.values()}
            require(len(identities)<=1 and len(sites)==1, f"Changed seed, prompt, vector, budget or target within {ctx}")
    return groups


def with_reference_and_switches(groups):
    pairs=[]
    for ctx,arms in groups.items():
        for (s,r,g),row in arms.items():
            base=arms[s,"unmarked",0]
            for site in ROLES:
                row[site+"_score_minus_unmarked"]=(row[site+"_score"]-base[site+"_score"] if row["measured"] and base["measured"] else None)
            usable=r in ROLES and row["measured"] and base["measured"]
            row["target_score_minus_same_unmarked"]=row[r+"_score_minus_unmarked"] if usable else None
            row["unique_hit_change_from_unmarked"]=row["top_set_match"]-base["unique_top_"+r] if usable else None
            row["strict_hit_change_from_unmarked"]=row["strict_set_match"]-base["strict_"+r] if usable else None
        for s in STEPS:
            for g in STRENGTHS[s]:
                a,b=(arms[s,r,g] for r in ROLES)
                pairs.append(dict(**dict(zip(CONTEXT,ctx)),training_step=s,marker_guidance=g,usual_id=a["id"],alternate_id=b["id"],
                       unmarked_id=arms[s,"unmarked",0]["id"],assigned=1,both_measured=int(bool(a["measured"] and b["measured"])),
                       requested_switch=int(bool(a["top_set_match"] and b["top_set_match"])),
                       strict_requested_switch=int(bool(a["strict_set_match"] and b["strict_set_match"])),
                       usual_wins_both=int(bool(a["unique_top_usual"] and b["unique_top_usual"])),
                       alternate_wins_both=int(bool(a["unique_top_alternate"] and b["unique_top_alternate"]))))
    return pairs
