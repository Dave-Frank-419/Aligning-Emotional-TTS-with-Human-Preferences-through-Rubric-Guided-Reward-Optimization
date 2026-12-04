"""Convert verified cluster rows to the numeric utterance panel underlying the registered criteria."""
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
import score_pool as op
from score_pool import need as require
from admission_paths import EXPERIMENTS
import grid_metrics as original
import grid_metrics as read_v3
TARGETS = EXPERIMENTS / "emphasis_first_look_v2_2026-12-01/targets.csv"

def measure(trials,journal,raw,ac,wer,wm,jev,stamp,real_targets,training_step=16000,strengths=(0,128)):
    targets={(r["speaker"],r["slot"],r["emotion"]):real_targets[r["slot"]] for r in trials}
    folders=defaultdict(list)
    for r in trials:
        j=journal[r["id"]]
        folders[Path(j["path"]).parent,j["request_sha256"]].append(r)
    result=[]
    for (folder,request_hash),items in folders.items():
        ids=[t["id"] for t in items]
        parents={i:journal[i] for i in ids}
        adapted=dict(stamp,request_sha256=request_hash)
        scores={i:raw.get(i,dict(text=parents[i]["text"],audio_sha256=parents[i]["audio_sha256"],status="missing_score_row",scores=[]))
                for i in ids}
        block=original.measure_trials(items,parents,scores,targets,folder,adapted,training_step)
        for row in block:
            k=row["id"];p=row["source"];e=row["emotion"]
            silent=float(ac[k]["level_db"])< -55
            wav,wstat=op.known_label(wm.get(p));jevname,jstat=op.known_label(jev.get(p))
            if silent:require(p not in wm,"Unexpected WavLM verdict on silent clip")
            wav=wav or ("tied" if wstat=="tie" else "unavailable")
            jevname=jevname or ("tied" if jstat=="tie" else "unavailable")
            recognized=wer.get(p)
            error=int(recognized["errors"]) if recognized else None
            words=int(recognized["words"]) if recognized else None
            require(recognized is None or (error>=0 and words>0),"Invalid ASR count")
            text_guard=int(error is not None and error<=1)
            both=int(not silent and wav==jevname==e)
            status=("silent" if silent else "scored") if recognized and jstat!="missing" and (silent or wstat!="missing") else "missing_guard"
            row.update(guard_status=status,wavlm_named=wav,adapter_named=jevname,both_named=both,word_guard=text_guard,
                       guards_ok=int(text_guard and both),word_errors=error,words=words)
            row["request_sha256"]=stamp["request_sha256"]
        result.extend(block)
    with patch.object(read_v3,"STEPS",(training_step,)),patch.object(read_v3,"STRENGTHS",{training_step:strengths}):
        read_v3.with_reference_and_switches(read_v3.group_rows(result,strict_panel=False))
    return result


def target_map():
    raw=op.rows(TARGETS)
    result={}
    for r in raw:
        k=int(r["slot"])
        val=([int(r["usual_position"]),int(r["alternate_position"])],r["text"])
        require(result.setdefault(k,val)==val,"Target word changes with voice/emotion in this grid")
    require(len(result)==6,"Unexpected target panel")
    return result
