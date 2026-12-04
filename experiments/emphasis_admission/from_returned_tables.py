"""Count the fixed preference conditions from the signed numerical return; no audio is opened."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SCORING = HERE.parents[1]
BASE = SCORING.parents[1]
sys.path.insert(0,str(HERE.parent))
from local_parity import authorize_folder
sys.path.insert(0, str(SCORING))
sys.path.insert(0, str(BASE / "emphasis_path_2026-12-01"))
import score_pool as op
from compare_remote_parity import remote_rows, local_reference
from first_look_data import validated_scores
from pair_rules import slot_records, CONDITIONS

PARENT = "685f017cb526964692cbbf57d69cc1291bdda5f67305eaee3b59460192a78cef"
MEASURES = ("level_db","voiced_alpha_db","mean_f0_st","range_f0_st","trimmed_seconds")
COUNTS = {"fit":28800,"monitor":5760}
VOICES = (11,13,15,16,18,20)
EMOTIONS = ("neutral","angry","happy","sad","surprise")

def need(condition, reason):
    if not condition:
        raise ValueError(reason)

def file_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def export_csv(path, rows, fields=None):
    rows = list(rows)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=fields or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def finite(x):
    return type(x) in (float,int) and math.isfinite(x)

def acoustic_values(record):
    voiced = record["voiced_segments_per_second"]
    has_voicing = finite(voiced) and voiced > 0
    return {k:(None if k in ("voiced_alpha_db","mean_f0_st","range_f0_st") and not has_voicing else record[k])
            for k in MEASURES}

def load_return(folder, provided_decision, parity_reports, parity_decision):
    bundle = op.BUNDLE
    receipt = op.read(bundle/"bundle_receipt.json")
    replay_path = folder/"replay.json"
    provenance = op.read(replay_path)
    decision = op.read(provided_decision) if provided_decision else None
    if decision:
        need(decision["replay_sha256"]==op.sha(replay_path),"Replay decision refers to another comparison")
    need(op.sha(bundle/"bundle_receipt.json")==op.PIN and receipt["checkpoint_sha256"]==PARENT and
         op.sha(op.READER)==receipt["replay_verifier_sha256"],"Wrong generator or checkpoint release")
    op.check_replay(provenance,decision,op.PIN,op.sha(op.READER))
    roster=bundle/"requests.jsonl"
    need(op.sha(roster)==receipt["files"]["requests.jsonl"]==provenance["provenance"]["new_requests_sha256"],
         "Wrong request roster")
    journals=folder/"generation"
    need(op.sha(journals/"run.json")==provenance["provenance"]["new_run_sha256"],"Wrong generation run")
    requests=op.keyed(op.lines(roster),"id")
    need(len(requests)==17280,"Incomplete long request list")
    proof={}
    journal_rows={}
    for number in range(1,7):
        name=f"generated_{number}of6.jsonl"
        path=journals/name
        need(op.sha(path)==provenance["new"]["journal_sha256"][name],"Changed generation journal")
        block=op.keyed(op.lines(path),"id")
        need(len(block)==2880 and not (block.keys() & journal_rows.keys()),"Wrong shard sizes or overlapping IDs")
        journal_rows.update(block)
    need(journal_rows.keys()==requests.keys(),"Missing or foreign assigned IDs")
    dev=bundle.parent/"verification/transcript_deviations.csv"
    need(op.sha(dev)==receipt["verification_files"][dev.name],"Changed transcript roster")
    by_context={(int(r["speaker"]),int(r["sentence"]),r["emotion"]):r["transcript_status"] for r in file_rows(dev)}
    need(len(by_context)==43,"Wrong number of divergent transcripts")
    # Freeze all six instruments to the same WAV bytes and accepted implementations.
    scores={}
    for stage in op.STAGES:
        path=folder/"scores"/"long"/stage
        release=authorize_folder(stage,folder/"scores/wide"/stage,parity_reports,parity_decision,path,"long")
        need(release["replay_sha256"]==op.sha(replay_path),"Wrong pool replay for "+stage)
        reading,implementation,replay,completions=remote_rows(path,stage,pool="long")
        need(implementation==release["implementation"] and replay==release["replay_sha256"],"Changed evidence after release")
        need(reading.keys()==requests.keys(),"Incomplete long "+stage+" results")
        scores[stage]=reading
        proof[stage]=dict(local_parity=release,implementation=implementation,completions=completions)
    results={}
    for ident,r in requests.items():
        j=journal_rows[ident]
        need(j["samples"]==(r["duration_frames"]-r["prompt_cut_frames"]-1)*256 and
             len(j["sha256"])==64,"Length or WAV digest mismatch")
        start,end=r["emphasis_span"]
        need(r["text"][start:end].casefold()==r["target_word"].casefold(),"Bad marked word")
        for stage,records in scores.items():
            row=records[ident]
            need(row["audio_sha256"]==j["sha256"] and row["text"]==r["text"] and
                 row["word_index"]==r["word_index"],"Score joined to different clip or word: "+stage+" "+ident)
        r.update(samples=j["samples"],audio_sha256=j["sha256"],
                 transcript_status=by_context.get((r["voice"],r["sentence"],r["emotion"]),"exact"))
        values={stage:records[ident]["result"] for stage,records in scores.items()}
        probs,status=validated_scores(values["detector"],r["text"])
        wp=int(r["word_index"])
        unique=int(bool(probs) and probs[wp]==max(probs) and probs.count(max(probs))==1)
        errors=values["whisper"]["errors"]
        need(errors is None or type(errors) is int and errors>=0,"Malformed word error count")
        wc,ws=op.known_label(values["wavlm"]["scores"])
        ac,ass=op.known_label(values["audiojev"]["scores"])
        results[ident]=dict(marked_unique_top=unique,errors=errors,wavlm_named=wc,audiojev_named=ac,
            detector_status=status,wavlm_status=ws,audiojev_status=ass,**acoustic_values(values["acoustics"]))
    proof["generation_replay_sha256"]=op.sha(replay_path)
    proof["request_sha256"]=op.sha(roster)
    return list(requests.values()),results,proof

def census(roster,values,out,expected_full=True,range_allowed=None,range_note=None):
    ids={r["id"]:r for r in roster}
    need(len(ids)==len(roster) and ids.keys()==values.keys(),"Score roster mismatch")
    contexts=defaultdict(list)
    for slot in slot_records(roster,values):
        k=slot["split"],slot["voice"],slot["emotion"]
        a,b=slot["first"],slot["second"]
        need(ids[a]["transcript_status"]==ids[b]["transcript_status"],"Opposite sides have different transcript status")
        slot["transcript_status"]=ids[a]["transcript_status"]
        slot["range_pass"]=None if range_allowed is None else a in range_allowed and b in range_allowed
        slot["eligible"]=slot["passed_before_real_range"] and slot["range_pass"] is not False
        if slot["first_failed"]=="none" and slot["range_pass"] is False:
            slot["first_failed"]="word_range"
        slot["draw_match"]=int(slot["first_draw"]==slot["second_draw"])
        for name in MEASURES:
            x,y=values[a][name],values[b][name]
            slot[name+"_first_minus_second"]=x-y if finite(x) and finite(y) else None
        contexts[k].append(slot)
    if expected_full:
        need(set(contexts)=={(s,v,e) for s in COUNTS for v in VOICES for e in EMOTIONS},"Missing cells")
        for s,n in COUNTS.items():
            need(sum(len(slots) for (split,_,_),slots in contexts.items() if split==s)==n,"Assigned denominator changed")
    membership=Counter(); summaries=[]; effects=[]; populations=[]
    for (split,v,e),slots in sorted(contexts.items()):
        assigned={r[i] for r in slots for i in ("first","second")}
        for i in assigned:
            membership[i]+=0
        for slot in slots:
            if slot["eligible"]:
                for i in ("first","second"):
                    membership[slot[i]]+=1
        for reason,picked in [
            ("assigned",slots),
            *[(name+" alone",[r for r in slots if r[name]]) for name in CONDITIONS],
            *[("first failed "+name,[r for r in slots if r["first_failed"]==name]) for name in CONDITIONS],
            *([("word_range alone",[r for r in slots if r["range_pass"]]),
               ("first failed word_range",[r for r in slots if r["first_failed"]=="word_range"])] if range_allowed is not None else []),
            ("all fixed conditions" if range_allowed is None else "admitted after decision",[r for r in slots if r["eligible"]])]:
            summaries.append(dict(split=split,voice=v,emotion=e,condition=reason,assigned_slots=len(slots),
                assigned_clips=len(assigned),matching_slots=len(picked),
                distinct_clips_in_those_slots=len({r[k] for r in picked for k in ("first","second")})))
        allowed=[r for r in slots if r["eligible"]]
        for status in sorted({r["transcript_status"] for r in slots}):
            sub=[r for r in slots if r["transcript_status"]==status]
            kept=[r for r in sub if r["eligible"]]
            populations.append(dict(split=split,voice=v,emotion=e,transcript_status=status,
                contexts=len({r["sentence"] for r in sub}),assigned_slots=len(sub),eligible_slots=len(kept),
                assigned_distinct_clips=len({r[k] for r in sub for k in ("first","second")}),
                eligible_distinct_clips=len({r[k] for r in kept for k in ("first","second")})))
        for key in MEASURES:
            xs=[r[key+"_first_minus_second"] for r in allowed if r[key+"_first_minus_second"] is not None]
            effects.append(dict(split=split,voice=v,emotion=e,measure=key,eligible=len(allowed),
                measured=len(xs),median=statistics.median(xs) if xs else None,mean=statistics.mean(xs) if xs else None,
                first_higher=sum(x>0 for x in xs),second_higher=sum(x<0 for x in xs),ties=xs.count(0)))
    nfit=sum(len([r for r in slots if r["eligible"]]) for (split,_,_),slots in contexts.items() if split=="fit")
    def exposure(i,count):
        r=ids[i]
        return dict(id=i,split=r["split"],voice=r["voice"],emotion=r["emotion"],sentence=r["sentence"],
                    number_of_eligible_slots=count,
                    expected_inclusions_in_270000_training_slots=(270000*count/nfit if r["split"]=="fit" and nfit>=20 else None))
    ownership=Counter((ids[i]["split"],ids[i]["voice"],ids[i]["emotion"],n) for i,n in membership.items())
    export_csv(out/"membership_distribution.csv",(
        dict(split=s,voice=v,emotion=e,eligible_slots_per_clip=n,clips=k)
        for (s,v,e,n),k in sorted(ownership.items())))
    pooled=[]
    for split in sorted({k[0] for k in contexts}):
        for emotion in (*EMOTIONS,"all"):
            slots=[r for (s,v,e),rs in contexts.items() if s==split and (emotion=="all" or e==emotion)
                   for r in rs if r["eligible"]]
            for key in MEASURES:
                xs=[r[key+"_first_minus_second"] for r in slots if r[key+"_first_minus_second"] is not None]
                pooled.append(dict(split=split,emotion=emotion,measure=key,eligible=len(slots),measured=len(xs),
                    mean=statistics.mean(xs) if xs else None,median=statistics.median(xs) if xs else None,
                    first_higher=sum(x>0 for x in xs),second_higher=sum(x<0 for x in xs),ties=xs.count(0)))
    export_csv(out/"signed_acoustics_pooled.csv",pooled)
    export_csv(out/"by_voice_emotion.csv",summaries)
    export_csv(out/"transcript_groups.csv",populations)
    export_csv(out/"signed_acoustics.csv",effects)
    export_csv(out/"clip_memberships.csv",(exposure(i,n) for i,n in sorted(membership.items())))
    export_csv(out/"assigned_slots.csv",(r for slots in contexts.values() for r in slots))
    return dict(assigned_clips=len(ids),assigned_slots=sum(map(len,contexts.values())),preliminary_fitting_slots=nfit,
        expected_training_draws_per_eligible_slot=270000/nfit if nfit>=20 else None,
        range_rule=range_note or "Pending stop 2; counts before any word-range rule. These are not approved pairs.")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--return-dir",type=Path,required=True)
    parser.add_argument("--replay-decision",type=Path)
    parser.add_argument("--parity",type=Path,required=True,help="Local six-instrument comparison reports")
    parser.add_argument("--parity-decision",type=Path,help="Local documented exception signed by reference to the exact reports")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    roster,values,proof=load_return(args.return_dir,args.replay_decision,args.parity,args.parity_decision)
    need(not args.out.exists(),"Use a fresh report directory")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    pending=Path(tempfile.mkdtemp(prefix=args.out.name+"_building_",dir=args.out.parent))
    summary=census(roster,values,pending)
    summary.update(returned_evidence=proof,reader_sha256=op.sha(Path(__file__)),
                   outputs={p.name:op.sha(p) for p in pending.glob("*.csv")})
    (pending/"receipt.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    pending.rename(args.out)
    print(json.dumps({k:v for k,v in summary.items() if k not in ("returned_evidence","outputs")},ensure_ascii=False))

if __name__=="__main__":
    main()
