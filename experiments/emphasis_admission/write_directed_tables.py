"""Write the two conditioning directions of each approved slot from the numeric return alone."""
import argparse
import json
from pathlib import Path
import tempfile
from from_returned_tables import HERE, EMOTIONS, PARENT, census, export_csv, file_rows, load_return, need, op
from pair_rules import slot_records

FIELDS=("slot_id","pair_id","kind","split","role","speaker","emotion","text","source","ctrl","emphasis_span",
    "second_emphasis_span","pause_span","prompt_wav","prompt_text","prompt_seconds","seconds","total_seconds_budget",
    "output_samples","input_vector_sha256","checkpoint_sha256","prompt_preprocessing","emo_vec","winner","loser",
    "winner_sha256","loser_sha256","winner_seed","loser_seed","winner_seed_offset","loser_seed_offset",
    "target_position","target_word","transcript_status")

def directions(a,b):
    common=("sentence","emotion_reference","prompt","prompt_sha256","prompt_text","input_vector_float32_sha256",
            "vector","vector_sha256","duration_reference","duration_frames","prompt_cut_frames",
            "samples","target_seconds","prompt_seconds","total_seconds_budget","text","voice","emotion","split")
    need({a["role"],b["role"]}=={"a","b"} and all(a[k]==b[k] for k in common),"Incompatible rendering conditions")
    need(a["ctrl"]==b["ctrl"]==[3,3,3] and a["audio_sha256"]!=b["audio_sha256"] and
         a["vector"]==a["vector_sha256"]+".npy","Wrong condition, vector or coincident audio")
    split={"fit":"train","monitor":"val"}[a["split"]]
    ident=f'{split}|{a["voice"]}|{a["sentence"]}|{a["emotion"]}|{a["seed"]}|{b["seed"]}'
    for win,lose in ((a,b),(b,a)):
        role={"a":"usual","b":"alternate"}[win["role"]]
        start,end=win["emphasis_span"]
        need(win["text"][start:end].casefold()==win["target_word"].casefold(),"Bad marked word span")
        yield dict(slot_id=ident,pair_id=ident+"|"+role,kind="opposite",split=split,role=role,
            speaker=a["voice"],emotion=a["emotion"],text=a["text"],source=a["emotion_reference"],ctrl="3,3,3",
            emphasis_span=json.dumps([start,end]),second_emphasis_span="null",pause_span="null",
            prompt_wav="esd/"+a["prompt"],prompt_text=a["prompt_text"],prompt_seconds=a["prompt_seconds"],
            seconds=a["target_seconds"],total_seconds_budget=a["total_seconds_budget"],output_samples=a["samples"],
            input_vector_sha256=a["input_vector_float32_sha256"],checkpoint_sha256=PARENT,prompt_preprocessing="trim_plus_50ms",
            emo_vec="long_bundle/vectors/"+a["vector"],winner="long_waves/"+win["id"]+".wav",loser="long_waves/"+lose["id"]+".wav",
            winner_sha256=win["audio_sha256"],loser_sha256=lose["audio_sha256"],winner_seed=win["seed"],loser_seed=lose["seed"],
            winner_seed_offset=win["seed_offset"],loser_seed_offset=lose["seed_offset"],target_position=win["word_index"],
            target_word=win["target_word"],transcript_status=a["transcript_status"])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--return-dir",type=Path,required=True)
    parser.add_argument("--census",type=Path,required=True)
    parser.add_argument("--decision",type=Path,required=True,help="Author decision at stop 2 with census hash and the complete clip range verdict file or explicit no-range rule")
    parser.add_argument("--replay-decision",type=Path)
    parser.add_argument("--parity",type=Path,required=True,help="Local six-instrument comparison reports")
    parser.add_argument("--parity-decision",type=Path,help="Local documented exception signed by reference to the exact reports")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    approval=op.read(args.decision)
    need(approval.get("author_confirms_pool") is True and approval["census_sha256"]==op.sha(args.census/"receipt.json") and
         str(approval["logbook_entry"]).strip(),"Missing stop-2 decision on this exact census")
    roster,values,proof=load_return(args.return_dir,args.replay_decision,args.parity,args.parity_decision)
    registered=op.read(args.census/"receipt.json")
    need(registered["returned_evidence"]==proof,"Decision refers to different measurements")
    need(registered["outputs"]=={p.name:op.sha(p) for p in args.census.glob("*.csv")} and
         registered["reader_sha256"]==op.sha(HERE/"from_returned_tables.py"),"Census data or reader changed after review")
    ids=op.keyed(roster,"id")
    scale=approval["range_rule"]
    if scale=="no_real_range_filter":
        allowed=set(ids)
    elif scale=="registered_clip_verdicts":
        path=args.decision.parent/approval["range_table"]
        need(path.resolve().is_relative_to(args.decision.parent.resolve()) and op.sha(path)==approval["range_table_sha256"],"Wrong range decision file")
        rows=op.keyed(file_rows(path),"id")
        need(rows.keys()==ids.keys() and all(row["audio_sha256"]==ids[k]["audio_sha256"] and
             row["range_verdict"] in ("pass","fail","missing") for k,row in rows.items()),"Incomplete or foreign range verdicts")
        allowed={k for k,row in rows.items() if row["range_verdict"]=="pass"}
    else:
        raise ValueError("No approved word-range rule")
    need(not args.out.exists(),"Use a new folder")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    folder=Path(tempfile.mkdtemp(prefix=args.out.name+"_building_",dir=args.out.parent))
    by_emotion={e:[] for e in EMOTIONS}
    used=set()
    for slot in slot_records(roster,values):
        i,j=slot["first"],slot["second"]
        if not (slot["passed_before_real_range"] and i in allowed and j in allowed):
            continue
        x,y=directions(ids[i],ids[j])
        need(x["slot_id"] not in used and x["winner_sha256"]==y["loser_sha256"] and x["loser_sha256"]==y["winner_sha256"],"Duplicate or unpaired slot")
        used.add(x["slot_id"])
        by_emotion[slot["emotion"]].extend([x,y])
    counts={}
    for e,rs in by_emotion.items():
        export_csv(folder/(e+".csv"),rs,FIELDS)
        counts[e]={s:sum(r["split"]==s for r in rs)//2 for s in ("train","val")}
    splits={s:sorted({r["text"] for r in roster if r["split"]==label}) for s,label in (("train","fit"),("validation","monitor"))}
    need(not(set(splits["train"]) & set(splits["validation"])),"Sentence leakage")
    final_census=folder/"final_census"
    final_census.mkdir()
    counted=census(roster,values,final_census,range_allowed=allowed,range_note=scale)
    need(counted["preliminary_fitting_slots"]==sum(c["train"] for c in counts.values()),"Final census does not reproduce the directed tables")
    report=dict(final_census_sha256={p.name:op.sha(p) for p in final_census.iterdir()},counts=counts,splits=splits,training_may_be_checked=sum(x["train"] for x in counts.values())>=20 and sum(x["val"] for x in counts.values())>0,
                decision_sha256=op.sha(args.decision),census_sha256=approval["census_sha256"],files={p.name:op.sha(p) for p in folder.glob("*.csv")},
                generation_replay_sha256=proof["generation_replay_sha256"],request_sha256=proof["request_sha256"],script_sha256=op.sha(Path(__file__)))
    (folder/"directed_table_receipt.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8",newline="\n")
    folder.rename(args.out)
    print(json.dumps(counts))

if __name__=="__main__":
    main()
