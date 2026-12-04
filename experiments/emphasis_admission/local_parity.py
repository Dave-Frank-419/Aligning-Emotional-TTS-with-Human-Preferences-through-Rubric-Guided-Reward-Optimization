"""Independently reproduce an instrument's strict 1440-clip comparison before reading any scientific result."""
import argparse,collections,hashlib,json,math,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
from admission_paths import SCORING
import score_pool as op
import compare_remote_parity as comp
comp.ROOT = SCORING
from first_look_data import validated_scores
OLD_GRID="49e780a4bf6489fd61c7524a4bfb1c6c7ed03fa50c06fe6f6c953706446a834f"
def need(ok,message):
    if not ok:raise ValueError(message)
def margin(xs):
    if not xs or len(xs)<2:return None
    vals=sorted(xs,reverse=True);return vals[0]-vals[1]
def ranking(x):
    return [k for k in x if x[k]==max(x.values())] if x else []
def quantities(stage):
    if stage=="detector":return ["decoder_tokens","status","words","top_or_ties","threshold_0.25","threshold_0.75","word_score"]
    if stage=="whisper":return ["heard","errors","words"]
    if stage in ("wavlm","audiojev"):
        return [s+k for s in (("scores","choice") if stage=="audiojev" else ("scores",)) for k in ("","_labels","_missing","_top_or_ties",*("."+e for e in op.EMOTIONS))]
    if stage=="acoustics":return list(comp.BANDS)
    return ["target_word","text","sm_status","pyin_status","word_index","word_count","missing_boundary","word_boundary_s",*comp.WORD_BOUNDS]
def decision_metrics(stage,local,remote,r):
    result={};differences={}
    if stage=="detector":
        a=dict(status=local["detector_status"],decoder_tokens=local["decoder_tokens"],scores=local["detector_scores"])
        def one(x):
            p,status=validated_scores(x,r["text"]);j=r["word_index"]
            tops=comp.maximum(p);return [tops,status],bool(tops==[j]),margin(p)
        la,lh,lm=one(a);ra,rh,_=one(remote)
        result["marked_word_unique_top"]=(lh,rh)
        if la!=ra:differences["target_ranking"]=dict(local=la,remote=ra,local_top_minus_next=lm)
    elif stage in ("wavlm","audiojev"):
        for channel in (("scores","choice") if stage=="audiojev" else ("scores",)):
            left=local[channel];right=remote[channel];lt,rt=ranking(left),ranking(right)
            if lt!=rt:differences[channel+"_ranking"]=dict(local=lt,remote=rt,local_top_minus_next=margin(list(left.values())))
            if channel=="scores":result["named_requested_emotion"]=(lt==[r["emotion"]],rt==[r["emotion"]])
    elif stage=="whisper":result["zero_word_errors"]=(local["errors"]==0,remote["errors"]==0)
    return result,differences
def reproduce(stage,wide_dir,reference=None):
    if reference is None:
        refs,hashes=comp.local_reference(stage)
        roster=op.PROJECT/"local_runs/control/emphasis_pool_wide_20261202/bundle/requests.jsonl"
        need(op.sha(roster)==OLD_GRID,"Incorrect historical word placements");req=op.keyed(op.lines(roster),"id")
    else:refs,hashes,req=reference
    rows,implementation,replay,complete=comp.remote_rows(wide_dir,stage,pool="wide")
    need(set(rows)==set(refs)==set(req) and len(rows)==1440,"Incorrect wide roster")
    limits={};failures={};stats={k:dict(within=0,outside=0,greatest_abs=None,both_unavailable=0) for k in quantities(stage)};discrete={};uses=collections.defaultdict(collections.Counter)
    for i,rec in rows.items():
        local=refs[i];wanted=req[i];got=rec["result"]
        need(rec["text"]==local["text"]==wanted["text"] and rec["audio_sha256"]==local["audio_sha256"] and int(rec["word_index"])==wanted["word_index"],"Changed phonetic context or WAV: "+i)
        own={};bad=comp.compare_one(stage,local,got,own)
        if bad:failures[i]=bad
        for k,v in own.items():limits[k]=max(v,limits.get(k,0.))
        for k in list(stats):
            entry=stats[k]
            if stage in ("wavlm","audiojev") and "." in k:
                channel,emotion=k.split(".")
                a=local[channel].get(emotion);b=got[channel].get(emotion)
                if a is None and b is None:entry["both_unavailable"]+=1
                if a is None or b is None or not all(math.isfinite(x) for x in (a,b)):entry["outside"]+=1
                else:
                    d=abs(a-b);entry["within" if d<=.001 else "outside"]+=1
                    entry["greatest_abs"]=max(d,entry["greatest_abs"] or 0.)
                continue
            entry["outside" if k in bad else "within"]+=1
            if k in own:entry["greatest_abs"]=max(own[k],entry["greatest_abs"] or 0.)
            if (k in comp.BANDS or k in comp.WORD_BOUNDS) and local.get(k) is None and got.get(k) is None:entry["both_unavailable"]+=1
            if stage=="whisper" and k in ("errors","words"):
                if local[k] is not None and got[k] is not None:entry["greatest_abs"]=max(abs(local[k]-got[k]),entry["greatest_abs"] or 0.)
        transitions,diffs=decision_metrics(stage,local,got,wanted)
        for key,(a,b) in transitions.items():uses[key][str(int(a))+"->"+str(int(b))]+=1
        if stage=="detector" and any(k in bad for k in ("decoder_tokens","status","words","threshold_0.25","threshold_0.75","top_or_ties")):
            diffs["discrete_checks"]=dict(changed=[k for k in bad if k!="word_score"],local_top_minus_next=margin([x[1] for x in local["detector_scores"]]))
        if diffs:discrete[i]=diffs
    primary=dict(instrument=stage,passed=not failures,compared=len(rows),different_rows=len(failures),failures=failures,largest_abs_difference=limits,
        implementation=implementation,replay_sha256=replay,comparison_program_sha256=op.sha(comp.__file__),remote_completions=complete,local_references=hashes)
    extra=dict(instrument=stage,compared=len(rows),per_quantity=stats,discrete_differences=discrete,admission_transitions={k:{**{q:v[q] for q in ("0->0","0->1","1->0","1->1")},"changed":v["0->1"]+v["1->0"]} for k,v in uses.items()})
    return primary,extra
def authorize(stage,wide_dir,reports,author_file,expected_implementation=None,expected_replay=None):
    calculated,details=reproduce(stage,wide_dir)
    report=reports/(stage+".json");need(op.read(report)==calculated,"Strict report does not reproduce from the returned wide scores and local references")
    extra=reports/(stage+"_detail.json")
    need(op.read(extra)==dict(strict_sha256=op.sha(report),**details),"Detailed parity report differs")
    if expected_implementation is not None:need(calculated["implementation"]==expected_implementation,"Wrong instrument implementation")
    if expected_replay is not None:need(calculated["replay_sha256"]==expected_replay,"Different pool replay")
    decision=None
    if not calculated["passed"]:
        need(author_file is not None,"Strict parity failed; explicit written author decision required for "+stage)
        document=op.read(author_file)
        choice=document["instruments"].get(stage)
        need(document.get("author") and document.get("date") and choice and choice.get("allow_reading") is True
             and choice.get("strict_report_sha256")==op.sha(report) and choice.get("detail_sha256")==op.sha(extra)
             and isinstance(choice.get("reason"),str) and choice["reason"].strip(),"Invalid or unrelated written parity exception for "+stage)
        decision=op.sha(author_file)
    return dict(instrument=stage,strict=calculated["passed"],strict_sha256=op.sha(report),detail_sha256=op.sha(extra),author_decision_sha256=decision,implementation=calculated["implementation"],replay_sha256=calculated["replay_sha256"],wide_completions=calculated["remote_completions"])
def identity(folder,stage,pool):
    directories=list(folder.glob("shard_*of*"));need(bool(directories),"Missing "+pool+" score receipts")
    vals=set()
    for d in directories:
        meta=op.read(d/"identity.json");c=op.read(d/"complete.json")
        need(meta["pool"]==pool and meta["instrument"]==stage and c["identity"]==op.sha(d/"identity.json"),"Changed score source")
        data=dict(code=meta["code_sha256"],models=meta["asset_sha256"],runtime=meta["runtime"])
        digest=hashlib.sha256((json.dumps(data,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n").encode()).hexdigest()
        need(meta["implementation"]==digest and meta["runtime"]["hardware"]==meta["device"],"Score implementation is inconsistent with its software, models or hardware")
        vals.add((digest,meta["replay_sha256"]))
    need(len(vals)==1,"Mixed implementations or replays");return vals.pop()
def authorize_folder(stage,wide_dir,report_dir,author_file,scored_dir,pool):
    impl,replay=identity(scored_dir,stage,pool)
    need((impl,replay)==identity(wide_dir,stage,"wide"),"Science and reference were measured by different instruments")
    return authorize(stage,wide_dir,report_dir,author_file,impl,replay)
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--wide",type=Path,required=True,help="Returned scores/wide folder");parser.add_argument("--out",type=Path,required=True);parser.add_argument("--stage",choices=op.STAGES,required=True);a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);name=a.stage;report=a.out/(name+".json");extra=a.out/(name+"_detail.json")
    if not report.exists():
        old_argv = sys.argv
        try:
            sys.argv = [str(comp.__file__), "--stage", name, "--shards", str(a.wide/name), "--out", str(report)]
            code = comp.main()
        finally:
            sys.argv = old_argv
        need(code in (0,1) and report.exists(),"Could not evaluate genuine wide-pool scores")
    calc,detail=reproduce(name,a.wide/name);need(op.read(report)==calc,"Edited strict report")
    cert=dict(strict_sha256=op.sha(report),**detail)
    if extra.exists():need(op.read(extra)==cert,"Edited detail report")
    else:op.dump(extra,cert)
    print(json.dumps({k:calc[k] for k in ("instrument","passed","compared","different_rows","implementation")}))
if __name__=="__main__":main()
