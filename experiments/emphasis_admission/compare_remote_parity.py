"""Verify complete, hash-bound remote instrument output against genuine local wide-pool reference rows."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import score_pool as op

SAMPLES=1440
REF_DIGEST="81e87625a52bcd30897c1674343b79d848814d99170b8741ca9143819daebd79"
BANDS={"level_db":1e-4,"trimmed_seconds":1/24000,"voiced_alpha_db":.01,"mean_f0_st":.01,"range_f0_st":.01,"inside_db":1e-4}
WORD_BOUNDS={**{k:.1 for k in ("sm_relative_st","pyin_relative_st","sm_over_rest_st","pyin_over_rest_st","level_dbfs","level_over_rest_db")},
             "duration_ms":20.000001,"relative_duration":.02,"lexical_duration_ratio":.02}
ROOT=Path(__file__).parent
def check(ok,why):
    if not ok:raise ValueError(why)
def maximum(values):
    return [i for i,v in enumerate(values) if v==max(values)] if values else []
def compare_one(stage,ref,got,limits):
    errors=[]
    def exact(k,u,v):
        if u!=v:errors.append(k)
    def close(k,u,v,bar):
        if u is None or v is None:
            exact(k,u,v);return
        if not math.isfinite(u) or not math.isfinite(v):errors.append(k);return
        diff=abs(u-v);limits[k]=max(limits.get(k,0.),diff)
        if diff>bar:errors.append(k)
    if stage=="detector":
        for k,r in (("decoder_tokens","decoder_tokens"),("status","detector_status")):exact(k,ref[r],got[k])
        a,b=ref["detector_scores"],got["scores"]
        exact("words",[r[0] for r in a],[r[0] for r in b])
        a,b=[r[1] for r in a],[r[1] for r in b]
        exact("top_or_ties",maximum(a),maximum(b))
        for x,y in zip(a,b):
            close("word_score",x,y,.001)
            for bar in (.25,.75):exact(f"threshold_{bar}",(x<bar,x>bar),(y<bar,y>bar))
    elif stage=="whisper":
        for key in ("heard","errors","words"):exact(key,ref[key],got[key])
    elif stage in ("audiojev","wavlm"):
        for channel in (("scores","choice") if stage=="audiojev" else ("scores",)):
            a,b=ref[channel],got[channel]; exact(channel+"_labels",set(a),set(b))
            if set(a)!=set(op.EMOTIONS) or set(b)!=set(a):errors.append(channel+"_missing")
            else:
                av,bv=[[v[k] for k in op.EMOTIONS] for v in (a,b)]
                exact(channel+"_top_or_ties",maximum(av),maximum(bv))
                for x,y in zip(av,bv):close(channel,x,y,.001)
    elif stage=="acoustics":
        for k,bar in BANDS.items():close(k,ref[k],got[k],bar)
    elif stage=="words":
        for k in ("target_word","text","sm_status","pyin_status"):exact(k,ref[k],got[k])
        exact("word_index",int(ref["word_index"]),int(got["word_index"]))
        for k,bar in WORD_BOUNDS.items():close(k,ref[k],got[k],bar)
        a,b=ref["word_times_s"],got["word_times_s"];exact("word_count",len(a),len(b))
        for x,y in zip(a,b):
            if x is None or y is None:exact("missing_boundary",x,y)
            else:
                for u,v in zip(x,y,strict=True):close("word_boundary_s",u,v,.020000001)
    else:raise ValueError("Unknown instrument")
    return sorted(set(errors))
def local_reference(stage):
    d=ROOT/"wide_parity"; base=d/"reference.jsonl"
    check(op.sha(base)==REF_DIGEST,"Wrong primary reference")
    refs=op.keyed(op.lines(base),"id");sources={base.name:op.sha(base)}
    if stage=="words":
        files=[ROOT.parent/"word_range/measurements"/f"words_{i}_of_2.jsonl" for i in (0,1)]
        raw={}
        for p in files:
            meta=p.with_suffix(".receipt.json"); receipt=op.read(meta)
            check(receipt["sha256"]==op.sha(p),"Word measurement shard changed")
            for r in op.lines(p):
                if r["id"] not in refs:continue
                check(r["id"] not in raw,"Repeated local word recording");raw[r["id"]]=r
            sources[p.name]=op.sha(p);sources[meta.name]=op.sha(meta)
        check(raw.keys()==refs.keys(),"Incomplete word references")
        for i,r in refs.items():check(r["audio_sha256"]==raw[i]["audio_sha256"],"Word reference comes from different audio");r.update(raw[i])
    if stage in ("wavlm","audiojev","acoustics"):
        p=d/(stage+".jsonl")
        receipt=op.read(p.with_suffix(".receipt.json"));check(op.sha(p)==receipt["output_sha256"] and receipt["assigned"]==SAMPLES,"Invalid supplemental reference")
        raw=op.keyed(op.lines(p),"id");check(raw.keys()==refs.keys(),"Incomplete local references")
        for i,r in refs.items():check(raw[i]["audio_sha256"]==r["audio_sha256"],"Wrong reference WAV");r.update(raw[i]["result"])
        sources[p.name]=op.sha(p)
    return refs,sources
def remote_rows(path,instrument,pool="wide"):
    parts=sorted(path.glob("shard_*of*"));check(bool(parts),"No returned numeric shards")
    allrows={};impl=set();replay=set();counts=set();numbers=set();digests={}
    for folder in parts:
        meta=op.read(folder/"identity.json");stamp=op.read(folder/"complete.json")
        check(meta["instrument"]==instrument and meta["pool"]==pool and op.sha(folder/"identity.json")==stamp["identity"],"Changed score identity")
        impl.add(meta["implementation"]);replay.add(meta["replay_sha256"]);counts.add(meta["shards"])
        check(meta["shard"] not in numbers,"Duplicate shard");numbers.add(meta["shard"])
        check(folder.name==f'shard_{meta["shard"]}of{meta["shards"]}',"Wrong shard name")
        segs={p.name:op.sha(p) for p in sorted(folder.glob("part_*.jsonl"))}
        check(segs==stamp["segments"],"Missing or changed segment");n=0
        for p in segs:
            with (folder/p).open("rb") as f:
                for line in f:
                    if not line.endswith(bytes([10])):break
                    row=json.loads(line);i=row["id"]
                    check(i not in allrows and row["identity"]==stamp["identity"],"Mixed or duplicate recording");allrows[i]=row;n+=1
        check(meta["assigned"]==stamp["assigned"]==stamp["measured"]==n,"Incomplete shard")
        digests[folder.name]=op.sha(folder/"complete.json")
    check(len(impl)==len(replay)==len(counts)==1 and numbers==set(range(1,1+next(iter(counts)))),"Missing or inconsistent shard")
    return allrows,impl.pop(),replay.pop(),digests
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",required=True,choices=op.STAGES);parser.add_argument("--shards",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True);args=parser.parse_args()
    refs,sources=local_reference(args.stage);rows,impl,replay,digests=remote_rows(args.shards,args.stage)
    check(rows.keys()==refs.keys() and len(refs)==SAMPLES,"Wrong full comparison population")
    limits={};failures={}
    for ident,row in rows.items():
        ref=refs[ident];check(row["audio_sha256"]==ref["audio_sha256"] and row["text"]==ref["text"],"Foreign audio or words on "+ident)
        bad=compare_one(args.stage,ref,row["result"],limits)
        if bad:failures[ident]=bad
    report=dict(instrument=args.stage,passed=not failures,compared=len(rows),different_rows=len(failures),failures=failures,largest_abs_difference=limits,
                implementation=impl,replay_sha256=replay,comparison_program_sha256=op.sha(Path(__file__)),remote_completions=digests,local_references=sources)
    with args.out.open("x",encoding="utf-8",newline="\n") as f:json.dump(report,f,indent=2,allow_nan=False);f.write("\n")
    print(f"{len(rows)-len(failures)}/{len(rows)} pass; decision file SHA-256 {op.sha(args.out)}");return int(bool(failures))
if __name__=="__main__":sys.exit(main())
