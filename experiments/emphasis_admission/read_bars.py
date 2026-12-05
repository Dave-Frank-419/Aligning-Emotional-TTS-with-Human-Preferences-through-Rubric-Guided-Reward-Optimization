"""Paired six-voice test and real-speech band reference."""
from collections import defaultdict
import csv
import math
import numpy as np
from admission_paths import STEP3
from score_pool import EMOTIONS, need as require
VOICES = (11, 13, 15, 16, 18, 20)
HERE = STEP3 / "grid"

def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:return list(csv.DictReader(stream))


def panel(path,acoustics,is_historical_parent=False):
    data=rows(path)
    if is_historical_parent:
        data=[r for r in data if r["training_step"]=="16000" and r["marker_guidance"] in ("0","128") and r["role"] in ("unmarked","usual","alternate")]
    values=rows(acoustics); ac={r["id"]:r for r in values}
    require(len(ac)==len(values) and {r["id"] for r in data}==set(ac),"Incomplete acoustics")
    require(len({r["checkpoint_sha256"] for r in data})==1,"Mixed checkpoints")
    result={}
    for r in data:
        a=ac[r["id"]]
        require(a["sha256"]==r["audio_sha256"] and r["assigned"]=="1","Modified or unassigned clip")
        require(r["marker_guidance"] in ("0","128") and r["role"] in ("alternate","usual","unmarked"),"Unknown condition")
        key=(int(r["speaker"]),int(r["slot"]),r["emotion"],int(r["seed_offset"]),r["role"],int(r["marker_guidance"]))
        require(key not in result and len(r["shared_input_sha256"])==64,"Duplicate or unbound clip")
        require(int(r["both_named"])==int(r["wavlm_named"]==r["emotion"]==r["adapter_named"]),"Wrong joint judge")
        for role in ("usual","alternate"):
            require(r["unique_top_"+role] in ("0","1"),"A missing detector verdict must be encoded as a failed hit")
        result[key]=dict(r,**{k:float(a[k]) for k in ("inside_db","alpha_db","level_db")})
    return result


def mean(xs):return float(np.mean(xs))


def median(xs):return float(np.median(xs))


def block_interval(keys,differences):
    by=defaultdict(list)
    for k,d in zip(keys,differences,strict=True):by[k[:2]].append(d)
    require(len({len(x) for x in by.values()})==1,"Unbalanced assigned speaker-sentence blocks")
    block_means=np.array([mean(by[k]) for k in sorted(by)])
    picks=np.random.default_rng(20261128).integers(0,len(by),(10000,len(by)))
    low,high=np.percentile(block_means[picks].mean(axis=1),[2.5,97.5])
    return dict(mean=mean(differences),low=float(low),high=float(high),requests=len(keys),blocks=len(by))


def read_bars(parent,child,voices,offsets,refs,pseudo_guided=False,*,word_range=None):
    roles=("alternate","usual","unmarked")
    slots=sorted({k[1] for k in parent})
    cells=[(v,s,e,d) for v in voices for s in slots for e in EMOTIONS for d in offsets]
    n=len(cells)
    def row(table,key,role,strength):
        return table[(*key,role,0 if role=="unmarked" else strength)]
    def hit(r,role):return int(r["unique_top_"+role])
    def snapshots(table,strength):
        return {(c,r):row(table,c,r,strength) for c in cells for r in roles}
    base=snapshots(parent,0); guided=snapshots(parent,128); state=snapshots(child,128 if pseudo_guided else 0)
    for k,x in base.items():
        ref=guided[k]; test=state[k]
        require(x["shared_input_sha256"]==ref["shared_input_sha256"]==test["shared_input_sha256"] and
                x["text"]==ref["text"]==test["text"] and
                all(x[j]==test[j]==ref[j] for j in ("usual_position","alternate_position","words")),"Compared different inputs")
    count=lambda t,r,word:sum(hit(t[c,r],word) for c in cells)
    U=count(base,"alternate","alternate");V=count(guided,"alternate","alternate")
    require(V>U, "The guided reference has no positive calibration")
    threshold=(U+V+1)//2
    g=(V-U)/(2*n)
    counts={r:count(state,r,r) for r in ("usual","alternate")}
    delta={r:block_interval(cells,[hit(state[c,r],r)-hit(base[c,r],r) for c in cells]) for r in counts}
    drift={}
    for emo in ("all",*EMOTIONS):
        part=[c for c in cells if emo=="all" or c[2]==emo]
        drift[emo]={r:mean([hit(state[c,"unmarked"],r)-hit(base[c,"unmarked"],r) for c in part]) for r in counts}
    def guards(snap,emo):
        rr=[v for (c,r),v in snap.items() if emo=="all" or c[2]==emo]
        errors=[int(r["word_errors"]) for r in rr if r["word_errors"] not in ("",None)]
        words=sum(int(r["words"]) for r in rr)
        require(len(errors)==len(rr) and words>0,"Incomplete word-error measurement")
        return dict(n=len(rr),both=sum(int(r["both_named"]) for r in rr),words=words,errors=sum(errors),
                    level=mean([r["level_db"] for r in rr]),detector_measured=sum(r["measured"]=="1" for r in rr))
    guard={}
    for e in ("all",*EMOTIONS):
        a,b=guards(state,e),guards(base,e)
        guard[e]=dict(state=a,start=b,both_delta=(a["both"]-b["both"])/a["n"],
                      wer_delta=a["errors"]/a["words"]-b["errors"]/b["words"],level_delta=a["level"]-b["level"])
    def band(snap,e,r):
        return median([median([snap[c,r]["inside_db"] for c in cells if c[2]==e and c[0]==v]) for v in voices])
    bands={}
    for e in EMOTIONS:
        real=median([median(refs[v,e]) for v in voices])
        bands[e]={}
        for role in roles:
            a=band(state,e,role); b=band(base,e,role); teacher=band(guided,e,role)
            bands[e][role]=dict(real=real,state=a,start=b,guided_start=teacher,delta_from_unrestricted_start=a-b,
                                signed_excess_over_pitch_comparator=a-teacher,
                                absolute_distance_growth=abs(a-real)-abs(teacher-real))
    alpha=lambda snap:median([snap[c,"usual"]["alpha_db"]-snap[c,"alternate"]["alpha_db"] for c in cells])
    return dict(requests_per_role=n,base_alternate=U,guided_alternate=V,minimum_alternate=threshold,
                bar1_requested_gain=g,own_counts=counts,marker_gain_intervals=delta,unmarked_drifts=drift,
                unmarked_counts={r:count(state,"unmarked",r) for r in counts},
                both_markers_same_context=sum(all(hit(state[c,r],r) for r in counts) for c in cells),
                guards=guard,band_by_emotion_and_role=bands,
                brightness_contrast_change_db=alpha(state)-alpha(base),
                bars=dict(effect=counts["alternate"]>=threshold and delta["alternate"]["low"]>0,
                          bound_to_request=all(abs(value)<(g/2 if e=="all" else g) for e,d in drift.items() for value in d.values())
                          and all(value["mean"]>0 for value in delta.values()),
                          emotion=all(guard[e]["both_delta"]>=-0.05-1e-12 for e in ("all","neutral")),
                          words=guard["all"]["wer_delta"]<=0.02+1e-12,
                          level=all(abs(guard[e]["level_delta"])<=1.0+1e-12 for e in EMOTIONS),
                          real_range=word_range["passed"] if word_range is not None else None,brightness="reported only",
                          band_historical_signed=all(d["signed_excess_over_pitch_comparator"]<=2+1e-12 for t in bands.values() for d in t.values()),
                          band_absolute_sensitivity=all(d["absolute_distance_growth"]<=2+1e-12 for t in bands.values() for d in t.values()),
                          random_orientation="not run"))


def reference():
    d=defaultdict(list)
    for r in rows(HERE/"real_band_reference.csv"):d[int(r["speaker"]),r["emotion"]].append(float(r["inside_db"]))
    require(len(d)==30 and all(len(v)==40 for v in d.values()),"Bad historical band reference")
    return d
