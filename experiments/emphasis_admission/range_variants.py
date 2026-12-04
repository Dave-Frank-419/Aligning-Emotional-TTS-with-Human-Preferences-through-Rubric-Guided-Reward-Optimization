"""Count every assigned crossed slot under the three fixed conditions and the issued work-package B choices."""
import csv
import hashlib
import itertools
import gzip
import io
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from admission_paths import STEP3
import range_calibration as analyse
B=STEP3/"word_range"
V=B/"variants"
SPLITS=("fit","monitor")
VOICES=(11,13,15,16,18,20)
EMOTIONS=("neutral","angry","happy","sad","surprise")
METRICS=analyse.METRICS
SCOPES=analyse.SCOPES
JOINT=("joint95_complete","joint95_assigned","sensitivity95_fixed_norm_complete","sensitivity95_fixed_norm_assigned")
BASE=("baseline",*METRICS,"upper_only","pyin_abstains")
RULES=("ohne_akustische_grenze",*(s+"/"+rule for s in SCOPES for rule in (*BASE,*JOINT)),"drei_obergrenzen_je_emotion")
NAMES={"baseline":"vier zweiseitige Einzelgrenzen","sm_relative_st":"openSMILE allein","pyin_relative_st":"pYIN allein","level_over_rest_db":"Wortpegel allein","lexical_duration_ratio":"relative Wortdauer allein","upper_only":"vier Obergrenzen","pyin_abstains":"vier Einzelgrenzen mit erlaubter pYIN-Enthaltung","joint95_complete":"gemeinsam, satzgetrennte Dauernorm, 95 % der vollständig Messbaren","joint95_assigned":"gemeinsam, satzgetrennte Dauernorm, 95 % der Zugewiesenen","sensitivity95_fixed_norm_complete":"gemeinsam, bisherige Dauernorm, 95 % der vollständig Messbaren","sensitivity95_fixed_norm_assigned":"gemeinsam, bisherige Dauernorm, 95 % der Zugewiesenen","ohne_akustische_grenze":"ohne akustische Grenze","drei_obergrenzen_je_emotion":"drei obere Grenzen je Emotion"}
FIXED=("both_marked_words","zero_word_errors","both_emotions")

def need(ok,message):
    if not ok: raise ValueError(message)
def read(path):
    with path.open(encoding="utf-8-sig",newline="") as s:return list(csv.DictReader(s))
def digest(path):
    with path.open("rb") as s:return hashlib.file_digest(s,"sha256").hexdigest()
def js(path):return json.loads(path.read_bytes())
def valid_digest(x):return isinstance(x,str) and re.fullmatch(r"[a-f0-9]{64}",x) is not None
def write_csv(path,rows):
    with path.open("x",encoding="utf-8",newline="") as s:
        w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
def number(v):
    if v in ("",None):return None
    if isinstance(v,bool) or not math.isfinite(float(v)):raise ValueError("Invalid numeric acoustic value")
    return float(v)
def flag(x):
    if x in (True,"True",1,"1"):return True
    if x in (False,"False",0,"0"):return False
    raise ValueError("Missing or invalid fixed verdict")
def title(rule):
    if "/" not in rule:return NAMES[rule]
    s,k=rule.split("/")
    return ("Stimme und Emotion" if s==SCOPES[0] else "Emotion über sechs Stimmen")+", "+NAMES[k]

class Frozen:
    def __init__(self):
        checks={B/"real_quantiles.csv":"cfcdc4bae12065bfd5f4849f1649ddc015e9b5c37e18d3c1e12cb948b7b50231",V/"receipt.json":"2a904e9b05092584eca773deaf6b68ebf383823fd068d75adc08c91a77bbb532",V/"three_upper/calibration_receipt.json":"766017f706f252e73ec155a01bab89fbc52a37ad1f1b8c598b0784ef37d47cde"}
        meta=js(V/"receipt.json"); three=js(V/"three_upper/calibration_receipt.json")
        for path in (V/"analyse.py",V/"calibration.csv",V/"scales.csv",B/"inputs_receipt.json"):checks[path]=meta[path.name]
        checks[V/"three_upper/deployment_bounds.csv"]=three["bounds_sha256"]
        checks[B/"lexical_norms.csv"]=three["lexical_norms.csv"]
        need(all(digest(p)==h for p,h in checks.items()),"Changed acoustic bounds or lexical normalisation")
        self.pins={str(p.relative_to(B)):h for p,h in checks.items()}
        self.norm=analyse.real_norms()
        self.legacy_norm={(int(r["voice"]),r["target_word"]):float(r["median_relative_duration"]) for r in read(B/"lexical_norms.csv")}
        self.quant={(r["scope"],int(r["voice"]),r["emotion"],r["measure"]):(float(r["p2_5"]),float(r["p97_5"])) for r in read(B/"real_quantiles.csv") if int(r["measurable"])>=2}
        self.scale={(int(r["fold"]),r["lexical"],r["scope"],int(r["voice"]),r["emotion"],r["metric"]):(float(r["median"]),float(r["interquartile_range"])) for r in read(V/"scales.csv")}
        if digest(B/"labelled_real_measures.csv")!=meta["labelled_real_measures.csv"]:raise ValueError("Changed real calibration rows")
        # Recover values never materialised in the lazy historical table for an unobserved (fold, voice).
        # Rebuild the very same training-only scale, checking every already stored value on these six speakers.
        import numpy as np
        real=read(B/"labelled_real_measures.csv")
        for fold in range(5):
            fit=[r for r in real if analyse.fold(r["sentence"]) not in (fold,(fold+1)%5)]
            for method in ("new_words_only","fixed_lexical_reference"):
                pools=defaultdict(list)
                for r in fit:
                    voice=int(r["voice"]);emotion=r["emotion"]
                    for metric in METRICS:
                        value=number(r[metric])
                        if method=="new_words_only" and metric==METRICS[3]:
                            norm=self.norm(voice,r["target_word"],fold);raw=number(r["relative_duration"])
                            value=raw/norm if norm and raw is not None else None
                        if value is not None and voice in VOICES:
                            pools[(voice,emotion,metric)].append(value);pools[(0,emotion,metric)].append(value)
                for scope,v,e,m in itertools.product(SCOPES,VOICES,EMOTIONS,METRICS):
                    key=(fold,method,scope,v,e,m)
                    found=None
                    for donor in ((v,0) if scope==SCOPES[0] else (0,)):
                        vals=pools[donor,e,m]
                        if len(vals)>=12:
                            lo,mid,hi=map(float,np.percentile(vals,[25,50,75]))
                            if hi-lo>1e-8:found=(mid,hi-lo);break
                    if key in self.scale:
                        if self.scale[key]!=found:raise ValueError("Reconstructed historical scale disagrees: "+str(key))
                    elif found is not None:self.scale[key]=found
        self.cut={(int(r["fold"]),r["scope"],r["rule"]):number(r["threshold"]) for r in read(V/"calibration.csv")}
        self.three={r["emotion"]:{m:float(r[m]) for m in (METRICS[0],METRICS[2],METRICS[3])} for r in read(V/"three_upper/deployment_bounds.csv")}
    def clip(self,rec,check_norm=True):
        e,v=rec["emotion"],int(rec["voice"]);f=analyse.fold(rec["sentence"])
        word=rec["target_word"];raw=number(rec["relative_duration"]);legacy=self.legacy_norm.get((v,word));values={k:number(rec[k]) for k in METRICS}
        expected=raw/legacy if raw is not None and legacy else None
        if check_norm:
            actual=values[METRICS[3]]
            need((actual is None and expected is None) or (actual is not None and expected is not None and math.isclose(actual,expected,rel_tol=1e-10,abs_tol=1e-12)),"Foreign lexical duration for "+str(rec.get("id","")))
        result={"ohne_akustische_grenze":("inside",False)}
        norm=self.norm(v,word,f);separate=raw/norm if norm and raw is not None else None
        for scope in SCOPES:
            states={}
            for m,x in values.items():
                bounds=self.quant.get((scope,v if scope==SCOPES[0] else 0,e,m))
                states[m]="missing" if x is None or bounds is None else "below" if x<bounds[0] else "above" if x>bounds[1] else "inside"
            for rule,val in analyse.bounds_decisions({"pyin_relative_st":"" if values[METRICS[1]] is None else values[METRICS[1]]},states).items():result[scope+"/"+rule]=val
            for method in ("new_words_only","fixed_lexical_reference"):
                vals=dict(values)
                if method=="new_words_only":vals[METRICS[3]]=separate
                z=[]
                for m,x in vals.items():
                    scale=self.scale.get((f,method,scope,v,e,m))
                    # The historic investigation emitted scale rows lazily. Under pooled bounds the same
                    # estimated centre and width apply to every voice for a given emotion and fold.
                    if scope==SCOPES[1] and scale is None:
                        scale=next((self.scale[(f,method,scope,w,e,m)] for w in VOICES if (f,method,scope,w,e,m) in self.scale),None)
                    if scale and x is not None:z.append(abs(x-scale[0])/scale[1])
                for pop in ("complete","assigned"):
                    rule=("joint95_" if method=="new_words_only" else "sensitivity95_fixed_norm_")+pop
                    k=self.cut[(f,scope,rule)]
                    state="missing" if len(z)!=4 else "no_finite_calibration" if k is None else "inside" if max(z)<=k else "outside"
                    result[scope+"/"+rule]=(state,False)
        trip=self.three[e]
        status="missing" if any(values[m] is None for m in trip) else "outside" if any(values[m]>b for m,b in trip.items()) else "inside"
        result["drei_obergrenzen_je_emotion"]=(status,values[METRICS[1]] is None)
        need(result.keys()==set(RULES),"Incomplete set of published range variants")
        return [result[k] for k in RULES]

def calculate(admission_dir,out_dir,*,roster,word_records,proof,mode="scientific"):
    need(mode in ("scientific","synthetic"),"Unknown operating mode")
    a=Path(admission_dir);out=Path(out_dir)
    slots_file=a/"assigned_slots.csv"
    need(digest(slots_file)==proof.get("assigned_slots_sha256"),"Crossed-slot table changed after admission")
    need(valid_digest(proof.get("generation_replay_sha256")) and valid_digest(proof.get("words",{}).get("implementation")),"No bound measurement or replay identity")
    roster=list(roster);R={r["id"]:r for r in roster}
    need(len(roster)==len(R)==17280 and R.keys()==word_records.keys(),"Expected all 17,280 pool requests and word records")
    frozen=Frozen();verdicts={};groups=defaultdict(lambda:defaultdict(dict));clip_states=defaultdict(Counter)
    for i,rec in R.items():
        w=word_records[i];word=w["result"]
        need(w.get("id")==i and valid_digest(rec["audio_sha256"]) and w["audio_sha256"]==rec["audio_sha256"] and w["text"]==word["text"]==rec["text"] and int(w["word_index"])==int(word["word_index"])==rec["word_index"] and word["target_word"]==rec["target_word"],"WAV, word position or text mismatch: "+i)
        if "id" in word:need(word["id"]==i,"Wrong inner word ID")
        for key in ("audio_sha256","voice","emotion","sentence"):
            if key in word:need(str(word[key])==str(rec[key]),"Wrong inner "+key+" for "+i)
        key=(rec["split"],int(rec["voice"]),rec["emotion"],int(rec["sentence"]))
        d=int(rec["seed_offset"]);side=rec["role"]
        need(side in ("a","b") and d not in groups[key][side] and rec["split"] in SPLITS and int(rec["voice"]) in VOICES and rec["emotion"] in EMOTIONS,"Invalid role, draw or cell: "+i)
        groups[key][side][d]=i
        vs=frozen.clip(dict(word,**{k:rec[k] for k in ("id","voice","emotion","sentence") if k not in word}))
        verdicts[i]=vs
        for rule,(status,abstains) in zip(RULES,vs):
            c=clip_states[key[:3]+(rule,)];c[status]+=1;c["pyin_abstains"]+=abstains
    expected={};needed_draws={85,86,87,88}
    for key,sides in groups.items():
        need(set(sides)=={"a","b"} and all(set(sides[k])==needed_draws for k in sides),"Expected two targets and four draws per target")
        for i,j in itertools.product(sides["a"].values(),sides["b"].values()):
            need((i,j) not in expected,"Repeated assigned slot");expected[(i,j)]=key[:3]
    need(len(groups)==2160 and len(expected)==34560,"Incomplete crossed pool")
    tallies=defaultdict(Counter);passed_members=defaultdict(set);fixed_counts=defaultdict(Counter)
    slots=read(slots_file)
    for slot in slots:
        i,j=slot["first"],slot["second"];group=expected.pop((i,j),None)
        need(group==(slot["split"],int(slot["voice"]),slot["emotion"]),"Wrong cell, duplicate or unissued slot")
        a_req,b_req=R[i],R[j]
        need(int(slot["sentence"])==int(a_req["sentence"])==int(b_req["sentence"]) and int(slot["first_draw"])==int(a_req["seed_offset"]) and int(slot["second_draw"])==int(b_req["seed_offset"]),"Changed sentence or draw")
        flags=[flag(slot[k]) for k in FIXED];passed=all(flags)
        need(passed==flag(slot["passed_before_real_range"]),"Inconsistent fixed-guard conjunction")
        g=fixed_counts[group];g["assigned"]+=1;g["all_fixed"]+=passed
        for k,ok in zip(FIXED,flags):g[k]+=ok
        bad=next((k for k,ok in zip(FIXED,flags) if not ok),"none");need(slot["first_failed"]==bad,"Invalid first failing condition")
        g["first_fails_"+bad]+=1
        for rule,x,y in zip(RULES,verdicts[i],verdicts[j]):
            states={x[0],y[0]}
            status=next((z for z in ("missing","no_finite_calibration","outside") if z in states),"inside")
            k=group+(rule,);c=tallies[k];c[status]+=1;c["only_range_pass"]+=status=="inside";c["pyin_abstains"]+=x[1] or y[1]
            if passed:
                c["fixed_"+status]+=1
                if status=="inside":passed_members[k].update((i,j))
    need(not expected and len(slots)==34560,"Missing assigned crossed slots")
    expected_groups=set(itertools.product(SPLITS,VOICES,EMOTIONS))
    need(set(fixed_counts)==expected_groups,"Missing split/voice/emotion group")
    need(all(fixed_counts[g]["assigned"]==(960 if g[0]=="fit" else 192) for g in expected_groups),"Wrong denominator by voice/emotion/split")
    nfit={r:sum(tallies[("fit",v,e,r)]["fixed_inside"] for v in VOICES for e in EMOTIONS) for r in RULES}
    rows=[];fixed_rows=[];summary=[]
    for group in sorted(expected_groups):
        split,v,e=group;fixed=fixed_counts[group]
        fixed_rows.append(dict(split=split,voice=v,emotion=e,assigned=fixed["assigned"],**{k:fixed[k] for k in (*FIXED,"all_fixed",*("first_fails_"+q for q in (*FIXED,"none")))}))
        for rule in RULES:
            k=group+(rule,);c=tallies[k];cl=clip_states[k]
            need(sum(c[s] for s in ("inside","missing","no_finite_calibration","outside"))==fixed["assigned"],"Slot verdicts do not exhaust denominator")
            n=nfit[rule];ad=c["fixed_inside"]
            rows.append(dict(split=split,voice=v,emotion=e,rule=rule,assigned_slots=fixed["assigned"],assigned_clips=fixed["assigned"]//2,range_passing_clips=cl["inside"],range_missing_clips=cl["missing"],no_finite_cut_clips=cl["no_finite_calibration"],optional_pyin_abstention_clips=cl["pyin_abstains"],both_in_range_slots=c["only_range_pass"],fixed_three_pass=fixed["all_fixed"],admitted_slots=ad,distinct_clips_in_admitted_slots=len(passed_members[k]),fixed_but_outside=c["fixed_outside"],fixed_but_missing=c["fixed_missing"],fixed_but_no_finite_cut=c["fixed_no_finite_calibration"],slots_with_optional_pyin_abstention=c["pyin_abstains"],total_fit_slots=n,expected_draws_per_admitted_slot=(270000/n if n>=20 and split=="fit" and ad else 0 if split=="monitor" else None),expected_group_training_draws=(270000*ad/n if n>=20 and split=="fit" else 0 if split=="monitor" else None)))
    for rule in RULES:
        use=[r for r in rows if r["rule"]==rule];t=nfit[rule];v=sum(r["admitted_slots"] for r in use if r["split"]=="monitor")
        summary.append(dict(rule=rule,name=title(rule),fitting_assigned=28800,monitor_assigned=5760,fitting_admitted=t,monitor_admitted=v,draws_per_fitting_slot=270000/t if t>=20 else None,draws_per_monitor_slot=0,
                            fitting_possible_full_batch=(t>=20),uses_under_each_direction_per_fitting_slot=270000/t if t>=20 else None))
    result=dict(mode=mode,instrument_implementation=proof["words"]["implementation"],generation_replay_sha256=proof["generation_replay_sha256"],assigned_slots_sha256=proof["assigned_slots_sha256"],calibration_pins=frozen.pins,variants=summary,cells=rows,fixed_conditions=fixed_rows,assigned={"clips":17280,"fit_slots":28800,"monitor_slots":5760,"voice_emotion_split_cells":60},slot_draw_budget=270000)
    need(not out.exists() or not list(out.iterdir()),"Use an empty dedicated variants directory")
    out.mkdir(exist_ok=True,parents=True)
    write_csv(out/"varianten_zellen.csv",rows);write_csv(out/"feste_bedingungen.csv",fixed_rows)
    # Compact per-clip evidence keeps every option open until the author identifies one by hash.
    registry=io.StringIO(newline="");writer=csv.writer(registry,lineterminator="\n")
    writer.writerow(("id","audio_sha256","outcomes"))
    marks={"inside":"I","outside":"O","missing":"M","no_finite_calibration":"C"}
    for i in sorted(R):
        writer.writerow((i,R[i]["audio_sha256"],"".join(marks[v[0]] for v in verdicts[i])))
    registry_path=out/"clip_urteile.csv.gz"
    with registry_path.open("xb") as target,gzip.GzipFile(filename="",mode="wb",fileobj=target,mtime=0) as zipped:
        zipped.write(registry.getvalue().encode("utf-8"))
    result["clip_register"]={"file":registry_path.name,"sha256":digest(registry_path),"rows":len(R),"column_order":RULES,"encoding":marks}
    (out/"varianten.json").write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    lines=["## Zulassungsregeln pro Paarplatz","Alle drei festen Bedingungen müssen für beide markierten Aufnahmen erfüllt sein. Von 17.280 Aufnahmen sind 28.800 Trainings- und 5.760 Monitorplätze durch das Kreuzen der vier Ziehungen zugewiesen. Die Nenner bleiben gleich. Bei 20 Plätzen je Update ergeben sich 270.000 Ziehungen ausschließlich aus den zugelassenen Trainingsplätzen. Ein gezogener Platz geht in beiden Richtungen in den Paarverlust ein. Für weniger als 20 Plätze kann das festgelegte Rezept keinen vollen Batch ziehen.",
        "| Akustische Zusatzregel | Training / 28.800 | Monitor / 5.760 | Ziehungen je Trainingsplatz |","|---|---:|---:|---:|"]
    if mode=="synthetic":lines.insert(1,"**Technischer Test mit simulierten Messwerten.**")
    for row in summary:
        exp=row["draws_per_fitting_slot"];lines.append(f"| {row['name']} | {row['fitting_admitted']} | {row['monitor_admitted']} | "+(f"{exp:.2f}" if exp is not None else "kein voller Batch")+" |")
    lines+=["","[Alle Stimmen und Emotionen, beide Splits, die vollständigen Nenner und Messausfälle](varianten_zellen.csv) · [Drei feste Bedingungen einzeln und gemeinsam](feste_bedingungen.csv)"]
    # Keep one decision sheet while making each of the 30 groups and all alternatives visible in the text.
    bycell={(r["split"],r["voice"],r["emotion"],r["rule"]):r["admitted_slots"] for r in rows}
    lines.extend(["","### Alle Zulassungszahlen nach Stimme und Emotion","","Jede Zelle zeigt zugelassene Trainingsplätze / zugelassene Monitorplätze. Je Stimme und Emotion sind 960 / 192 Paarplätze zugewiesen. Die drei Tabellen enthalten dieselben Stimmen und Emotionen."])
    for start in range(0,len(RULES),8):
        chunk=RULES[start:start+8]
        lines.extend(["","<details>","<summary>Grenzen "+str(start+1)+" bis "+str(start+len(chunk))+"</summary>",""])
        for j,k in enumerate(chunk,start+1):lines.append(f"- {j}. {title(k)}")
        lines+=["","| Stimme | Emotion | "+" | ".join(str(j) for j in range(start+1,start+len(chunk)+1))+" |","|---|---|"+"---:|"*len(chunk)]
        for v,e in itertools.product(VOICES,EMOTIONS):lines.append(f"| {v:04d} | {e} | "+" | ".join(f"{bycell['fit',v,e,k]} / {bycell['monitor',v,e,k]}" for k in chunk)+" |")
        lines+=["","</details>"]
    (out/"varianten.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return result
