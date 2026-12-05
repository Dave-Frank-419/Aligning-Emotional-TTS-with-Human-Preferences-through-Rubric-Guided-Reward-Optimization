"""Evaluate the registered emphasis criteria from two authenticated cluster returns."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
from admission_paths import SCORING, REVISION
import score_pool as op

from grid_requests import CHAIN,INPUT_PIN,PARENT,selected

import read_bars as rules
import marked_word_range as word_range
STAGES={"detector","whisper","wavlm","audiojev","acoustics"}
def bound_panel(tables,source,parity_dir,state):
    seal=op.read(tables/"receipt.json");r=op.read(source/"render/run.json");c=op.read(source/"render/completed.json")
    op.need(seal["render"]==r and r["origin"]==CHAIN,"Expected the registered cluster renderer")
    op.need(r["checkpoint_sha256"]==state["checkpoint_sha256"] and r["training_step"]==state["step"] and r["pair_tables"]==state["pair_tables"],"Different training registration")
    parent=r["checkpoint_sha256"]==PARENT
    op.need(r["role"]==("supervised_parent" if parent else "preference_state") and (r["training_step"]==16000 if parent else bool(r["pair_tables"])),"Wrong rendering role")
    op.need(r["code_sha256"]==op.read(REVISION/"inputs/render_sources.json")["full_code"],"Incorrect standalone sources")
    op.need(r["input_pin"]==INPUT_PIN==op.sha(SCORING/"export_inputs/receipt.json") and r["issued_sha256"]==op.sha(SCORING/"export_inputs/requests.jsonl"),"Incorrect grid packet")
    op.need(c["run_sha256"]==op.sha(source/"render/run.json") and seal["render_files"]=={k:op.sha(source/"render"/k) for k in ("run.json","generated_1of1.jsonl","completed.json","samples_sha256.json")},"Mixed render manifest/journal")
    op.need(seal["outputs"]=={name:op.sha(tables/name) for name in ("per_clip.csv","acoustics.csv")},"Edited numeric tables")
    op.need(set(seal["sources"])==STAGES,"Missing score chain")
    for stage,x in seal["sources"].items():
        approved=parity_dir/(stage+".json");release=op.read(approved)
        op.need(x["parity_sha256"]==op.sha(approved) and x["implementation"]==release["implementation"] and x["replay_sha256"]==release["replay_sha256"] and release["instrument"]==stage and x["local_release"]["strict"]==release["passed"] and (release["passed"] is True or bool(x["local_release"]["author_decision_sha256"])) and release["compared"]==1440,"Different instrument replay/parity")
    # A missing spectral functional cannot be imputed from the detector or an emotion verdict.
    absent=[(r["id"],k) for r in op.rows(tables/"acoustics.csv") for k in ("inside_db","alpha_db","level_db") if r.get(k) in ("",None)]
    if absent:
        op.dump(tables/"unavailable_acoustics.json",dict(assigned=seal["assigned"],missing=absent,decision="incomplete acoustic guard; keep every assigned clip"))
        raise ValueError("Incomplete acoustic guard; all assigned rows and missing IDs are retained in "+str(tables))
    data=rules.panel(tables/"per_clip.csv",tables/"acoustics.csv")
    wanted=selected(list(op.lines(SCORING/"export_inputs/requests.jsonl")),r["draws"],state["checkpoint_sha256"])
    keys={(v["speaker"],v["slot"],v["emotion"],v["seed_offset"],v["role"],int(v["marker_guidance"])):v for v in wanted}
    op.need(set(data)==set(keys) and int(c["assigned"])==len(data)==r["n"]==seal["assigned"],"Incorrect role/draw/cell denominator")
    for k,item in data.items():
        w=keys[k];op.need(item["id"]==w["id"] and item["text"]==w["text"] and item["checkpoint_sha256"]==r["checkpoint_sha256"],"Wrong recording for condition")
    return r,seal,data
def common(a,b,sa,sb):
    for k in ("origin","vocoder","vocab_sha256","code_sha256","issued_sha256","input_pin","card","torch","cuda","capability","cudnn"):
        op.need(a[k]==b[k] and a[k] not in ("",None,{},[]),"Different cluster rendering identity: "+k)
    op.need(a["origin"]==CHAIN and a["role"]=="supervised_parent" and a["checkpoint_sha256"]==PARENT and b["role"]=="preference_state" and b["checkpoint_sha256"]!=PARENT,"Invalid baseline or state source")
    op.need(set(b["draws"])<=set(a["draws"]),"Missing parent draw")
    for st in STAGES:
        for key in ("parity_sha256","implementation","replay_sha256"):
            op.need(sa["sources"][st][key]==sb["sources"][st][key],"Comparisons have different "+st+" "+key)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","state","registration","wide","parity","out"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--parity-decision",type=Path)
    p.add_argument("--parent-words", type=Path, help="Separately unpacked parent's scores/words directory")
    a=p.parse_args()
    op.need(os.getenv("CUDA_VISIBLE_DEVICES")=="-1","Local reading is CPU-only")
    state=op.read(a.registration);stamps=[dict(checkpoint_sha256=PARENT,step=16000,pair_tables=None),state]
    op.need(state["checkpoint_sha256"]!=PARENT and bool(state["pair_tables"]),"Expected registered preference state")
    a.out.mkdir(parents=True,exist_ok=False)
    panels=[]
    for typ,src,stamp in zip(("parent","state"),(a.parent,a.state),stamps,strict=True):
        folder=a.out/typ
        subprocess.run([sys.executable,"-B",str(HERE/"read_cluster_return.py"),"--render",str(src/"render"),"--scores",str(src/"scores"),"--wide",str(a.wide),"--parity",str(a.parity),*(["--parity-decision",str(a.parity_decision)] if a.parity_decision else []),"--checkpoint-sha256",stamp["checkpoint_sha256"],"--out",str(folder)],check=True)
        panels.append(bound_panel(folder,src,a.parity,stamp))
    (p,sp,u),(b,sb,v)=panels;common(p,b,sp,sb)
    bounds,norms=word_range.reference_tables()
    parent_words,pp=word_range.authenticated_words(
        a.parent, a.parent_words or a.parent/"scores/words", a.wide, a.parity,
        a.parity_decision, sp, u, bounds, norms)
    state_words,ps=word_range.authenticated_words(
        a.state, a.state/"scores/words", a.wide, a.parity,
        a.parity_decision, sb, v, bounds, norms)
    op.need(pp["release"]==ps["release"], "Different released parent and export word instruments")
    reading=word_range.compare(parent_words,state_words)
    reading.update(reader_sha256=op.sha(word_range.__file__), parent_source=pp, state_source=ps)
    result=rules.read_bars(u,v,rules.VOICES,b["draws"],rules.reference(),word_range=reading)
    result["marked_word_real_range"]=reading
    op.need(result["requests_per_role"]==180*len(b["draws"]),"Wrong final denominator")
    op.dump(a.out/"bars.json",dict(result=result,registered_state=op.sha(a.registration),parity_decision=op.sha(a.parity_decision) if a.parity_decision else None,comparison="cluster parent and preference state",draws=b["draws"],reader=op.sha(__file__),original_criteria=op.sha(rules.__file__),parents=[op.sha(a.out/name/"receipt.json") for name in ("parent","state")]))
if __name__=="__main__":main()
