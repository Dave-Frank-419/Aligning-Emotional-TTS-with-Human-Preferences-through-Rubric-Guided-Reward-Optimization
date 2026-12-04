"""Read the NAS export's numeric returns into the registered per-clip evaluation format. No wave access."""
import argparse
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
from admission_paths import REVISION
import score_pool as op
from local_parity import authorize_folder
import compare_remote_parity as parity
import score_grid as grid

from grid_requests import CHAIN,INPUT_PIN,PARENT,selected
import json
def canonical_request_bytes(row):
    return json.dumps(row,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()+b"\n"

STAGES=("detector","whisper","wavlm","audiojev","acoustics")
def convert(records,clips,raw,stamp,step,render_dir):
    plan={r["id"]:r for r in records}
    ids=set(plan);op.need(all(g.keys()==ids for g in raw.values()) and clips.keys()==ids,"Incomplete committed instrument results")
    journals={};det={};ac={};wer={};wm={};jev={}
    for i,r in plan.items():
        rec=clips[i];path=str(render_dir/(i+".wav"))
        for stage in STAGES:
            rr=raw[stage][i];op.need(rr["audio_sha256"]==rec["sha256"] and rr["text"]==r["text"] and int(rr["word_index"])==r["word_index"],"Audio/transcript/word mismatch for "+i)
        journals[i]=dict(r,path=path,audio_sha256=rec["sha256"],checkpoint_sha256=stamp["checkpoint_sha256"],request_sha256=stamp["request_sha256"])
        x=lambda stage:raw[stage][i]["result"]
        det[i]=dict(x("detector"),text=r["text"],audio_sha256=rec["sha256"])
        a=x("acoustics");ac[i]=dict(id=i,sha256=rec["sha256"],level_db=a["level_db"],alpha_db=a["voiced_alpha_db"],inside_db=a["inside_db"])
        wer[path]=x("whisper");wl=x("wavlm");j=x("audiojev")
        if a["level_db"]>=-55:op.need(set(wl["scores"])==set(op.EMOTIONS),"Missing WavLM score");wm[path]=wl["scores"]
        else:op.need(wl==dict(scores={},status="below_level_floor"),"Unexpected WavLM verdict below historical floor")
        op.need(set(j["scores"])==set(op.EMOTIONS),"Missing five independent adapter scores");jev[path]=j["scores"]
    values=grid.measure(records,journals,det,ac,wer,wm,jev,stamp,grid.target_map(),training_step=step,strengths=(0,128) if stamp["checkpoint_sha256"]==PARENT else (0,))
    return values,list(ac.values())
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render",type=Path,required=True,help="Returned run.json, completed.json and generated_1of1.jsonl")
    parser.add_argument("--scores",type=Path,required=True,help="Returned folder with five instrument subdirectories")
    parser.add_argument("--parity",type=Path,required=True,help="Five passed reports from comparing the wide pool")
    parser.add_argument("--wide",type=Path,required=True);parser.add_argument("--parity-decision",type=Path)
    parser.add_argument("--checkpoint-sha256",required=True);parser.add_argument("--out",type=Path,required=True);a=parser.parse_args()
    packet=op.HERE/"export_inputs";render=a.render;run=op.read(render/"run.json");c=op.read(render/"completed.json")
    op.need(op.sha(packet/"receipt.json")==INPUT_PIN==c["export_inputs"]==run["input_pin"] and c["run_sha256"]==op.sha(render/"run.json"),"Invalid render proof")
    op.need(a.checkpoint_sha256==run["checkpoint_sha256"]==c["checkpoint_sha256"] and c["journal_sha256"]==op.sha(render/"generated_1of1.jsonl"),"Wrong journal or checkpoint")
    path=packet/"requests.jsonl";op.need(run["issued_sha256"]==op.read(packet/"receipt.json")["requests_sha256"]==op.sha(path),"Changed requests")
    op.need(run["origin"]==CHAIN and run["code_sha256"]==op.read(REVISION/"inputs/render_sources.json")["full_code"],"Wrong cluster chain or source")
    op.need(run["role"]==("supervised_parent" if a.checkpoint_sha256==PARENT else "preference_state"),"Wrong model role")
    op.need(c["sample_table_sha256"]==op.sha(render/"samples_sha256.json"),"Invalid sample-hash table")
    plan=selected(list(op.lines(path)),run["draws"],a.checkpoint_sha256);clips=op.keyed(op.lines(render/"generated_1of1.jsonl"),"id")
    op.need(run["draws"] in ([61],[61,62,63,64]) and len(plan)==len(clips)==len(op.keyed(plan,"id"))==c["assigned"]==(900 if a.checkpoint_sha256==PARENT else 540)*len(run["draws"]),"Wrong denominator")
    import hashlib
    for r in plan:
        j=clips[r["id"]];op.need(j["samples"]==r["output_samples"] and j["request_sha256"]==hashlib.sha256(canonical_request_bytes(r)).hexdigest(),"Changed request")
    data={};proof={}
    for stage in STAGES:
        decision=authorize_folder(stage,a.wide/stage,a.parity,a.parity_decision,a.scores/stage,"export")
        records,impl,replay,digests=parity.remote_rows(a.scores/stage,stage,pool="export")
        op.need(impl==decision["implementation"] and replay==decision["replay_sha256"],"Scores changed after release")
        for identity in (a.scores/stage).glob("shard_*/identity.json"):
            op.need(op.read(identity)["export"]==c,"Score was produced on another state")
        proof[stage]=dict(local_release=decision,completions=digests,implementation=impl,replay_sha256=replay,parity_sha256=op.sha(a.parity/(stage+".json")))
        data[stage]=records
    stamp=dict(checkpoint_sha256=a.checkpoint_sha256,request_sha256=op.sha(path),generated_manifest_sha256=c["journal_sha256"])
    # The registered numeric reader checks file identifiers and never opens these NAS-relative paths.
    values,ac=convert(plan,clips,data,stamp,run["training_step"],Path("NAS_EXPORT")/a.checkpoint_sha256)
    a.out.mkdir(parents=True,exist_ok=False)
    op.write_csv(a.out/"per_clip.csv",values,values[0]);op.write_csv(a.out/"acoustics.csv",ac,ac[0])
    op.dump(a.out/"receipt.json",dict(assigned=len(values),draws=run["draws"],step=run["training_step"],sources=proof,render=run,render_files={n:op.sha(render/n) for n in ("run.json","generated_1of1.jsonl","completed.json","samples_sha256.json")},**stamp,
        outputs={p:op.sha(a.out/p) for p in ("per_clip.csv","acoustics.csv")}))
    print(f"{len(values)} assigned. NAS_EXPORT names are logical, with WAVs retained on the NAS.")
if __name__=="__main__":main()
