"""Render the three unamplified conditions for one registered preference checkpoint on the cluster."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from pool_scores import require,sha,read,jsonl,encode,publish

HEREDIR=Path(__file__).resolve().parent
from grid_requests import CHAIN, INPUT_PIN, PARENT, selected
def prepare_paths(repo):
    for sub in ("F5-TTS/src","experiments/emphasis_pool","experiments/emphasis_dpo"):
        sys.path.insert(0,str(repo/sub))
def source_identity(repo):
    paths = ["experiments/emphasis_scoring/" + name for name in ("render_export.py","grid_synthesis.py","grid_requests.py","pool_scores.py")]
    paths.extend(["experiments/emphasis_pool_long/generate_pool.py","experiments/emphasis_pool/emphasis_inference.py","experiments/emphasis_pool/emphasis_backbone.py","F5-TTS/src/f5_tts/model/modules.py","F5-TTS/src/f5_tts/model/utils.py","F5-TTS/src/f5_tts/model/dataset.py","F5-TTS/src/f5_tts/infer/utils_infer.py","F5-TTS/src/f5_tts/configs/F5TTS_v1_Base.yaml"])
    paths.extend(p.relative_to(repo).as_posix() for p in (repo/"F5-TTS/src/f5_tts/model").rglob("*.py"))
    return {name:sha(repo/name) for name in sorted(set(paths))}

def assert_import_roots(repo):
    expected=(repo/"F5-TTS/src").resolve()
    for name,module in sys.modules.copy().items():
        if name.startswith("f5_tts.") and getattr(module,"__file__",None):
            require(Path(module.__file__).resolve().is_relative_to(expected),"Foreign F5 module: "+name)
    for name in ("emphasis_inference","emphasis_backbone"):
        require(Path(sys.modules[name].__file__).resolve().parent==(repo/"experiments/emphasis_pool").resolve(),"Foreign standalone synthesis module")

def inputs(packet,esd,draws,checkpoint):
    from functools import lru_cache
    import torch
    import torchaudio
    from f5_tts.model.dataset import trim_silence
    from f5_tts.infer.utils_infer import chunk_text
    from emphasis_inference import word_spans
    require(sha(packet/"receipt.json")==INPUT_PIN,"Changed export grid")
    cert=read(packet/"receipt.json");require(sha(packet/"requests.jsonl")==cert["requests_sha256"],"Changed assignments")
    source=jsonl(packet/"requests.jsonl")
    rows=selected(source,draws,checkpoint)
    @lru_cache(maxsize=None)
    def duration(rel,digest,padding):
        path=(esd/rel).resolve();require(path.is_relative_to(esd.resolve()) and sha(path)==digest,"Incorrect ESD waveform")
        wav,rate=torchaudio.load(str(path));return (trim_silence(wav,rate).shape[-1]+rate*padding//1000)/rate
    verified={}
    ids=set()
    for r in rows:
        k=(r["voice"],r["slot"],r["emotion"],r["seed_offset"],r["role"],r["marker_guidance"])
        require(k not in ids and r["marker_guidance"] in (0,128) and r["pause_span"] is None and r["pause_budget_ms"]==0 and r["length_scale"]==1 and r["ctrl"]==[3,3,3],"Invalid condition")
        ids.add(k);spans=word_spans(r["text"]);span=r["emphasis_span"]
        require((span is None and r["role"]=="unmarked") or (span is not None and tuple(span)==spans[r["word_index"]] and r["role"] in ("usual","alternate")),"Incorrect target occurrence")
        ps=duration(r["prompt"],r["prompt_sha256"],50);ts=duration(r["target"],r["target_sha256"],0)
        require(ps==r["prompt_seconds"] and ts==r["target_seconds"] and ps+ts==r["total_seconds_budget"],"Held-out recording duration changed")
        text=chunk_text(r["text"],max_chars=int(len(r["prompt_text"].encode())/ps*(22-ps)));require(text==[r["text"]],"Text divides into multiple segments")
        digest=r["input_vector_sha256"];path=packet/"vectors"/(digest+".f32")
        if digest not in verified:
            require(digest in cert["vectors_sha256"] and sha(path)==digest and path.stat().st_size==4096,"Incorrect final emotion vector")
            arr=np.fromfile(path,dtype="<f4");require(arr.shape==(1024,) and np.isfinite(arr).all(),"Bad final vector");verified[digest]=arr
    require(len(verified)==180,"Missing final emotion vector")
    return rows,verified
def load_export(checkpoint,stamp,vocab):
    import torch
    from grid_synthesis import GridModel
    from emphasis_inference import read_vocabulary
    require(sha(checkpoint)==stamp["checkpoint_sha256"],"Wrong state weight bytes")
    saved=torch.load(checkpoint,map_location="cpu",mmap=True,weights_only=True);training=saved["training"]
    require(stamp["step"]==saved["step"] and training["mode"]=="emphasis" and training["smoke"] is False and saved["marker_schema"]==1,"Unexpected state header")
    if stamp["checkpoint_sha256"]==PARENT:
        require(saved["step"]==16000 and "preference" not in saved,"Wrong parity parent")
    else:
        require(training["stage"]=="flow_dpo" and training["parent_sha256"]==training["reference_sha256"]==PARENT and
                training["pairs_sha256"]==stamp["pair_tables"] and bool(stamp["pair_tables"]) and
                saved["preference"]["parent_sha256"]==PARENT,"Different preference-run provenance")
    model=GridModel(read_vocabulary(vocab));model.load_state_dict(saved["model_state_dict"],strict=True);return model.eval()
def render_one(model,vocoder,esd,row,vec):
    from emphasis_inference import render_clip
    from grid_synthesis import render_without_marker_guidance
    call = render_clip if row["marker_guidance"] == 128 else render_without_marker_guidance
    wave = call(model,vocoder,row,esd/row["prompt"],vec)
    require(len(wave)==row["output_samples"] and np.isfinite(wave).all(),"Wrong generated waveform")
    return wave

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True);parser.add_argument("--check",action="store_true");args=parser.parse_args()
    require(os.getenv("HF_HUB_OFFLINE")=="1" and os.getenv("TRANSFORMERS_OFFLINE")=="1","Expected offline inference")
    conf=read(args.config);repo=Path(conf["repo"]);prepare_paths(repo);import torch
    require((os.getenv("CUDA_VISIBLE_DEVICES")=="-1") if args.check else torch.cuda.is_available(),"Wrong device for this operation")
    checked=Path(conf["checked_export_sources"])
    require(sha(checked)==conf["checked_export_sources_sha256"] and source_identity(repo)==read(checked)["full_code"],"Export renderer or shared repository source differs from the CPU-tested implementation")
    esd=Path(conf["esd"]);packet=Path(conf["export_inputs"]);stamp=conf["state"];out=Path(conf["export_output"])
    forbidden=[repo,esd,packet,Path(conf["old_input"]),Path(conf["long_input"]),Path(conf["checkpoint"]).parent]
    require(not any(out.resolve().is_relative_to(p.resolve()) for p in forbidden),"Choose a dedicated output folder outside all inputs")
    draws=conf["draws"];require(draws in ([61],[61,62,63,64]),"Unsupported draw count")
    rows,vectors=inputs(packet,esd,draws,stamp["checkpoint_sha256"])
    model=load_export(Path(conf["checkpoint"]),stamp,Path(conf["vocab"]))
    assert_import_roots(repo)
    proof=dict(origin=CHAIN,role="supervised_parent" if stamp["checkpoint_sha256"]==PARENT else "preference_state",vocoder=dict(config="da9033922f969a47f0c160010226919e59f27761fd5066f3828d46de6650b0fc",weights="97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a"),checkpoint_sha256=stamp["checkpoint_sha256"],training_step=stamp["step"],pair_tables=stamp.get("pair_tables"),draws=draws,
               input_pin=INPUT_PIN,issued_sha256=sha(packet/"requests.jsonl"),code_sha256=source_identity(repo),vocab_sha256=sha(Path(conf["vocab"])),n=len(rows))
    if args.check:print(json.dumps(proof));return
    from emphasis_inference import load_offline_vocoder
    spec=importlib.util.spec_from_file_location("long_pool_commit",repo/"experiments/emphasis_pool_long/generate_pool.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    import f5_tts
    require(any(Path(p).resolve()==(repo/"F5-TTS/src/f5_tts").resolve() for p in f5_tts.__path__),"Wrong F5 code")
    proof.update(torch=str(torch.__version__),cuda=torch.version.cuda,card=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),cudnn=torch.backends.cudnn.version())
    mod.bind_output(out,proof)
    model=model.to("cuda").eval();vocoder=load_offline_vocoder("cuda")
    hashes={r["id"]:hashlib.sha256(encode(r)).hexdigest() for r in rows}
    start=time.monotonic()
    mod.generate_shard(out,rows,hashes,(1,1),len(rows),lambda r:render_one(model,vocoder,esd,r,vectors[r["input_vector_sha256"]]))
    verified=mod.committed_records(out/"generated_1of1.jsonl",set(hashes),hashes)
    require(set(verified)==set(hashes) and all(verified[r["id"]]["samples"]==r["output_samples"] for r in rows),"Incomplete or changed export")
    complete=dict(assigned=len(rows),run_sha256=sha(out/"run.json"),journal_sha256=sha(out/"generated_1of1.jsonl"),checkpoint_sha256=stamp["checkpoint_sha256"],export_inputs=INPUT_PIN)
    import soundfile as sf
    pcm_path=out/"samples_sha256.json"
    pcm={}
    for r in rows:
        path=out/(r["id"]+".wav")
        require(sha(path)==verified[r["id"]]["sha256"],"Changed rendered WAV")
        samples,rate=sf.read(path,dtype="float32",always_2d=True)
        require(rate==24000 and samples.shape==(r["output_samples"],1) and np.isfinite(samples).all(),"Wrong decoded samples")
        pcm[r["id"]]=hashlib.sha256(np.ascontiguousarray(samples,dtype="<f4").tobytes()).hexdigest()
    publish(pcm_path,pcm)
    complete["sample_table_sha256"]=sha(pcm_path)
    publish(out/"completed.json",complete)
    print(json.dumps(dict(**complete,elapsed_seconds=time.monotonic()-start)))
if __name__=="__main__":main()
