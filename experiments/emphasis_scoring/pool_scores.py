"""Derives scoring inputs from the two sealed pool generators; one durable numeric row per recorded WAV."""
import argparse
from collections import Counter
import csv
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

PIN="8830a42cc131c43fcdf8170d39a40ed2c1409103025bb649c5da403d60681bca"
OLD_REQUESTS="49e780a4bf6489fd61c7524a4bfb1c6c7ed03fa50c06fe6f6c953706446a834f"
ASSET_PIN="72df47663112fda0ce0c8e6a31ce6fe49ab3f9ba09e0857fca32f64bd5ef9eff"
TERM=bytes([10])
HERE=Path(__file__).resolve().parent
SOURCES=("pool_scores.py","instruments.py","word_acoustics.py")


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def encode(row):
    return json.dumps(row,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()+TERM


def jsonl(path):
    with path.open("rb") as f:return [json.loads(line) for line in f]


def read(path):
    return json.loads(path.read_bytes())


def publish(path,row):
    data=encode(row)
    if path.exists():require(path.read_bytes()==data,"Conflicting immutable receipt: "+str(path))
    else:
        import tempfile
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+".",suffix=".part",delete=False) as f:
            if os.name=="posix":os.fchmod(f.fileno(),0o644)
            f.write(data);f.flush();os.fsync(f.fileno());pending=f.name
        os.replace(pending,path)


def get_runtime():
    packages=("torch","torchaudio","transformers","peft","audiojev-inference","opensmile","soundfile","librosa",
              "numba","numpy","scipy","pandas","huggingface_hub","safetensors","tokenizers","torchcodec","soxr")
    versions={}
    for p in packages:
        try:versions[p]=importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:pass
    return dict(python=platform.python_version(),packages=versions)


def checked_asset_path(root,relative,group):
    """Allow a pinned snapshot member to resolve to its own Hugging Face model's blob store."""
    name=Path(relative)
    require(not name.is_absolute() and ".." not in name.parts,"Invalid asset relative path")
    path=(root/name).resolve()
    if path.is_relative_to(root):return path
    snapshots={"asr":("models--openai--whisper-base","e37978b90ca9030d5170a5c07aadb050351a65bb"),
               "shared_detector_alignment":("models--openai--whisper-small.en","e8727524f962ee844a7319d92be39ac1bd25655a")}
    pin=snapshots.get(group)
    require(pin is not None and (root.parent.parent.name,root.name)==pin and root.parent.name=="snapshots"
            and path.parent==root.parent.parent/"blobs" and len(path.name) in (40,64)
            and all(c in "0123456789abcdef" for c in path.name),"Asset outside the registered model snapshot or its own blob store")
    return path

def assets(instrument,conf):
    from instruments import REQUIRES
    manifest=Path(conf["assets_csv"])
    require(sha(manifest)==ASSET_PIN,"Wrong measurement asset inventory")
    with manifest.open(newline="",encoding="utf-8-sig") as f:rows=list(csv.DictReader(f))
    verified={}
    for group in REQUIRES[instrument]:
        base=Path(conf["roots"][group]).resolve()
        files=[r for r in rows if r["group"]==group]
        require(files,"Missing instrument asset group")
        for r in files:
            path=checked_asset_path(base,r["file"],group)
            require(path.stat().st_size==int(r["bytes"]) and sha(path)==r["sha256"],
                    "Changed or missing model input: "+group+"/"+r["file"])
            verified[group+"/"+r["file"]]=r["sha256"]
    return verified


def open_replay(conf):
    package=Path(conf["long_input"])/"bundle"
    old=Path(conf["old_input"])
    dest=Path(conf["release_dir"]).resolve()
    require(not any(dest.is_relative_to(p.resolve()) for p in (old,package.parent,HERE.parents[1])),"Scoring outputs belong beside the sealed pools and outside the repository")
    program=HERE.parent/"emphasis_pool_long/compare_pool_replay.py"
    require(sha(package/"bundle_receipt.json")==PIN and read(package/"bundle_receipt.json")["replay_verifier_sha256"]==sha(program),
            "Wrong replay reader or generator release")
    output=Path(conf["release_dir"])/"replay.json"
    if not output.exists():
        output.parent.mkdir(exist_ok=True,parents=True)
        cmd=[sys.executable,"-B",str(program),"--old-requests",str(old/"bundle/requests.jsonl"),"--old-output",str(old/"generated"),
             "--new-output",str(package.parent/"generated"),"--bundle",str(package),"--receipt-sha256",PIN,"--report",str(output)]
        subprocess.run(cmd,check=True)
    rep=read(output)
    require(rep.get("execution",{}).get("reader_sha256")==sha(program) and rep["execution"]["approved_receipt_sha256"]==PIN
            and rep["provenance"]["receipt_sha256"]==PIN and rep["replay"]["compared"]==1440 and rep["replay"]["assigned"]==1440,
            "Incomplete replay report")
    for name,pool,size in (("historical",old,1440),("new",package.parent,17280)):
        scan=rep[name]
        require(not scan["problems"] and scan["verified_wavs"]==scan["assigned"]==scan["journal_rows"]==size,"Invalid WAV census")
        require(rep["provenance"]["old_run_sha256" if name=="historical" else "new_run_sha256"]==sha(pool/"generated/run.json"),"Changed generator")
        for name2,digest in scan["journal_sha256"].items():
            require(sha(pool/"generated"/name2)==digest,"Changed generation journal")
    if rep["passed"] is not True:
        filename=conf.get("replay_decision")
        require(filename and rep["replay"]["different_samples"]>0,"A valid explained numerical difference is required")
        d=read(Path(filename))
        require(d["replay_sha256"]==sha(output) and d["accept_scoring"] is True and d["explanation"].strip() and d["source"].strip(),
                "Unexplained sample difference")
    else:require(rep["replay"]["different_samples"]==0,"Contradictory parity")
    return output


def roster(conf,kind):
    old=kind=="wide"
    pool=Path(conf["old_input"] if old else conf["long_input"])
    requests=pool/"bundle/requests.jsonl"
    require(sha(requests)==(OLD_REQUESTS if old else read(pool/"bundle/bundle_receipt.json")["files"]["requests.jsonl"]),"Wrong request bytes")
    count=2 if old else 6
    journals={}
    for j in range(1,count+1):
        for r in jsonl(pool/f"generated/generated_{j}of{count}.jsonl"):
            require(r["id"] not in journals,"Repeated journal row");journals[r["id"]]=r
    specs=jsonl(requests)
    require(len(specs)==len(journals)==(1440 if old else 17280) and {r["id"] for r in specs}==set(journals),"Incomplete or mixed roster")
    out=[]
    for r in specs:
        ident=r["id"]
        require(ident.isascii() and all(c.isalnum() or c in "_-" for c in ident),"Invalid clip name")
        j=journals[ident];left,right=r["emphasis_span"]
        require(r["text"][left:right].casefold()==r["target_word"].casefold(),"Changed target word")
        out.append(dict(id=ident,path=str((pool/"generated"/(ident+".wav")).resolve()),audio_sha256=j["sha256"],samples=j["samples"],
                        voice=r["voice"],emotion=r["emotion"],sentence=r["sentence"],text=r["text"],target_word=r["target_word"],
                        char_start=left,char_end=right,word_index=r["word_index"]))
    return out


def export_roster(conf):
    from grid_requests import CHAIN, INPUT_PIN, PARENT, selected
    state=conf["state"];output=Path(conf["export_output"]);packet=Path(conf["export_inputs"])
    require(sha(packet/"receipt.json")==INPUT_PIN,"Different export request packet")
    cert=read(packet/"receipt.json");issued=packet/"requests.jsonl"
    require(sha(issued)==cert["requests_sha256"],"Changed assignments")
    receipt=read(output/"completed.json");run=read(output/"run.json");journal=output/"generated_1of1.jsonl"
    require(receipt["run_sha256"]==sha(output/"run.json") and receipt["journal_sha256"]==sha(journal) and
            receipt["export_inputs"]==run["input_pin"]==INPUT_PIN and receipt["checkpoint_sha256"]==run["checkpoint_sha256"]==state["checkpoint_sha256"]
            and run["training_step"]==state["step"] and run["issued_sha256"]==sha(issued) and run["draws"]==conf["draws"],"Wrong export identity")
    require(run["origin"]==CHAIN,"Wrong render chain")
    rows=selected(jsonl(issued),run["draws"],state["checkpoint_sha256"])
    clips=jsonl(journal);ids={r["id"]:r for r in clips}
    require(run["draws"] in ([61],[61,62,63,64]) and len(rows)==len(ids)==len(clips)==receipt["assigned"]==(900 if state["checkpoint_sha256"]==PARENT else 540)*len(run["draws"]),"Incomplete export")
    require({r["id"] for r in rows}==set(ids),"Substituted export recording")
    for r in rows:
        rec=ids[r["id"]]
        require(rec["request_sha256"]==hashlib.sha256(encode(r)).hexdigest() and rec["samples"]==r["output_samples"],"Mixed export and request")
        r.update(path=str((output/(r["id"]+".wav")).resolve()),audio_sha256=rec["sha256"],samples=rec["samples"])
    return rows,receipt


def restore(folder,expected,identity):
    previous={}
    for segment in sorted(folder.glob("part_*.jsonl")):
        with segment.open("rb") as f:
            for line in f:
                # A preemption can leave only the final line unfinished. A new segment retries its recording.
                if not line.endswith(TERM):break
                row=json.loads(line); ident=row["id"]
                require(row["identity"]==identity and ident in expected and ident not in previous and
                        row["audio_sha256"]==expected[ident],"Duplicate or foreign restored score")
                previous[ident]=row
    return previous


def score_records(folder,records,metadata,callback_factory):
    folder.mkdir(parents=True,exist_ok=True)
    publish(folder/"identity.json",metadata)
    identity=sha(folder/"identity.json")
    expected={r["id"]:r["audio_sha256"] for r in records}
    require(len(expected)==len(records),"Duplicate assigned ID")
    past=restore(folder,expected,identity)
    rest=[r for r in records if r["id"] not in past]
    if rest:
        callback=callback_factory()
        stamp=time.time_ns()
        with (folder/f"part_{stamp}.jsonl").open("xb",buffering=0) as writer:
            for r in rest:
                require(sha(Path(r["path"]))==r["audio_sha256"],"WAV checksum changed before reading")
                result=callback(r)
                require(sha(Path(r["path"]))==r["audio_sha256"],"WAV checksum changed during reading")
                row=dict(id=r["id"],audio_sha256=r["audio_sha256"],identity=identity,
                         text=r["text"],word_index=r["word_index"],result=result)
                writer.write(encode(row));os.fsync(writer.fileno())
    done=restore(folder,expected,identity);require(done.keys()==expected.keys(),"Incomplete result")
    segments={p.name:sha(p) for p in sorted(folder.glob("part_*.jsonl"))}
    publish(folder/"complete.json",dict(identity=identity,assigned=len(expected),measured=len(done),segments=segments))
    return len(done)


def assert_wide_instrument(folder, stage, implementation, replay):
    chunks=sorted(folder.glob("shard_*of*"));seen=set();assigned=0;total=None
    require(chunks,"The comparison instrument has not completed its wide run")
    for path in chunks:
        meta=read(path/"identity.json");done=read(path/"complete.json")
        require(done["identity"]==sha(path/"identity.json") and meta["instrument"]==stage and meta["pool"]=="wide"
                and meta["implementation"]==implementation and meta["replay_sha256"]==replay,
                "Wide and current instruments differ in code, models, runtime, card family or replay")
        if total is None:total=meta["shards"]
        require(meta["shards"]==total and meta["shard"] not in seen and path.name==f'shard_{meta["shard"]}of{total}',
                "Inconsistent wide instrument shards")
        require(done["assigned"]==done["measured"]==meta["assigned"] and
                done["segments"]=={p.name:sha(p) for p in path.glob("part_*.jsonl")},"Unfinished wide instrument")
        seen.add(meta["shard"]);assigned+=done["assigned"]
    require(seen==set(range(1,total+1)) and assigned==1440,"Incomplete wide instrument census")

def preflight(args):
    from instruments import FACTORIES
    conf=read(args.config)
    replay=open_replay(conf)
    if args.stage=="replay":return None
    require(args.stage in FACTORIES and 1<=args.shard<=args.shards<=6,"Bad instrument or shard")
    roots=assets(args.stage,conf)
    package_digests={n:sha(HERE/n) for n in SOURCES}
    if args.stage=="wavlm":package_digests["score_wavlm_judge.py"]=sha(HERE.parents[1]/"scripts/score_wavlm_judge.py")
    device="cpu"
    if args.stage in ("whisper","wavlm","audiojev","detector"):
        import torch
        require(torch.cuda.is_available(),"Missing GPU for model inference")
        # Model identity is bound to the hardware family without binding a shard to one physical card.
        device=torch.cuda.get_device_name()
    else:require(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","CPU stage must hide CUDA")
    if args.stage=="wavlm":package_digests["dataset.py"]=sha(HERE.parents[1]/"F5-TTS/src/f5_tts/model/dataset.py")
    runtime=get_runtime()
    runtime["hardware"]=device
    if device!="cpu":runtime.update(cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),capability=torch.cuda.get_device_capability())
    implementation=hashlib.sha256(encode(dict(code=package_digests,models=roots,runtime=runtime))).hexdigest()
    roster_name=args.pool
    base=Path(conf["release_dir"])
    if roster_name in ("long","export"):
        # Wide scores establish the comparison device/software. Local analysis independently
        # reproduces the numerical parity verdict when the returned tables are read.
        assert_wide_instrument(base/"scores"/"wide"/args.stage,args.stage,implementation,sha(replay))
    if roster_name=="export":
        require(args.stage!="words","Word-range measures apply to the two target roles of the pool; the export uses grid measurement bars")
        records,export_proof=export_roster(conf)
    else:records=roster(conf,roster_name)
    subset=records[args.shard-1::args.shards]
    bank=base/"scores"/roster_name
    if roster_name=="export":bank=bank/conf["state"]["checkpoint_sha256"][:16]/("draws_"+"_".join(map(str,conf["draws"])))
    folder=bank/args.stage/f"shard_{args.shard}of{args.shards}"
    meta=dict(instrument=args.stage,pool=roster_name,shard=args.shard,shards=args.shards,assigned=len(subset),replay_sha256=sha(replay),
              code_sha256=package_digests,asset_sha256=roots,implementation=implementation,runtime=runtime,device=device,
              generated_requests_sha256=OLD_REQUESTS if roster_name=="wide" else read(Path(conf["long_input"])/"bundle/bundle_receipt.json")["files"]["requests.jsonl"])
    if roster_name=="export":meta.update(export=export_proof,generated_requests_sha256=sha(Path(conf["export_inputs"])/"requests.jsonl"))
    def factory():
        score=FACTORIES[args.stage](conf["roots"])
        if roster_name!="export" or args.stage!="wavlm":return score
        # The registered page abstains on clips below -55 dBFS and keeps the assigned recording.
        def guarded(row):
            import math
            import numpy as np
            import soundfile as sf
            y,_=sf.read(row["path"],dtype="float64",always_2d=True)
            rms=float(np.sqrt(np.mean(y.mean(1)**2)))
            if 20*math.log10(max(rms,1e-10)) < -55:return {"scores":{},"status":"below_level_floor"}
            return score(row)
        return guarded
    return folder,subset,meta,factory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--stage",choices=("replay","whisper","detector","audiojev","wavlm","acoustics","words"),required=True)
    parser.add_argument("--pool",choices=("wide","long","export"),default="wide")
    parser.add_argument("--shard",type=int,default=1);parser.add_argument("--shards",type=int,default=1)
    args=parser.parse_args()
    require(os.environ.get("HF_HUB_OFFLINE")=="1" and os.environ.get("TRANSFORMERS_OFFLINE")=="1","Offline runtime required")
    # The author schedules replay once before parallel scoring; each scorer rechecks its immutable inputs.
    job=preflight(args)
    if job is None:return
    folder,records,meta,callback=job
    folder.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (folder/"writer.lock").open("ab") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=time.monotonic();n=score_records(folder,records,meta,callback)
        publish(folder/f"visit_{time.time_ns()}.json",dict(utc=datetime.now(timezone.utc).isoformat(),seconds=time.monotonic()-start,count=n))
    print("Completed",n,"of",len(records),"recordings")


if __name__=="__main__":main()
