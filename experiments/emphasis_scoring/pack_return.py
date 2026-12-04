"""Pack the numeric return and generation evidence. Select individual files; never traverse the waveform directories."""
import argparse,hashlib,gzip,io,json,os,tarfile,tempfile
from pathlib import Path
from pool_scores import read,sha,open_replay,require
STAGES=("detector","whisper","wavlm","audiojev","acoustics","words")
RENDER_DOCS=("run.json","completed.json","generated_1of1.jsonl","samples_sha256.json")
def collect(conf):
    base=Path(conf["release_dir"]);replay=open_replay(conf);audit=read(replay);files={"replay.json":replay}
    def add(name,path):
        require(name not in files and path.is_file() and not path.is_symlink() and path.suffix in (".json",".jsonl"),"Missing or invalid numerical return "+name)
        files[name]=path
    for role,root,label in (("new",conf["long_input"],"generation"),("historical",conf["old_input"],"wide_generation")):
        d=Path(root)/"generated";add(label+"/run.json",d/"run.json")
        for fname,digest in audit[role]["journal_sha256"].items():
            require(Path(fname).name==fname and fname.startswith("generated_") and fname.endswith(".jsonl") and sha(d/fname)==digest,"Incorrect generation journal")
            add(label+"/"+fname,d/fname)
    h=conf["state"]["checkpoint_sha256"];render=Path(conf["export_output"]);key="export_returns/"+h
    completion=read(render/"completed.json");run=read(render/"run.json")
    require(run["checkpoint_sha256"]==completion["checkpoint_sha256"]==h and run["draws"]==conf["draws"] and completion["run_sha256"]==sha(render/"run.json") and completion["journal_sha256"]==sha(render/"generated_1of1.jsonl") and completion["sample_table_sha256"]==sha(render/"samples_sha256.json"),"Invalid rendered output identity")
    for f in RENDER_DOCS:add(key+"/render/"+f,render/f)
    jobs=[(pool,st,base/"scores"/pool/st,"scores/"+pool+"/"+st,1440 if pool=="wide" else 17280) for pool in ("wide","long") for st in STAGES]
    export=base/"scores/export"/h[:16]/("draws_"+"_".join(map(str,conf["draws"])))
    jobs.extend(("export",st,export/st,key+"/scores/"+st,completion["assigned"]) for st in STAGES if st!="words")
    for pool,stage,path,prefix,count in jobs:
        chunks=sorted(path.glob("shard_*of*"));seen=set();ids=set();total=None;observed=0
        for d in chunks:
            meta=read(d/"identity.json");done=read(d/"complete.json")
            require(meta["instrument"]==stage and meta["pool"]==pool and meta["replay_sha256"]==sha(replay) and done["identity"]==sha(d/"identity.json"),"Unbound instrument "+stage)
            if pool=="export":require(meta["export"]==completion,"Foreign rendered checkpoint")
            if total is None:total=meta["shards"]
            i=meta["shard"];require(meta["shards"]==total and i not in seen and d.name==f"shard_{i}of{total}","Inconsistent instrument shards")
            seen.add(i);observed+=meta["assigned"]
            require(meta["assigned"]==done["assigned"]==done["measured"] and done["segments"]=={p.name:sha(p) for p in d.glob("part_*.jsonl")},"Unfinished score table")
            n=0
            for file in sorted(done["segments"]):
                with (d/file).open("rb") as stream:
                    for raw in stream:
                        if not raw.endswith(b"\n"):break
                        r=json.loads(raw);ident=r["id"]
                        require(ident not in ids and r["identity"]==done["identity"],"Mixed or duplicate numerical result")
                        ids.add(ident);n+=1
            require(n==done["measured"],"Missing score rows in returned segments")
            for f in ("identity.json","complete.json",*done["segments"]):
                require(Path(f).name==f,"Invalid segment name")
                add(prefix+"/"+d.name+"/"+f,d/f)
            for visit in sorted(d.glob("visit_*.json")):add(prefix+"/"+d.name+"/"+visit.name,visit)
        require(total is not None and seen==set(range(1,total+1)) and observed==count,"Missing score shards for "+stage)
    return files
def package(files,out):
    manifest={"files":{name:{"bytes":p.stat().st_size,"sha256":sha(p)} for name,p in sorted(files.items())}}
    payload=(json.dumps(manifest,sort_keys=True,allow_nan=False)+"\n").encode()
    if out.exists():
        with tarfile.open(out,"r:gz") as existing:
            require(set(existing.getnames())==set(files)|{"return_manifest.json"} and existing.extractfile("return_manifest.json").read()==payload,"Existing return is for different files")
            for name,meta in manifest["files"].items():require(hashlib.file_digest(existing.extractfile(name),"sha256").hexdigest()==meta["sha256"],"Existing archive is damaged")
        return
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent,prefix=".return_",delete=False) as tmp:partial=Path(tmp.name)
    try:
        with partial.open("wb") as stream,gzip.GzipFile(filename="",fileobj=stream,mode="wb",mtime=0) as zipped,tarfile.open(fileobj=zipped,mode="w") as tar:
            for name,p in sorted(files.items()):
                member=tarfile.TarInfo(name);member.size=manifest["files"][name]["bytes"]
                with p.open("rb") as src:tar.addfile(member,src)
            m=tarfile.TarInfo("return_manifest.json");m.size=len(payload);tar.addfile(m,io.BytesIO(payload))
        with tarfile.open(partial,"r:gz") as verify:
            for name,meta in manifest["files"].items():require(hashlib.file_digest(verify.extractfile(name),"sha256").hexdigest()==meta["sha256"],"Source changed while packing: "+name)
        if os.name=="posix":partial.chmod(0o644)
        os.link(partial,out)
    finally:partial.unlink(missing_ok=True)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--config",type=Path,required=True);a=p.parse_args()
    require(os.getenv("CUDA_VISIBLE_DEVICES")=="-1","Numeric packaging uses CPU only")
    conf=read(a.config);files=collect(conf);out=Path(conf["release_dir"])/"returned_scores.tar.gz"
    package(files,out);print(json.dumps(dict(path=str(out),members=len(files)+1,bytes=out.stat().st_size,sha256=sha(out))))
if __name__=="__main__":main()
