"""Verify the numeric return of one checkpoint and list the complete or partial export series."""
import argparse
import contextlib
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile

PARENT = "685f017cb526964692cbbf57d69cc1291bdda5f67305eaee3b59460192a78cef"
STEPS = (*range(1800, 12601, 1800), 13500)
INSTRUMENTS = {"words", "detector", "whisper", "wavlm", "audiojev", "acoustics"}
RENDER = {"run.json", "completed.json", "generated_1of1.jsonl", "samples_sha256.json", "registration.json"}
HASH = re.compile("[0-9a-f]{64}")

def require(value, message):
    if not value:
        raise ValueError(message)

def read(path):
    return json.loads(path.read_bytes())

def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def verified_archive(archive, checkpoint_sha256, parent=False):
    archive = Path(archive)
    require(archive.is_file() and not archive.is_symlink() and HASH.fullmatch(checkpoint_sha256)
            and (checkpoint_sha256 == PARENT) == parent, "Missing archive or incorrect checkpoint role")
    prefix = ("export_returns", checkpoint_sha256)
    stages = {"words"} if parent else INSTRUMENTS
    files, docs, scores = {}, {}, {}
    manifests, render_rows = [], {}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = member.name
            require(member.isfile() and name not in files and member.size >= 0, "Invalid archive member")
            parts = PurePosixPath(name).parts
            require("/".join(parts) == name and not any(p in (".","..") or "\\" in p for p in parts), "Invalid member name")
            if name == "return_manifest.json":
                require(not manifests,"Repeated inner manifest")
            else:
                require(parts[:2] == prefix, "Foreign checkpoint in numeric archive")
                render = len(parts)==4 and parts[2]=="render" and parts[3] in RENDER
                scored = (len(parts)==6 and parts[2]=="scores" and parts[3] in stages and parts[4]=="shard_1of1"
                          and (parts[5] in ("identity.json","complete.json") or re.fullmatch(r"part_[A-Za-z0-9_]+\.jsonl",parts[5])))
                require(render or scored, "Non-numeric or unregistered archive member: "+name)
            with tar.extractfile(member) as stream:
                raw=stream.read()
            files[name]={"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}
            require(len(raw)==member.size,"Truncated archive member")
            if name=="return_manifest.json":
                manifests.append(json.loads(raw)["files"])
            elif parts[2]=="render":
                if parts[-1].endswith(".jsonl"):
                    for line in raw.splitlines():
                        r=json.loads(line)
                        require(r["id"] not in render_rows and HASH.fullmatch(r["sha256"]), "Invalid generation journal")
                        render_rows[r["id"]]=r["sha256"]
                else:
                    docs[parts[-1]]=json.loads(raw)
            else:
                stage=scores.setdefault(parts[3],{"rows":{},"segments":{}})
                if parts[-1].endswith(".json"):
                    stage[parts[-1]]=json.loads(raw)
                else:
                    stage["segments"][parts[-1]]=files[name]["sha256"]
                    for line in raw.splitlines(keepends=True):
                        if not line.endswith(b"\n"): continue  # interrupted last row is retried in the next segment
                        r=json.loads(line)
                        require(r["id"] not in stage["rows"],"Duplicate numerical score")
                        stage["rows"][r["id"]]=(r["audio_sha256"],r["identity"])
    files.pop("return_manifest.json",None)
    require(len(manifests)==1 and manifests[0]==files and set(scores)==stages, "Incomplete or damaged numerical archive")
    render_base="/".join((*prefix,"render",""))
    require({n.removeprefix(render_base) for n in files if n.startswith(render_base)}==RENDER,"Missing render evidence")
    run,done,reg=(docs[n] for n in ("run.json","completed.json","registration.json"))
    require(reg["checkpoint_sha256"]==run["checkpoint_sha256"]==done["checkpoint_sha256"]==checkpoint_sha256 and
            run["draws"]==[61] and run["training_step"]==reg["step"] and run["pair_tables"]==reg["pair_tables"] and
            ((reg["step"]==16000 and reg["pair_tables"] is None) if parent else (reg["step"] in STEPS and bool(reg["pair_tables"]))),
            "Wrong export registration")
    require(done["assigned"]==len(render_rows)==(900 if parent else 540) and
            all(done[key]==files[render_base+fname]["sha256"] for key,fname in
                (("journal_sha256","generated_1of1.jsonl"),("run_sha256","run.json"),("sample_table_sha256","samples_sha256.json"))),
            "Generation evidence changed")
    for stage,data in scores.items():
        meta,complete=data["identity.json"],data["complete.json"]
        identity=files["/".join((*prefix,"scores",stage,"shard_1of1","identity.json"))]["sha256"]
        require(meta["instrument"]==stage and meta["pool"]=="export" and meta["export"]==done and
                meta["shards"]==meta["shard"]==1 and meta["assigned"]==complete["assigned"]==complete["measured"]==
                len(data["rows"])==(360 if stage=="words" else len(render_rows)) and
                complete["identity"]==identity and complete["segments"]==data["segments"],"Incomplete instrument: "+stage)
        require(all(render_rows.get(i)==h and source==identity for i,(h,source) in data["rows"].items()),"Foreign audio or score identity")
        if stage=="words":
            suffixes=("_usual128","_alternate128") if parent else ("_usual0","_alternate0")
            require(set(data["rows"])=={i for i in render_rows if i.endswith(suffixes)},"Wrong marked-word assignments")
    return {"path":str(archive.resolve()),"sha256":file_hash(archive),"bytes":archive.stat().st_size,"step":reg["step"]}

def verify_existing(config):
    stamp=config["state"]["checkpoint_sha256"]
    require(config["draws"]==[61] and HASH.fullmatch(stamp),"Expected a registered first draw")
    f=Path(config["release_dir"])/"numeric_exports"/stamp/"draws_61/marked_words_and_render.tar.gz"
    if not f.exists():return None
    proof=verified_archive(f,stamp,parent=stamp==PARENT)
    require(proof["step"]==config["state"]["step"],"Existing archive belongs to another step")
    base="export_returns/"+stamp+"/render/"
    with tarfile.open(f,"r:gz") as tar:
        require(json.load(tar.extractfile(base+"registration.json"))==config["state"] and
                tar.extractfile(base+"completed.json").read()==(Path(config["export_output"])/"completed.json").read_bytes(),
                "Existing return does not match the issued configuration and renderer")
    return proof

def entry(work,key,final):
    folder=work/str(key)
    measure=folder/"measurement.json"
    active=folder/"active_stage.json"
    registration=folder/"registration_status.json"
    result={"key":key}
    try:
        if measure.is_file():
            status=read(measure)
            if status["status"]=="measured":
                f=Path(status["archive"])
                stamp=PARENT if key=="parent" else read(folder/"config.json")["state"]["checkpoint_sha256"]
                verified=verified_archive(f,stamp,parent=key=="parent")
                require(verified["step"]==(16000 if key=="parent" else key),"Wrong declared export update")
                for name,expected in (("sha256",verified["sha256"]),("size_bytes",verified["bytes"]),("checkpoint_sha256",stamp)):
                    if name in status: require(status[name]==expected,"Changed measurement receipt: "+name)
                if "config_sha256" in status:
                    require(status["config_sha256"]==file_hash(folder/"config.json"),"Changed registration file")
                if key!="parent" or (folder/"config.json").exists():
                    config=read(folder/"config.json")
                    require(verify_existing(config)==verified,"Archive not bound to issued config")
                return dict(result,status="measured",**verified)
            require(status["status"] in ("failed","not_produced"),"Unexpected terminal status")
            return dict(result,status=status["status"],stage=status.get("stage",""),detail=status.get("detail",status.get("reason","")))
        if registration.is_file():
            reg=read(registration)
            if reg["status"]=="not_produced":
                return dict(result,status="not_produced",stage="registration",detail=reg["reason"] if "reason" in reg else reg.get("detail",""))
            if reg["status"]=="failed":
                return dict(result,status="failed",stage="registration",detail=reg.get("reason",reg.get("detail","")))
        if (folder/"registration_error.json").exists():
            error=read(folder/"registration_error.json")
            return dict(result,status="failed",stage="registration",detail=error.get("detail",error.get("reason",str(error))))
        stage=read(active).get("stage","") if active.exists() else ""
        if final:
            return dict(result,status="failed",stage=stage or "no stage receipt",detail="Dependencies finished without a terminal receipt")
        return dict(result,status="in_progress" if stage else "pending",stage=stage)
    except (OSError,ValueError,TypeError,KeyError,EOFError,tarfile.TarError) as ex:
        return dict(result,status="failed",stage="verify numeric return",detail=str(ex))

def inventory(work,final):
    require(work.is_dir(),"Missing export-series folder")
    return {"final":final,"exports":[entry(work,key,final) for key in ("parent",*STEPS)]}

def write_final(work,report):
    with collection_lock(work):
        put_list(work/"export_index.json",report,work,immutable=True)

@contextlib.contextmanager
def collection_lock(work):
    # All production jobs run on Linux. Windows uses a byte lock for the local stand-in.
    with (work/"collection.lock").open("a+b") as lock:
        if os.name=="nt":
            import msvcrt
            if lock.seek(0,2)==0:
                lock.write(b" ");lock.flush()
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_LOCK,1)
            try:yield
            finally:
                lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
            try:yield
            finally:fcntl.flock(lock.fileno(),fcntl.LOCK_UN)

def put_archive(source,dest,size,digest,staging):
    if not dest.exists():
        try:
            os.link(source,dest)
        except OSError as exc:
            if exc.errno not in (errno.EXDEV,errno.EACCES,errno.EPERM,errno.ENOTSUP,errno.ENOSYS,errno.EMLINK,errno.EINVAL):
                raise
            with tempfile.NamedTemporaryFile(dir=staging,delete=False) as tmp:
                pending=Path(tmp.name)
            try:
                with source.open("rb") as src,pending.open("wb") as target:
                    shutil.copyfileobj(src,target);target.flush();os.fsync(target.fileno())
                require(pending.stat().st_size==size and file_hash(pending)==digest,"Copied archive differs")
                pending.chmod(0o644)
                os.replace(pending,dest)
            finally:pending.unlink(missing_ok=True)
    require(dest.is_file() and not dest.is_symlink() and dest.stat().st_size==size and file_hash(dest)==digest,
            "Damaged collection member: "+dest.name)
    return "hardlink" if os.path.samefile(source,dest) else "copy"

def put_list(path,data,staging,immutable=False):
    raw=(json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True)+"\n").encode()
    if path.exists():
        if path.read_bytes()==raw:return
        require(not immutable,"Conflicting final collection list")
    with tempfile.NamedTemporaryFile(dir=staging,delete=False) as tmp:
        pending=Path(tmp.name)
        tmp.write(raw);tmp.flush();os.fsync(tmp.fileno())
    try:
        pending.chmod(0o644)
        os.replace(pending,path)
    finally:pending.unlink(missing_ok=True)

def refresh_collection(work,final=False):
    with collection_lock(work):
        folder=work/"abholung"
        folder.mkdir(exist_ok=True)
        frozen=work/"export_index.json"
        closed=folder/"abschluss.json"
        require(not closed.exists() or frozen.is_file(),"Published final collection without its frozen index")
        final=final or frozen.exists()
        report=inventory(work,final)
        if frozen.exists():
            # A late refresh may verify the final result, but cannot reopen it or publish a changed receipt.
            put_list(frozen,report,work,immutable=True)
        entries=[]
        for row in report["exports"]:
            item=dict(row)
            if row["status"]=="measured":
                src=Path(row["path"])
                name=str(row["key"])+"_"+row["sha256"]+".tar.gz"
                item.update(local_file=name,checkpoint_sha256=read(work/str(row["key"])/"config.json")["state"]["checkpoint_sha256"],
                            transfer=put_archive(src,folder/name,row["bytes"],row["sha256"],work))
            entries.append(item)
        # There are no temporary files inside the publicly collected directory. All archives are durable first.
        if final:
            put_list(frozen,report,work,immutable=True)
        if closed.exists():
            put_list(closed,{"final":True,"exports":entries},work,immutable=True)
        put_list(folder/"stand.json",{"final":False,"exports":entries},work,immutable=closed.exists())
        if final:
            put_list(closed,{"final":True,"exports":entries},work,immutable=True)
        return report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--partial",action="store_true")
    mode.add_argument("--refresh-collection",action="store_true")
    mode.add_argument("--write-list",action="store_true")
    a=p.parse_args()
    summary=inventory(a.work,False) if a.partial else refresh_collection(a.work,final=a.write_list)
    print(json.dumps(summary,ensure_ascii=False,sort_keys=True))
