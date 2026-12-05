#!/usr/bin/env bash
# Execute one allocation in the pre-submitted chain. This file may be copied to Slurm's spool.
set -euo pipefail
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
if [[ $# != 6 ]]; then
  echo "Expected GROUP KEY RUN PARENT_CONFIG TABLE_RECEIPT WORK" >&2
  exit 2
fi
exec /nas/student/DavidFrank/envs/f5bw/bin/python -B - "$@" <<'PYTHON'
from contextlib import contextmanager
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

group,key=sys.argv[1:3]
run,parent,tables,work=map(lambda value:Path(value).resolve(),sys.argv[3:])
steps=("1800","3600","5400","7200","9000","10800","12600","13500")
order=("parent",*steps)
parent_hash="685f017cb526964692cbbf57d69cc1291bdda5f67305eaee3b59460192a78cef"
if ((key=="parent" and group not in ("parent","repair")) or (key in steps and group not in ("wait","gpu","cpu","repair"))
        or (key=="index" and group!="index") or key not in (*order,"index")):
    sys.exit("Invalid measurement key or allocation group.")
area=work/key
area.mkdir(exist_ok=True)
job_id=os.environ["SLURM_JOB_ID"]
if not job_id.isdigit():sys.exit("Expected numeric Slurm job ID")
log=work/"logs"/(os.environ["SLURM_JOB_NAME"]+"_"+job_id+".out")

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def read(path):
    return json.loads(path.read_bytes())

def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def store(path,value):
    raw=(json.dumps(value,sort_keys=True,ensure_ascii=False)+"\n").encode()
    temporary=path.with_name("."+path.name+"."+uuid.uuid4().hex)
    try:
        with temporary.open("xb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)

def receipt(stage,**values):
    return dict(key=key,group=group,stage=stage,job_id=job_id,log=str(log),time=now(),**values)

@contextmanager
def stage_lock(path):
    with path.open("ab") as stream:
        fcntl.flock(stream.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(),fcntl.LOCK_UN)

def refresh_collection(terminal_key):
    # A transport fault is reported independently of the frozen scientific outcome.
    # Each subsequent refresh reconstructs the full current collection, including prior keys.
    where=work/terminal_key
    try:
        scripts=globals().get("programs")
        if scripts is None or globals().get("plan",{}).get("hashes",{}).get(str(scripts/"export_index.py"))!=file_sha(scripts/"export_index.py"):
            raise RuntimeError("registered collection program unavailable or changed")
        p=subprocess.run([sys.executable,"-B",str(scripts/"export_index.py"),"--work",str(work),"--refresh-collection"],
                         env={**os.environ,"CUDA_VISIBLE_DEVICES":"-1"},check=False)
        if p.returncode:
            raise RuntimeError(f"collection refresh exited with {p.returncode}")
        status={"status":"published"}
    except (OSError,RuntimeError) as err:
        status={"status":"failed","detail":str(err),"log":str(log)}
        print("Collection refresh failed: "+str(err),file=sys.stderr,flush=True)
    store(where/"collection_status.json",dict(status,key=terminal_key,job_id=job_id,time=now()))

def persist(measurement):
    store(area/"measurement.json",measurement)
    refresh_collection(key)
    return measurement

def active(stage):
    store(area/"active_stage.json",receipt(stage,status="running"))
    print(f"{now()} {key} {stage}",flush=True)

def call(stage,cmd):
    active(stage)
    res=subprocess.run([str(x) for x in cmd],check=False)
    if res.returncode:
        raise RuntimeError(f"{stage} exited with code {res.returncode}; see {log}")

def copy_parent():
    dest=area/"config.json"
    if not dest.exists():
        tmp=dest.with_name(".parent."+uuid.uuid4().hex)
        try:
            with tmp.open("xb") as f:
                f.write(parent.read_bytes())
                f.flush()
                os.fsync(f.fileno())
            os.link(tmp,dest)
        finally:
            tmp.unlink(missing_ok=True)
    if parent.read_bytes()!=dest.read_bytes():raise ValueError("Parent configuration copy differs")
    return dest

def archive_path(conf):
    draws="_".join(str(n) for n in conf["draws"])
    return Path(conf["release_dir"])/"numeric_exports"/conf["state"]["checkpoint_sha256"]/("draws_"+draws)/"marked_words_and_render.tar.gz"

def accept_archive(config,path,source):
    conf=read(config)
    stamp=conf["state"]["checkpoint_sha256"]
    path=Path(path).resolve()
    if path!=archive_path(conf).resolve() or (key=="parent")!=(stamp==parent_hash):
        raise ValueError("Archive belongs to a different configuration")
    checked=verify_context(conf)
    if not checked or Path(checked["path"]).resolve()!=path or checked["sha256"]!=file_sha(path):
        raise ValueError("Archive failed registered configuration, render journal or checksum verification")
    return persist(receipt("archive",status="measured",archive=str(path),checkpoint_sha256=stamp,
        config_sha256=file_sha(config),size_bytes=path.stat().st_size,sha256=file_sha(path),source=source))

def missing(previous,expected):
    prior=work/previous
    if (prior/"measurement.json").exists():return
    prior.mkdir(exist_ok=True)
    activity=read(prior/"active_stage.json") if (prior/"active_stage.json").exists() else {}
    owner=activity.get("group")
    owner_done=owner and (prior/(owner+".json")).is_file() and read(prior/(owner+".json")).get("status")=="success"
    if owner==expected or (owner and not owner_done):
        stage=activity["stage"]
    else:
        stage=expected+" before recorded substage"
    store(prior/"measurement.json",dict(key=previous,status="failed",stage=stage,
        detail="Preceding allocation ended without a final measurement receipt",time=now(),
        job_id=activity.get("job_id") if stage==activity.get("stage") else None,
        log=activity.get("log") if stage==activity.get("stage") else None))
    refresh_collection(previous)

def prior_ok(required):
    ticket=area/(required+".json")
    if ticket.exists() and read(ticket)["status"]=="success":return
    recorded=read(area/"active_stage.json") if (area/"active_stage.json").exists() else {}
    stage=recorded.get("stage") if recorded.get("group")==required else required+" before recorded substage"
    # Preserve the last known substage even if Slurm killed the previous process before its trap.
    saved=persist(dict(key=key,status="failed",stage=stage,detail="Required allocation ended without success",
        job_id=recorded.get("job_id") if recorded.get("group")==required else None,
        log=recorded.get("log") if recorded.get("group")==required else None,time=now()))
    raise RuntimeError(saved["detail"]+": "+stage)

def register():
    call("wait and register",[sys.executable,"-B",programs/"export_watch.py","--run",run,"--parent-config",parent,
                              "--tables",tables,"--step",key,"--work",work])
    if (area/"registration_error.json").exists():raise ValueError("Registration has an outstanding technical error")
    got=read(area/"registration_status.json")
    config=area/"config.json"
    if got["status"]=="not_produced":
        persist(receipt("wait and register",status="not_produced",detail=got.get("detail",got.get("reason","Training ended before this export"))))
    elif got["status"]=="already_measured":
        active("verify existing archive")
        accept_archive(config,got["archive"],"previous single-export measurement")
    elif got["status"]=="ready":
        call("weight and request check",["bash",measure,config,"check"])
    else:raise ValueError("Unexpected registration status")

def parent_stages():
    active("verify parent configuration")
    config=copy_parent()
    path=archive_path(read(config))
    if path.exists():
        active("verify existing parent archive")
        accept_archive(config,path,"previous single-export measurement")
        return
    call("parent marked-word measurement",["bash",measure,config,"words","export"])
    call("pack parent word measurements",["bash",measure,config,"export-pack"])
    active("verify parent archive")
    accept_archive(config,path,"parent measurement")

def gpu_stages():
    config=area/"config.json"
    call("render",["bash",measure,config,"render"])
    for stage in ("detector","whisper","wavlm","audiojev"):
        call(stage,["bash",measure,config,stage,"export"])

def cpu_stages():
    config=area/"config.json"
    for stage in ("acoustics","words"):
        call(stage,["bash",measure,config,stage,"export"])
    call("pack state measurements",["bash",measure,config,"export-pack"])
    active("verify state archive")
    accept_archive(config,archive_path(read(config)),"state measurement")

def execute():
    if group=="index":
        for previous in order:
            missing(previous,"parent" if previous=="parent" else "cpu")
        call("write final archive list",[sys.executable,"-B",programs/"export_index.py","--work",work,"--write-list"])
        return
    if group=="wait":
        previous=order[order.index(key)-1]
        missing(previous,"parent" if previous=="parent" else "cpu")
    current=read(area/"measurement.json") if (area/"measurement.json").exists() else None
    if current and (current["status"]!="failed" or group!="repair"):
        return
    if group=="parent" or (group=="repair" and key=="parent"):
        parent_stages()
    elif group=="wait":
        register()
    elif group=="gpu":
        if (area/"registration_error.json").exists():raise ValueError("Registration has an outstanding technical error")
        prior_ok("wait")
        gpu_stages()
    elif group=="cpu":
        if (area/"registration_error.json").exists():raise ValueError("Registration has an outstanding technical error")
        prior_ok("gpu")
        cpu_stages()
    elif group=="repair":
        # Explicit recovery after the original chain has ended; native stage receipts handle completed shards.
        register()
        status=read(area/"registration_status.json")["status"]
        if status=="ready":
            gpu_stages()
            cpu_stages()

with stage_lock(area/"dispatcher.lock"):
    try:
        plan=read(work/"tickets/plan.json")
        if any(plan[k]!=str(p) for k,p in [("run",run),("parent_config",parent),("tables",tables),("work",work)]):
            raise ValueError("Foreign run, parent configuration, table receipt or workspace")
        cluster=Path(plan["cluster"])
        measure=cluster/"emphasis_score.sh"
        programs=cluster.parent/"experiments/emphasis_scoring"
        for filename,digest in plan["hashes"].items():
            if file_sha(Path(filename))!=digest:raise ValueError("Changed registered program or input: "+filename)
        sys.path.insert(0,str(programs))
        from export_index import verify_existing as verify_context
        execute()
        out=receipt(group,status="success")
        code=0
    except Exception as exc:
        previous=read(area/"active_stage.json") if (area/"active_stage.json").exists() else {}
        failed=previous.get("stage",group) if previous.get("job_id")==job_id else group
        out=receipt(failed,status="failed",detail=f"{type(exc).__name__}: {exc}")
        print(out["detail"],file=sys.stderr,flush=True)
        existing=read(area/"measurement.json") if (area/"measurement.json").is_file() else {}
        if key!="index" and (not existing or group=="repair"):
            persist(out)
        code=1
    attempts=area/"attempts"
    attempts.mkdir(exist_ok=True)
    store(attempts/(job_id+"-"+group+".json"),out)
    store(area/(group+".json"),out)
    sys.exit(code)
PYTHON
