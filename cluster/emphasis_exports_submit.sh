#!/usr/bin/env bash
# Register the complete serial measurement chain from a login shell.
set -euo pipefail
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1
if [[ $# != 4 ]]; then
  echo "Usage: bash emphasis_exports_submit.sh RUN PARENT_CONFIG TABLE_RECEIPT WORK" >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
exec /nas/student/DavidFrank/envs/f5bw/bin/python -B - "$here" "$@" <<'PYTHON'
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

cluster, run, parent, tables, work = map(lambda value: Path(value).resolve(), sys.argv[1:])
steps = (1800, 3600, 5400, 7200, 9000, 10800, 12600, 13500)
stages = cluster / "emphasis_export_stages.sh"
programs = cluster.parent / "experiments" / "emphasis_scoring"
if not run.is_dir() or not parent.is_file() or not tables.is_file():
    sys.exit("Missing training directory, registered parent config, or admitted table receipt.")
config = json.loads(parent.read_bytes())
protected = (run.parents[1], parent.parent, cluster.parent)
if any(work == root or root in work.parents for root in protected) or work in run.parents:
    sys.exit("Measurement workspace overlaps the training, configuration, or code tree.")
if work.exists() and not (work/"tickets/plan.json").exists() and any(p.name not in ("logs","tickets") for p in work.iterdir()):
    sys.exit("Choose a fresh workspace for this submission.")
work.mkdir(parents=True, exist_ok=True)
tickets = work / "tickets"
tickets.mkdir(exist_ok=True)
(work / "logs").mkdir(exist_ok=True)

def digest(path):
    with path.open("rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()

def once(path, row):
    """Publish without replacement on the shared filesystem; an incomplete temp is never a ticket."""
    if path.exists():
        return False
    tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex)
    try:
        with tmp.open("xb") as file:
            file.write((json.dumps(row, sort_keys=True) + "\n").encode())
            file.flush()
            os.fsync(file.fileno())
        try:
            os.link(tmp, path)
            return True
        except FileExistsError:
            return False
    finally:
        tmp.unlink(missing_ok=True)

def read(path):
    return json.loads(path.read_bytes())

manual_parent_hash = "685f017cb526964692cbbf57d69cc1291bdda5f67305eaee3b59460192a78cef"
if config["state"] != dict(checkpoint_sha256=manual_parent_hash,step=16000,pair_tables=None) or config["draws"] != [61]:
    sys.exit("Wrong supervised parent configuration")
if read(tables).get("accepted_directed_table_receipt_sha256") != "d4bfb7987fa7e59a95883d85fde6f40f25c7b8b29946f075e50a81c0ce1a02df":
    sys.exit("Changed admitted table receipt")
registered = [cluster/"emphasis_exports_submit.sh", stages, cluster/"emphasis_score.sh",
              programs/"export_watch.py", programs/"export_index.py", programs/"export_words.py", parent, tables]
plan = {"run": str(run), "parent_config": str(parent), "tables": str(tables), "work": str(work),
        "cluster": str(cluster), "steps": list(steps), "hashes": {str(p): digest(p) for p in registered}}
plan_file = tickets / "plan.json"
if not once(plan_file, plan) and read(plan_file) != plan:
    sys.exit("This work directory belongs to another submission or a changed program.")
stamp = digest(plan_file)[:12]
user = os.environ["USER"]

def invoke(argv):
    return subprocess.run(argv, capture_output=True, text=True, check=False)

def observed(name, since):
    # A name contains the immutable plan identity. Match the complete name and allocation id.
    # An empty live queue alone cannot distinguish a completed job from a never accepted one.
    live = invoke(["squeue", "-h", "-u", user, "--name", name, "-o", "%i|%j"])
    hist = invoke(["sacct", "-n", "-P", "-X", "-u", user, "-S", since, "--name", name,
                   "--format=JobIDRaw,JobName%64,State"])
    result = set()
    for proc in (live, hist):
        if proc.returncode != 0:
            continue
        for line in proc.stdout.splitlines():
            fields = [f.strip() for f in line.split("|")]
            if len(fields) >= 2 and fields[1] == name and re.fullmatch(r"[1-9][0-9]*", fields[0]):
                result.add(fields[0])
    return result

def finished(job_id, evidence):
    # On a delayed restart an old allocation can already have disappeared from Slurm's
    # dependency window. Prefer afterany while it is listed; omit it only on positive completion evidence.
    live = invoke(["squeue", "-h", "-u", user, "-o", "%i"])
    if live.returncode != 0 or job_id in live.stdout.split():
        return False
    if evidence.is_file():
        return True
    hist = invoke(["sacct", "-n", "-P", "-X", "-j", job_id, "--format=JobIDRaw,State"])
    terminal = {"BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
                "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "SPECIAL_EXIT", "TIMEOUT"}
    for line in hist.stdout.splitlines() if hist.returncode == 0 else ():
        fields = line.strip().split("|")
        if len(fields) >= 2 and fields[0] == job_id and fields[1].split() and fields[1].split()[0].rstrip("+") in terminal:
            return True
    return False

def submit(key, stage, predecessor):
    stem = key + "-" + stage
    name = "em" + stamp + "_" + key + "_" + stage
    handle, entry = tickets/(stem+".intent.json"), tickets/(stem+".ticket.json")
    if entry.exists():
        row = read(entry)
        if row["name"] != name or not re.fullmatch(r"[1-9][0-9]*", row["id"]):
            raise ValueError(f"Invalid ticket {entry}")
        return row["id"]
    today = datetime.date.today().isoformat()
    created = once(handle, {"name": name, "since": today})
    if not created:
        intent = read(handle)
        if intent["name"] != name:
            sys.exit("Foreign submission intent: " + str(handle))
        matches = observed(name, intent["since"])
        if len(matches) != 1:
            sys.exit(f"Submission outcome unresolved for {name} ({sorted(matches)}). "
                     "No second sbatch sent. Re-run after accounting catches up; check squeue/sacct by this exact name.")
        job = matches.pop()
    else:
        memory = {"parent":"2G", "wait":"6G", "gpu":"8G", "cpu":"2G", "index":"2G"}[stage]
        opts = ["sbatch","--parsable","--job-name="+name,"--time=10:00:00","--partition=students",
                "--cpus-per-task=1","--mem="+memory,"--chdir="+str(cluster.parent.parent),
                "--output="+str(work/"logs/%x_%j.out"),"--kill-on-invalid-dep=yes"]
        if stage == "gpu":
            opts.append("--gres=gpu:rtx4000:1")
        if predecessor:
            previous_id, previous_evidence = predecessor
            if not finished(previous_id, previous_evidence):
                opts.append("--dependency=afterany:"+previous_id)
        res = invoke(opts + [str(stages),stage,key,str(run),str(parent),str(tables),str(work)])
        match = re.fullmatch(r"([1-9][0-9]*)(?:;[\w.-]+)?",res.stdout.strip())
        if res.returncode != 0 or match is None:
            sys.exit(f"Uncertain sbatch receipt for {name}: {res.stdout.strip()} {res.stderr.strip()}. "
                     "Intent retained. Repeat this command to recover the existing job by name.")
        job = match[1]
    row = {"name":name,"id":job,"key":key,"group":stage}
    if not once(entry,row) and read(entry)!=row:
        raise ValueError(f"Conflicting scheduler ticket: {entry}")
    print(f"{key} {stage} {job}",flush=True)
    return job

chain = [("parent","parent")] + [(str(step),group) for step in steps for group in ("wait","gpu","cpu")] + [("index","index")]
prior = None
for key, group in chain:
    job_id = submit(key,group,prior)
    prior = (job_id, work/key/(group+".json"))
print(f"{len(chain)} job tickets in {tickets}; one serial allocation chain, up to one GPU and 8 GB.")
prefix="em"+stamp+"_"
print("Only to cancel this exact plan, in the cluster shell:")
print("squeue -h -u \"$USER\" -o '%i|%j' | awk -F'|' -v p='"+prefix+"' 'index($2,p)==1 && $1 ~ /^[0-9]+$/ {print $1}' | xargs -r scancel")
print("Copy the current collection, from local PowerShell, to a new folder:")
remote=("ge96xah@chi-gpu1:"+str(work/"abholung")).replace("'","''")
print("scp -r '"+remote+"' ('.\\Betonung_Abholung_' + [guid]::NewGuid().ToString('N'))")
print("Keep the registered files in the checkout, the parent configuration and the training table receipt frozen while jobs are queued. Their SHA-256 values are in "+str(plan_file)+".")
PYTHON
