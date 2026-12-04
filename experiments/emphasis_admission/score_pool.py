"""The scored-pool reader's CPU checks and file formats used in admission."""
import csv
import hashlib
import json
import math
from pathlib import Path
from admission_paths import EXPERIMENTS as BASE, PROJECT, REPO, SCORING as HERE
BUNDLE = BASE / "emphasis_pool_long_20261204/transfer/bundle"
PIN = "8830a42cc131c43fcdf8170d39a40ed2c1409103025bb649c5da403d60681bca"
READER = REPO / "experiments/emphasis_pool_long/compare_pool_replay.py"
EMOTIONS = ("neutral", "angry", "happy", "sad", "surprise")
GPU = ("detector", "whisper", "audiojev", "wavlm")
STAGES = (*GPU, "acoustics", "words")

def need(ok,message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, records, fields):
    with path.open("x", encoding="utf-8", newline="") as f:
        w=csv.DictWriter(f, fieldnames=fields, lineterminator="\n",extrasaction="ignore")
        w.writeheader()
        w.writerows(records)


def dump(path, obj):
    with path.open("x",encoding="utf-8", newline="\n") as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")


def lines(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def keyed(records, field):
    d={}
    for row in records:
        need(row[field] not in d,"Duplicate key: "+str(row[field]))
        d[row[field]]=row
    return d


def check_replay(report, correction, receipt_hash, reader_hash):
    execution=report["execution"]
    need(execution["approved_receipt_sha256"]==receipt_hash and execution["reader_sha256"]==reader_hash,"Wrong release or replay reader")
    need(report["provenance"]["receipt_sha256"]==receipt_hash,"Wrong pool provenance")
    for group,n in (("historical",1440),("new",17280)):
        scan=report[group]
        need(scan["problems"]==[] and scan["assigned"]==scan["journal_rows"]==scan["verified_wavs"]==n,"Incomplete recording verification")
    replay=report["replay"]
    need(replay["assigned"]==replay["compared"]==1440 and len(keyed(replay["by_id"],"id"))==1440,"Incomplete replay comparison")
    different=replay["different_samples"]
    need(report["passed"] is (different==0),"Inconsistent waveform comparison")
    if different:
        need(correction is not None and correction.get("accept_scoring") is True
             and str(correction.get("explanation","")).strip() and str(correction.get("source","")).strip(),
             "Sample differences need a recorded author's decision before scoring")


def known_label(row):
    if row is None:
        return "", "missing"
    try:
        values=[float(row[e]) for e in EMOTIONS]
    except (ValueError,TypeError,KeyError):
        return "", "invalid"
    if not all(math.isfinite(x) and 0<=x<=1 for x in values):
        return "", "invalid"
    best=max(values)
    return (EMOTIONS[values.index(best)],"measured") if values.count(best)==1 else ("","tie")
