"""Production bridge from the author's approved Q1 reading to the five directional tables and the hashed NAS handoff."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from admission_paths import HERE, PROJECT
def native(p):
    p=Path(p).resolve()
    if os.name=="nt" and not str(p).startswith(chr(92)*2+"?"+chr(92)):p=Path(chr(92)*2+"?"+chr(92)+str(p))
    return p
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def js(p):return json.loads(p.read_bytes())
def need(x,msg):
    if not x:raise ValueError(msg)
def bound_reading(reading,decision,decision_hash,parity,replay,technical=False):
    reading=native(reading);dir_=reading/"rechnung";top=js(dir_/"receipt.json");archive=reading.parent
    need(top["technical_only"] is technical,"This reading has the wrong scientific/technical status")
    archive_sha=top["archive"]["archive_sha256"]
    need(isinstance(archive_sha,str) and len(archive_sha)==64 and all(c in "0123456789abcdef" for c in archive_sha)
        and archive.name==archive_sha[:16],"Archive folder and receipt differ")
    d=js(decision);need(sha(decision)==decision_hash and d.get("author_confirms_pool") is True and d.get("logbook_entry","").strip(),"Missing signed decision or exact decision SHA")
    for key,source in (("instrumente",parity),("replay",replay)):
        need(top["decisions"][key]==(sha(source) if source else None),"Different author/prior decision for "+key)
    for name,pin in top["files"].items():
        path=(dir_/name).resolve(strict=True)
        need(path.is_relative_to(dir_.resolve()) and sha(path)==pin,"Modified reading output: "+name)
    census=dir_/"paarplaetze";c=js(census/"receipt.json");parent=js(dir_/"parent/receipt.json")
    for tag in (c,parent):
        need(tag.get("technical_fixture") is technical and tag.get("pack_archive_sha256")==archive_sha,"Missing or inconsistent origin in subsidiary receipt")
    need(top["files"]["paarplaetze/receipt.json"]==d["census_sha256"]==sha(census/"receipt.json"),"The author's choice refers to another census")
    # The proposal moves the two identical mirrors into one directory; bind both to their reviewed bytes.
    for name,expected in {'from_returned_tables.py': '5b32cfb8946cebe0c9017d19cefbe59b47cf747fef13144ab7b3df038c88901f', 'write_directed_tables.py': 'ea02a619ccc0261904fe5f5bc99e8c414fabbd5c16aa5d4959a5544d54d03927'}.items():
        need(sha(HERE/name)==expected,"Different approved admission reader: "+name)
    need(c["reader_sha256"]==sha(HERE/"from_returned_tables.py"),"Census was created by another reader")
    return census,archive
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("reading","decision","tables","out"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--decision-sha256",required=True);p.add_argument("--parity-decision",type=Path);p.add_argument("--replay-decision",type=Path)
    a=p.parse_args();need(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","Local CPU only")
    census,archive=bound_reading(a.reading,native(a.decision),a.decision_sha256,
        native(a.parity_decision) if a.parity_decision else None,native(a.replay_decision) if a.replay_decision else None)
    tables=native(a.tables);out=native(a.out);need(not tables.exists() and not out.exists() and out!=tables,"Choose two unused output folders")
    args=[sys.executable,"-B",str(HERE/"write_directed_tables.py"),"--return-dir",str(archive/"rueckgabe"),"--parity",str(archive/"paritaet"),"--census",str(census),"--decision",str(native(a.decision)),"--out",str(tables)]
    for key,v in (("--parity-decision",a.parity_decision),("--replay-decision",a.replay_decision)):
        if v:args+=[key,str(native(v))]
    subprocess.run(args,check=True)
    prep=HERE/"bundle_preparation/prepare_long_inputs.py"
    subprocess.run([sys.executable,"-B",str(prep),"handoff","--census",str(census),"--tables",str(tables),"--decision",str(native(a.decision)),
        "--decision-sha256",a.decision_sha256,"--generator",str(PROJECT/"CodexExperiments/emphasis_pool_long_20261204/transfer/bundle"),"--out",str(out)],check=True)
    print("Approved training handoff:",out,"SHA-256",sha(out/"handoff.json"))
if __name__=="__main__":main()
