"""Verify the checksum printed by the pack job and unpack the numeric evidence to a new directory."""
import os,argparse,hashlib,json,re,tarfile,tempfile,shutil
from pathlib import Path,PurePosixPath
def extract(archive,expected,out):
    with archive.open("rb") as src:
        if not re.fullmatch("[0-9a-f]{64}",expected) or hashlib.file_digest(src,"sha256").hexdigest()!=expected:raise ValueError("Check the SHA-256 printed by pack_return")
    if os.name=="nt":
        absolute=str(out.resolve());prefix="\\\\?\\"
        if not absolute.startswith(prefix):out=Path(prefix+"UNC\\"+absolute[2:] if absolute.startswith("\\\\") else prefix+absolute)
    if out.exists():raise FileExistsError(out)
    with tarfile.open(archive,mode="r:gz") as t:
        all_info=t.getmembers();by_name={m.name:m for m in all_info}
        if len(all_info)!=len(by_name) or any(not m.isfile() for m in all_info):raise ValueError("Unexpected archive member")
        manifest=json.load(t.extractfile("return_manifest.json"))["files"]
        if set(manifest)!=(by_name.keys()-{"return_manifest.json"}):raise ValueError("Missing or extra member")
        out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as temp:
            d=Path(temp)/"verified";d.mkdir()
            for n,m in by_name.items():
                p=PurePosixPath(n)
                if p.as_posix()!=n or p.is_absolute() or ".." in p.parts or "\\" in n or ":" in n or p.suffix not in (".json",".jsonl"):
                    raise ValueError("Unexpected pathname "+n)
                if n not in ("replay.json","return_manifest.json") and p.parts[0] not in ("generation","wide_generation","scores","export_returns"):raise ValueError("Unknown group "+n)
                dest=d.joinpath(*p.parts);dest.parent.mkdir(exist_ok=True,parents=True)
                with t.extractfile(m) as a,dest.open("xb") as b:shutil.copyfileobj(a,b)
                if n!="return_manifest.json":
                    with dest.open("rb") as a:h=hashlib.file_digest(a,"sha256").hexdigest()
                    if h!=manifest[n]["sha256"] or dest.stat().st_size!=manifest[n]["bytes"]:raise ValueError("Corrupt numerical evidence "+n)
            d.rename(out)
    return len(by_name)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--archive",required=True,type=Path);p.add_argument("--sha256",required=True);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args();print(extract(a.archive,a.sha256,a.out),"verified numerical files")
