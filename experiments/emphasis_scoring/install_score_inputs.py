"""Verify the supplied tarball, then publish only missing payload members beside the existing pools."""
import argparse,hashlib,json,os,re,tarfile,tempfile
from pathlib import Path,PurePosixPath
LIMIT=100_000_000
def digest(stream):
    return hashlib.file_digest(stream,"sha256").hexdigest()
def sha(path):
    with path.open("rb") as src:return digest(src)
def path_for(root,name):
    parts=PurePosixPath(name).parts
    if not parts or PurePosixPath(name).as_posix()!=name or name.startswith("/") or "\\" in name or ":" in name or ".." in parts or not (parts[:2]==("f5tts","emphasis_measurement_inputs") or parts[:2]==("models","whistress")):
        raise ValueError("Unrecognised destination "+name)
    path=root.joinpath(*parts)
    if not path.resolve().is_relative_to(root) or any(p.is_symlink() for p in (path,*path.parents) if p.is_relative_to(root)):
        raise ValueError("Refusing a linked archive destination: "+name)
    return path
def install(archive,expected,root,verify_only=False):
    root=root.resolve(strict=True)
    if not re.fullmatch("[0-9a-f]{64}",expected) or sha(archive)!=expected or archive.stat().st_size>=LIMIT:
        raise ValueError("Incorrect archive hash or archive larger than the approved budget")
    with tarfile.open(archive,"r:gz") as tf:
        members=tf.getmembers();items={m.name:m for m in members}
        if len(items)!=len(members) or any(not m.isfile() for m in members) or "manifest.json" not in items or sum(m.size for m in members)>2*LIMIT:raise ValueError("Unexpected archive member")
        if items["manifest.json"].size>2_000_000:raise ValueError("Invalid manifest size")
        manifest=json.load(tf.extractfile(items["manifest.json"]))["files"]
        if set(manifest)!=(items.keys()-{"manifest.json"}):raise ValueError("Payload and manifest differ")
        staged=[];present=0
        # Complete the verification pass before publishing even one missing member.
        for name,meta in manifest.items():
            dest=path_for(root,name);m=items[name]
            if not isinstance(meta.get("bytes"),int) or not re.fullmatch("[0-9a-f]{64}",meta["sha256"]) or m.size!=meta["bytes"] or digest(tf.extractfile(m))!=meta["sha256"]:
                raise ValueError("Invalid archive payload "+name)
            if dest.exists():
                if not dest.is_file() or dest.stat().st_size!=m.size or sha(dest)!=meta["sha256"]:raise ValueError("Existing bytes differ: "+str(dest))
                present+=1
            else:staged.append((name,dest,m,meta))
        if verify_only:return dict(archive_sha256=expected,already_present=present,would_add=len(staged),payload_count=len(manifest))
        for name,dest,m,meta in staged:
            dest.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent,prefix=".measurement_input_",delete=False) as tmp:
                partial=Path(tmp.name)
            try:
                with partial.open("wb") as target,tf.extractfile(m) as src:
                    while chunk:=src.read(1024*1024):target.write(chunk)
                    target.flush();os.fsync(target.fileno())
                if os.name=="posix":partial.chmod(0o644)
                if sha(partial)!=meta["sha256"]:raise ValueError("Staged copy mismatch: "+name)
                try:os.link(partial,dest)
                except FileExistsError:
                    if sha(dest)!=meta["sha256"]:raise ValueError("Concurrent writer with different bytes: "+name)
            finally:partial.unlink(missing_ok=True)
    return dict(archive_sha256=expected,already_present=present,new_members=len(staged),payload_count=len(manifest))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--archive",required=True,type=Path);p.add_argument("--sha256",required=True);p.add_argument("--nas",required=True,type=Path)
    p.add_argument("--verify-only",action="store_true");a=p.parse_args();print(json.dumps(install(a.archive,a.sha256,a.nas,a.verify_only)))
