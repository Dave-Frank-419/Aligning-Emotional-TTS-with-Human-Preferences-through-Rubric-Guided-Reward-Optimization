"""Verify a single locally copied export collection. Never fetch, unpack or modify files."""
import argparse
import gzip
import json
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile
import zlib
from export_index import HASH, PARENT, STEPS, file_hash, verified_archive

KEYS = ("parent", *(str(step) for step in STEPS))
TERMINAL = {"measured", "failed", "not_produced"}
ACTIVE = {"pending", "in_progress"}
NAME = re.compile(r"(parent|[1-9][0-9]*)_([0-9a-f]{64})\.tar\.gz")
FAILURES = (OSError, EOFError, ValueError, KeyError, TypeError, IndexError, tarfile.TarError, zlib.error)
RETRY = "Bitte den gesamten Ordner einmal erneut mit scp -r in ein neues lokales Ziel abholen und die Prüfung dort wiederholen."


def need(value, message):
    if not value:
        raise ValueError(message)


def regular(path):
    info=path.lstat()
    need(stat.S_ISREG(info.st_mode) and not getattr(info,"st_file_attributes",0) & 0x400,
         "Keine reguläre lokale Datei: "+path.name)
    return info


def unique_object(pairs):
    obj={}
    for key,value in pairs:
        need(key not in obj,"Doppelte JSON-Eigenschaft: "+key)
        obj[key]=value
    return obj


def expected_step(key):
    return 16000 if key=="parent" else int(key)


def index_rows(file, final):
    regular(file)
    doc=json.loads(file.read_bytes(),object_pairs_hook=unique_object)
    need(isinstance(doc,dict) and doc.get("final") is final and isinstance(doc.get("exports"),list), "Falscher Listentyp")
    entries={}
    for row in doc["exports"]:
        need(isinstance(row,dict) and type(row.get("key")) in (str,int),"Ungültiger Schlüssel")
        key=str(row["key"])
        need(key in KEYS and key not in entries,"Unbekannter oder doppelter Schlüssel: "+key)
        status=row.get("status")
        need(isinstance(status,str) and status in (TERMINAL if final else TERMINAL|ACTIVE),"Ungültiger Status bei "+key)
        if status=="measured":
            need(isinstance(row.get("sha256"),str) and HASH.fullmatch(row["sha256"]) and
                 isinstance(row.get("checkpoint_sha256"),str) and HASH.fullmatch(row["checkpoint_sha256"]),"Ungültige Prüfsumme bei "+key)
            need((row["checkpoint_sha256"]==PARENT)==(key=="parent"),"Falsche Modellrolle bei "+key)
            need(type(row.get("bytes")) is int and row["bytes"]>0 and type(row.get("step")) is int
                 and row["step"]==expected_step(key),"Ungültiger Umfang oder Modellstand bei "+key)
            name=f"{key}_{row['sha256']}.tar.gz"
            need(row.get("local_file")==name,"Anderer oder unzulässiger lokaler Dateiname bei "+key)
            need(row.get("transfer") in ("hardlink","copy"),"Fehlender Bereitstellungsnachweis bei "+key)
        else:
            need("local_file" not in row,"Archivname an ungemessenem Schlüssel "+key)
            if status in {"failed","not_produced"}:
                need(isinstance(row.get("stage"),str) and row["stage"],"Fehlender Schritt bei "+key)
        entries[key]=row
    need(set(entries)==set(KEYS),"Die Liste muss den Ausgangsstand und alle acht Exporte enthalten")
    return entries


def archive_checkpoint(file):
    """For an archive that arrived before its index entry, obtain only a candidate fingerprint."""
    with tarfile.open(file,"r|gz") as tar:
        for member in tar:
            if member.name=="return_manifest.json":
                continue
            parts=PurePosixPath(member.name).parts
            need(len(parts)>2 and parts[0]=="export_returns" and HASH.fullmatch(parts[1]),"Checkpoint-Pfad im Zusatzarchiv fehlt")
            return parts[1]
    raise ValueError("Leeres Zusatzarchiv")


def verify_file(path, key, declared=None):
    before=regular(path)
    name=NAME.fullmatch(path.name)
    need(name and name[1]==key and key in KEYS,"Unerwarteter Archivname")
    if declared is not None:
        need(before.st_size==declared["bytes"], "Dateigröße stimmt nicht")
        stamp=declared["checkpoint_sha256"]
    else:
        stamp=archive_checkpoint(path)
    # Verify the gzip trailer, too. A tar reader can stop at the tar padding before the gzip footer.
    with gzip.open(path,"rb") as stream:
        while stream.read(1024*1024):
            pass
    proof=verified_archive(path,stamp,parent=key=="parent")
    need(proof["step"]==expected_step(key) and proof["sha256"]==name[2] and proof["bytes"]==before.st_size,
         "Archiv gehört zu anderem Export oder die Prüfsumme stimmt nicht")
    after=regular(path)
    need((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),
         "Datei während der Prüfung verändert")
    return dict(local_file=path.name,bytes=proof["bytes"],sha256=proof["sha256"],checkpoint_sha256=stamp,step=proof["step"])


def validate(folder):
    folder=Path(folder)
    errors=[];notes=[];reports={key:dict(key=key,status="Index fehlt",lokal="unbeurteilt") for key in KEYS}
    extra=[];seen={};indices={};index_hashes={};checked={}
    try:
        info=folder.lstat()
        need(stat.S_ISDIR(info.st_mode) and not getattr(info,"st_file_attributes",0)&0x400,"Kein regulärer lokaler Abholordner")
        names={p.name for p in folder.iterdir()}
    except FAILURES as exc:
        names=set();errors.append(str(exc))
    for filename,final in (("stand.json",False),("abschluss.json",True)):
        if filename not in names:
            if not final:errors.append("stand.json fehlt")
            continue
        try:
            indices[filename]=index_rows(folder/filename,final)
            index_hashes[filename]=file_hash(folder/filename)
        except FAILURES as exc:
            errors.append(f"{filename}: {exc}")
    partial=indices.get("stand.json",{})
    final=indices.get("abschluss.json",{})
    current=final or partial
    if partial and final:
        for k,r in partial.items():
            closed=final[k]
            if r["status"] in TERMINAL and r["status"]!=closed["status"]:
                errors.append(f"{k}: Abschluss widerspricht dem schon gemeldeten Endstatus")
            if r["status"]==closed["status"]=="measured":
                if any(r[f]!=closed[f] for f in ("local_file","sha256","bytes","step","checkpoint_sha256")):
                    errors.append(f"{k}: Abschluss ändert ein bereits veröffentlichtes Archiv")
    for rowset in indices.values():
        for key,row in rowset.items():
            if row["status"]=="measured":
                name=row["local_file"]
                if name in seen:
                    continue
                seen[name]=key
                try:
                    need(name in names,"Im Index genanntes Archiv fehlt")
                    checked[name]=verify_file(folder/name,key,row)
                except FAILURES as exc:
                    errors.append(f"{key} / {name}: {exc}")
    for key,row in current.items():
        reports[key]=dict(key=key,status=row["status"],lokal="kein Archiv angekündigt",stage=row.get("stage",""),detail=row.get("detail",""))
        if row["status"]=="measured":
            name=row["local_file"]
            reports[key]["lokal"]="verifiziert" if name in checked else "fehlt oder ungültig"
            if name in checked:reports[key].update(checked[name])
    for name in sorted(names-set(seen)-{"stand.json","abschluss.json"}):
        m=NAME.fullmatch(name)
        if not m or m[1] not in KEYS:
            errors.append("Unerwartete Datei oder Verzeichnis: "+name)
            continue
        key=m[1]
        try:
            evidence=verify_file(folder/name,key)
            need(not final, "Zusätzliches Archiv neben einer endgültigen Liste")
            need(key not in {e["key"] for e in extra} and key in current and current[key]["status"] in ACTIVE,
                 "Zusätzliches Archiv widerspricht dem Status oder doppelt sich")
            extra.append(dict(key=key,**evidence))
            notes.append(f"{key}: gültiges Zusatzarchiv; im gelesenen Teilstand noch nicht als gemessen ausgewiesen")
        except FAILURES as exc:
            errors.append(f"{key} / {name}: {exc}")
    return dict(vollstaendig_zum_gelesenen_index=not errors,art="Abschluss" if final else "Teilstand",
                index_sha256=index_hashes,schluessel=[reports[k] for k in KEYS],zusatzarchive=extra,hinweise=notes,fehler=errors)


def show(report):
    print(report["art"])
    for row in report["schluessel"]:
        print(f"{row['key']}: {row['status']}; {row['lokal']}"+(f" ({row['stage']})" if row.get("stage") else "")+
              ("; "+row["detail"] if row.get("detail") else ""))
    for note in report["hinweise"]:print(note)
    for problem in report["fehler"]:print("Fehler: "+problem)
    if report["fehler"]:
        print("Abholung unvollständig oder inkonsistent. "+RETRY)
    elif report["art"]=="Teilstand":
        print("Gültiger Teilstand: Alle darin angekündigten Archive wurden lokal geprüft. Die Exportserie ist noch offen.")
    else:
        print("Gültige Abschlussliste: Alle angekündigten Archive wurden lokal geprüft.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,required=True,help="Local directory containing stand.json")
    args=parser.parse_args()
    result=validate(args.folder)
    show(result)
    raise SystemExit(0 if result["vollstaendig_zum_gelesenen_index"] else 2)
