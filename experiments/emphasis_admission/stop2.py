"""Prüfung der registrierten numerischen Rückgabe vor der Entscheidung zu Stopp 2."""
import argparse
from contextlib import contextmanager, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tarfile

HERE = Path(__file__).resolve().parent
from admission_paths import PROJECT
import local_parity as parity
import read_cluster_return as parent_reader
import unpack_return

import from_returned_tables as admission
from parent_bars import calculate as parent_bars

from range_variants import calculate as range_variants

op = parity.op
INSTRUMENTS = ("detector", "whisper", "acoustics", "words", "wavlm", "audiojev")
NAMES = dict(detector="Wortbetonungsdetektor", whisper="Whisper-Wortfehler", acoustics="Satzakustik",
             words="Wortzeiten und Wortakustik", wavlm="WavLM", audiojev="AudioJev")
RESERVE = 15 * 1024**3
HEADER = "# Stopp 2 – Entscheidungsblatt"
TECH = "TECHNISCHE PROBE – SYNTHETISCHE CLUSTERDATEN – KEIN VERSUCHSERGEBNIS"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def native(path):
    value = str(path.absolute())
    prefix = chr(92)*2 + '?' + chr(92)
    if os.name == 'nt' and not value.startswith(prefix):
        value = prefix + ('UNC' + chr(92) + value[2:] if value.startswith(chr(92)*2) else value)
    return Path(value)


def low_priority():
    require(os.getenv("CUDA_VISIBLE_DEVICES") == "-1", "CUDA_VISIBLE_DEVICES muss auf -1 stehen.")
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        require(kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x40) == 1, "Leerlauf-Priorität konnte nicht gesetzt werden.")
    else:
        if os.getpriority(os.PRIO_PROCESS, 0) < 19:
            os.nice(19-os.getpriority(os.PRIO_PROCESS, 0))


def publish(path, text):
    temp = path.with_suffix(path.suffix + ".new")
    with temp.open("w", encoding="utf-8", newline="\n") as out:
        out.write(text)
    os.replace(temp, path)


@contextmanager
def arguments(values):
    original = sys.argv
    try:
        sys.argv = list(map(str, values))
        yield
    finally:
        sys.argv = original


def checked_path(name):
    p = PurePosixPath(name)
    device = r"(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?"
    require(not p.is_absolute() and p.as_posix() == name and not set(p.parts) & {"..", "."} and
            all(re.fullmatch(r"[a-zA-Z0-9._-]+", c) and not re.fullmatch(device, c) and c[-1] not in " ."
                for c in p.parts) and p.suffix in (".json", ".jsonl"), "Unzulässiger Archivpfad: " + name)
    require(name in ("return_manifest.json", "replay.json") or p.parts[0] in
            ("generation", "wide_generation", "scores", "export_returns"), "Unbekannte Rückgabegruppe: " + name)
    return p


def check_extracted(tree, manifest, inner):
    require(not tree.is_symlink() and op.sha(tree/"return_manifest.json") == inner,
            "Das entpackte Inhaltsverzeichnis gehört zu einer anderen Rückgabe.")
    seen = set()
    for path in tree.rglob("*"):
        require(not path.is_symlink() and not (hasattr(path, "is_junction") and path.is_junction()),
                "Verknüpfung im entpackten Beleg.")
        if path.is_file():
            seen.add(path.relative_to(tree).as_posix())
    require(seen == set(manifest) | {"return_manifest.json"}, "Eine lokale Belegdatei fehlt oder kam hinzu.")
    for name, record in manifest.items():
        path = tree.joinpath(*PurePosixPath(name).parts)
        require(path.stat().st_size == record["bytes"] and op.sha(path) == record["sha256"],
                "Entpackte Datei wurde verändert: " + name)


def unpack(archive, expected, tree):
    require(re.fullmatch(r"[a-f0-9]{64}", expected) and op.sha(archive) == expected,
            "Prüfsumme der TAR.GZ weicht vom Hash im Packprotokoll ab.")
    with tarfile.open(archive, "r:gz") as src:
        items = src.getmembers()
        raw = {item.name: item for item in items}
        require(len(raw) == len(items) == len({n.casefold() for n in raw}) and len(raw) < 10000 and
                all(i.isfile() for i in items), "Doppelte, verknüpfte oder ungültige Archivelemente.")
        for name in raw:
            checked_path(name)
        require("return_manifest.json" in raw and raw["return_manifest.json"].size < 4_000_000, "Inhaltsverzeichnis fehlt oder ist ungewöhnlich groß.")
        payload = src.extractfile(raw["return_manifest.json"]).read()
        inner = hashlib.sha256(payload).hexdigest()
        manifest = json.loads(payload)["files"]
        require(set(manifest) == set(raw) - {"return_manifest.json"}, "Mitglieder und Inhaltsverzeichnis widersprechen sich.")
        total = sum(m.size for m in items)
        for n, data in manifest.items():
            require(raw[n].size == data["bytes"] and re.fullmatch(r"[a-f0-9]{64}", data["sha256"]),
                    "Fehlerhafter Eintrag im Inhaltsverzeichnis: " + n)
        require(total < 350*1024**2, "Unplausible Größe der unkomprimierten numerischen Rückgabe.")
    require(shutil.disk_usage(tree.parent).free >= RESERVE + (0 if tree.exists() else total) + 35*1024**2,
            "Zu wenig Platz für die numerische Auswertung bei 15 GiB Reserve.")
    if not tree.exists():
        unpack_return.extract(archive, expected, tree)
    check_extracted(tree, manifest, inner)
    return dict(archive_sha256=expected, manifest_sha256=inner, members=len(raw), expanded_bytes=total)


def gate_replay(tree, author_file, technical):
    replay = op.read(tree/"replay.json")
    require(bool(replay.get("technical_fixture")) == technical,
            "Herkunft verweigert: technische Testdaten und wissenschaftliche Rückgaben haben getrennte Wege.")
    choice = op.read(author_file) if author_file else None
    if choice:
        require(choice["replay_sha256"] == op.sha(tree/"replay.json"), "Die Entscheidung zur Erzeugungsparität gilt für einen anderen Beleg.")
    op.check_replay(replay, choice, op.PIN, op.sha(op.READER))
    for pool, folder, count in (("historical","wide_generation",2),("new","generation",6)):
        evidence = replay[pool]["journal_sha256"]
        require(set(evidence) == {f"generated_{i}of{count}.jsonl" for i in range(1,count+1)}, "Erzeugungsjournal fehlt: "+pool)
        for name,digest in evidence.items():
            require(op.sha(tree/folder/name)==digest,"Erzeugungsjournal wurde verändert: "+name)
        source = "old_run_sha256" if pool == "historical" else "new_run_sha256"
        require(op.sha(tree/folder/"run.json")==replay["provenance"][source],"Falscher Erzeugungsstand: "+pool)
    if not technical:
        historic=op.PROJECT/"local_runs/control/emphasis_pool_wide_20261202/generated"
        for name in ("run.json","generated_1of2.jsonl","generated_2of2.jsonl"):
            require(op.sha(tree/"wide_generation"/name)==op.sha(historic/name),"Historischer Poolbeleg stimmt mit den lokalen Originalbytes nicht überein: "+name)
    old = op.keyed(op.lines(op.PROJECT/"local_runs/control/emphasis_pool_wide_20261202/bundle/requests.jsonl"),"id")
    require(set(old)=={r["id"] for r in replay["replay"]["by_id"]}, "Paritätsbericht enthält falsche historische Aufnahme-IDs.")


def report_parity(stage, wide, directory):
    path = directory/(stage+".json")
    if not path.exists():
        with arguments(["compare_remote_parity.py","--stage",stage,"--shards",wide/stage,"--out",path]):
            status = parity.comp.main()
            require(status in (0,1), "Strenger Vergleich fehlgeschlagen: "+stage)
    strict, detailed = parity.reproduce(stage,wide/stage)
    require(op.read(path)==strict, "Der strenge Paritätsbericht ist nicht reproduzierbar: "+stage)
    second=directory/(stage+"_detail.json")
    value = dict(strict_sha256=op.sha(path),**detailed)
    if second.exists():
        require(op.read(second)==value, "Der Detailbericht ist nicht reproduzierbar: "+stage)
    else:
        op.dump(second,value)
    return strict,detailed


def parity_section(reports, base):
    lines=["## Vergleich mit den 1.440 lokalen Aufnahmen","","| Instrument | Streng bestanden | Übereinstimmende Aufnahmen | Änderungen an Zulassungsurteilen |","|---|---|---:|---|"]
    for stage in INSTRUMENTS:
        if stage not in reports:
            lines.append(f"| {NAMES[stage]} | offen | – | – |")
            continue
        strict,detail=reports[stage]
        changed=", ".join(f"{key}: {value['changed']}/1440" for key,value in detail["admission_transitions"].items()) or "kein diskretes Zulassungsurteil"
        links=f"[{NAMES[stage]}]({base}/{stage}.json)"
        lines.append(f"| {links} | {'ja' if strict['passed'] else 'nein'} | {1440-strict['different_rows']}/1440 | {changed} |")
    for stage,(strict,detail) in reports.items():
        if strict["passed"]:
            continue
        lines+=["",f"### {NAMES[stage]}", "", "| Prüfgröße | innerhalb / 1.440 | außerh. | größte Abweichung |","|---|---:|---:|---:|"]
        for key,d in detail["per_quantity"].items():
            lines.append(f"| {key} | {d['within']} | {d['outside']} | {d['greatest_abs'] if d['greatest_abs'] is not None else '–'} |")
        lines+=["", f"Die Einzelentscheidungen und die lokalen Abstände zum zweitplatzierten Wort bzw. zur zweitplatzierten Klasse stehen im [Detailbericht]({base}/{stage}_detail.json)."]
    return "\n".join(lines)


def check_classifier_references():
    folder=parity.comp.ROOT/"wide_parity"
    lost=[]
    for stage in ("wavlm","audiojev"):
        if not (folder/(stage+".jsonl")).is_file() or not (folder/(stage+".receipt.json")).is_file():
            lost.append(NAMES[stage]+" ("+str(folder/(stage+".jsonl"))+" und zugehörige .receipt.json)")
    require(not lost, "Lokale Referenz auf 1.440 historischen Aufnahmen fehlt: "+", ".join(lost)+". Der GPU-Lauf ist getrennt freizugeben; hier läuft ausschließlich die CPU.")


def audit_files(paths):
    return {str(p.relative_to(HERE.parent.parent.parent.parent.parent)) if p.is_relative_to(HERE.parent.parent.parent.parent.parent) else p.name:op.sha(p) for p in paths}


def run(archive, expected, out, *, technical=False, parity_decision=None, replay_decision=None, checked_cache=None):
    low_priority()
    out = native(out)
    reports={}
    title=("# "+TECH+"\n\n"+HEADER) if technical else HEADER
    out.mkdir(parents=True,exist_ok=True)
    performance=out/"auswertungen"/expected[:16]
    require(re.fullmatch("[a-f0-9]{64}",expected) is not None, "Die Pack-Prüfsumme muss aus 64 Hexadezimalstellen bestehen.")
    performance.mkdir(parents=True,exist_ok=True)
    tree=performance/"rueckgabe" if checked_cache is None else native(checked_cache)
    if checked_cache is not None:
        require(tree.is_dir(),"Das angegebene Cacheverzeichnis muss bereits existieren.")
    details=performance/"paritaet";details.mkdir(exist_ok=True)
    decisions={name:(op.sha(p) if p else None) for name,p in (("instrumente",parity_decision),("replay",replay_decision))}
    reading=performance/("lesung_"+hashlib.sha256(json.dumps([decisions,programs()],sort_keys=True).encode()).hexdigest()[:16])
    reading.mkdir(exist_ok=True)
    sheet=out/"entscheidungsblatt.md"
    dest=reading/"entscheidungsblatt.md"
    basedir=details.relative_to(out).as_posix()
    def write_sheet(status, body):
        content="\n\n".join([title, f"Archiv laut Packprotokoll: `{expected}`.",status,parity_section(reports,basedir),body])+ "\n"
        publish(sheet,content)
        local=content.replace("]("+basedir+"/","](../paritaet/").replace("]("+reading.relative_to(out).as_posix()+"/","](")
        publish(dest,local)
    try:
        inventory=unpack(archive,expected,tree)
        gate_replay(tree,replay_decision,technical)
        if not technical:
            check_classifier_references()
        for stage in INSTRUMENTS:
            reports[stage]=report_parity(stage,tree/"scores/wide",details)
        for stage in INSTRUMENTS:
            parity.authorize(stage,tree/"scores/wide"/stage,details,parity_decision)
        phase=reading/"rechnung"
        if phase.exists():
            receipt=op.read(phase/"receipt.json")
            require(receipt["archive"]==inventory and receipt["decisions"]==decisions and receipt["technical_only"] is technical,
                    "Bestehende Lesung widerspricht dem Archiv oder der Autorenentscheidung.")
            require(receipt["programs"]==programs(),"Programmstand hat sich geändert. Neue Lesung in einem frischen Ausgabeordner erforderlich.")
            on_disk={p.relative_to(phase).as_posix() for p in phase.rglob('*') if p.is_file() and p!=phase/'receipt.json'}
            require(set(receipt['files'])==on_disk and {'paarplaetze/receipt.json','parent/receipt.json','varianten/varianten.json','schranken/bars.json'}<=on_disk,
                    'Die zwischengespeicherte Auswertung ist unvollständig.')
            for key,digest in receipt["files"].items():
                require(op.sha(phase/key)==digest,"Gespeicherte Auswertung nachträglich verändert: "+key)
        else:
            building=reading/"laufend"
            require(not building.exists(),"Ein unterbrochener Teilversuch liegt unter "+str(building)+". Sicheren Befundordner beibehalten; für den Wiederanlauf einen frischen Ausgabepfad verwenden.")
            building.mkdir()
            try:
                roster,values,proof=admission.load_return(tree,replay_decision,details,parity_decision)
                census=building/"paarplaetze";census.mkdir()
                summary=admission.census(roster,values,census)
                summary.update(technical_fixture=technical, pack_archive_sha256=expected, returned_evidence=proof,reader_sha256=op.sha(Path(admission.__file__)),outputs={p.name:op.sha(p) for p in sorted(census.glob("*.csv"))})
                op.dump(census/"receipt.json",summary)
                records,impl,replay,_=parity.comp.remote_rows(tree/"scores/long/words","words","long")
                require((proof["words"]["implementation"],proof["generation_replay_sha256"])==(impl,replay),"Fremde Wortmessung für die Korpusgrenzen.")
                proof=dict(proof,assigned_slots_sha256=op.sha(census/"assigned_slots.csv"))
                range_variants(census,building/"varianten",roster=roster,word_records=records,proof=proof,mode="synthetic" if technical else "scientific")
                del records,roster,values
                parent=tree/"export_returns"/admission.PARENT
                require(op.read(parent/"render/run.json")["draws"]==[61],"Die formalen Schranken setzen allein Ziehung 61 voraus.")
                pcm=op.read(parent/"render/samples_sha256.json")
                journal=op.keyed(op.lines(parent/"render/generated_1of1.jsonl"),"id")
                require(len(pcm)==900 and pcm.keys()==journal.keys() and all(re.fullmatch(r"[a-f0-9]{64}",v) for v in pcm.values()),"Die Tabelle dekodierter Stichproben gehört nicht zum vollständigen Elternraster.")
                args=["read_cluster_return.py","--render",parent/"render","--scores",parent/"scores","--wide",tree/"scores/wide","--parity",details,"--checkpoint-sha256",admission.PARENT,"--out",building/"parent"]
                if parity_decision:
                    args+=["--parity-decision",parity_decision]
                with arguments(args):
                    parent_reader.main()
                parent_path=building/"parent/receipt.json"
                parent_seal=op.read(parent_path)
                parent_seal.update(technical_fixture=technical,pack_archive_sha256=expected)
                publish(parent_path,json.dumps(parent_seal,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
                parent_bars(building/"parent",building/"schranken")
                receipt=dict(technical_only=technical,archive=inventory,decisions=decisions,programs=programs(),
                             strict_and_detailed={p.name:op.sha(p) for p in sorted(details.glob("*.json"))},
                             files={p.relative_to(building).as_posix():op.sha(p) for p in sorted(building.rglob("*")) if p.is_file()})
                op.dump(building/"receipt.json",receipt)
                building.rename(phase)
            except Exception:
                # The author's archive and previously completed outputs are outside this transient directory.
                if building.parent==reading and building.name=="laufend" and not building.is_symlink():
                    shutil.rmtree(building)
                raise
        for key,digest in receipt["strict_and_detailed"].items():
            require(op.sha(details/key)==digest,"Paritätsbeleg nachträglich verändert: "+key)
        accepted=[NAMES[s] for s in INSTRUMENTS if not reports[s][0]["passed"]]
        disposition=("Schriftlich zugelassene Abweichungen: "+", ".join(accepted)+".") if accepted else "Alle sechs Instrumente bestehen die strenge Regel."
        options="## Die drei Entscheidungen des Autors\n\n1. Instrumentabweichungen ablehnen oder für genau die benannten, per Prüfsumme gebundenen Berichte zulassen. "+disposition+"\n2. Eine der unten gezählten Regeln für den natürlichen Wortbereich wählen oder die Paarstufe zurückstellen.\n3. Die unten ausgewiesenen Schranken bestätigen oder eine Änderung vor dem Training schriftlich festlegen."
        range_text=(phase/"varianten/varianten.md").read_text(encoding="utf-8")
        for name in ("varianten_zellen.csv","feste_bedingungen.csv","varianten.json","clip_urteile.csv.gz"):
            range_text=range_text.replace("]("+name+")","]("+(phase/"varianten"/name).relative_to(out).as_posix()+")")
        write_sheet("**Technisch vollständig. Kein wissenschaftlicher Beleg.**" if technical else "**Messunterlagen vollständig. Die drei Entscheidungen sind offen.**",
                    "\n\n".join([options,range_text,(phase/"schranken/bars.md").read_text(encoding="utf-8")]))
        print("Entscheidungsblatt:",sheet)
        return receipt
    except Exception as error:
        refusal=[str(error)]
        failing=[stage for stage,(strict,_) in reports.items() if not strict["passed"]]
        if failing:
            refusal.extend(["## Entscheidung zu den Abweichungen", "Ablehnen und die Messung korrigieren oder eine Ausnahme für die konkret benannten Instrumente schriftlich festhalten. Die Paarzahlen und die Schranken bleiben bis dahin offen."])
            for stage in failing:
                refusal.append(f"{NAMES[stage]}: strenger Bericht \u0060{op.sha(details/(stage+'.json'))}\u0060, Detailbericht \u0060{op.sha(details/(stage+'_detail.json'))}\u0060.")
        write_sheet("**STOPP – keine wissenschaftliche Zulassung.**","\n\n".join(refusal))
        raise


def programs():
    files=[Path(__file__),HERE/"run_stop2.ps1",Path(parity.__file__),Path(parity.comp.__file__),Path(admission.__file__),Path(parent_reader.__file__),Path(unpack_return.__file__),HERE/"range_variants.py",HERE/"parent_bars.py"]
    files.extend(HERE/name for name in ("admission_paths.py","score_pool.py","first_look_data.py","grid_metrics.py","score_grid.py","grid_requests.py","pair_rules.py","range_calibration.py"))
    return {p.name:op.sha(p) for p in files}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--output",type=Path,help="Local evidence destination outside the repository.")
    parser.add_argument("--sha256")
    parser.add_argument("--checked-cache",type=Path,help="Revalidate an already extracted numeric archive; every member is checked.")
    parser.add_argument("--referenzstatus",action="store_true",help="Nur die sechs echten historischen Referenzen lokal prüfen.")
    parser.add_argument("--parity-decision",type=Path)
    parser.add_argument("--replay-decision",type=Path)
    args=parser.parse_args()
    try:
        if args.referenzstatus:
            low_priority()
            for stage in INSTRUMENTS:
                try:
                    records,pins=parity.comp.local_reference(stage)
                except FileNotFoundError:
                    if stage not in ("wavlm","audiojev"):raise
                else:
                    require(len(records)==1440, "Unvollständige Referenz: "+stage)
                    print(f"{NAMES[stage]}: {len(records)}/1440, Referenzquellen mit SHA-256: {json.dumps(pins,sort_keys=True)}")
            check_classifier_references()
            return 0
        require(args.archive is not None and args.sha256 is not None,"Archiv und Prüfsumme aus dem Packprotokoll erforderlich.")
        require(args.output is not None, "Ausgabeordner erforderlich.")
        run(args.archive,args.sha256.lower(),args.output,parity_decision=args.parity_decision,replay_decision=args.replay_decision,checked_cache=args.checked_cache)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
        print("STOPP:",error,file=sys.stderr)
        return 2
    return 0


if __name__=="__main__":
    sys.exit(main())
