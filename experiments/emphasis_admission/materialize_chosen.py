"""Write the selected acoustic decision for every clip from the numerically verified stop-2 report."""
import argparse,csv,gzip,hashlib,io,json,re
from pathlib import Path
from range_variants import digest,js,need,valid_digest

def materialize(report_path,decision_path,approved_sha,out,*,test=False):
    for p in (report_path,decision_path):need(Path(p).is_file(),"Missing selection or numeric stop-2 report")
    need(valid_digest(approved_sha) and digest(decision_path)==approved_sha,"The author's pre-registered selection digest differs")
    selection=js(decision_path);report=js(report_path)
    need(report["mode"]==("synthetic" if test else "scientific"),"Scientific and technical report are separated")
    need(selection.get("author_confirms_range") is True and str(selection.get("logbook_entry","")).strip() and selection["variants_report_sha256"]==digest(report_path),"No decision on this exact variants report")
    reg=report["clip_register"];rules=reg["column_order"];known=[x["rule"] for x in report["variants"]]
    need(known==rules and len(rules)==len(set(rules))==24 and selection["variant"] in rules,"Unknown or repeated variant")
    pos=rules.index(selection["variant"]);need(reg["file"]=="clip_urteile.csv.gz","Unrecognised registry")
    src=report_path.parent/reg["file"]
    need(digest(src)==reg["sha256"] and reg["rows"]==report["assigned"]["clips"]==17280,"Changed or incomplete clip register")
    mapping={"I":"pass","O":"fail","M":"missing","C":"missing"};seen=set(); counts={q:0 for q in set(mapping.values())}
    buffer=io.StringIO(newline="");w=csv.writer(buffer,lineterminator="\n");w.writerow(("id","audio_sha256","range_verdict"))
    with gzip.open(src,"rt",encoding="utf-8",newline="") as stream:
        read=csv.DictReader(stream)
        need(read.fieldnames==["id","audio_sha256","outcomes"],"Wrong clip-register schema")
        for r in read:
            i,h,s=r["id"],r["audio_sha256"],r["outcomes"]
            need(i and i not in seen and valid_digest(h) and len(s)==24 and set(s)<=mapping.keys(),"Invalid clip registry row")
            seen.add(i);verdict=mapping[s[pos]];counts[verdict]+=1;w.writerow((i,h,verdict))
    need(len(seen)==17280,"Missing clip verdict")
    expected=sum(r["range_passing_clips"] for r in report["cells"] if r["rule"]==selection["variant"])
    need(counts["pass"]==expected,"Materialized clip hits differ from the selected sheet")
    data=buffer.getvalue().encode("utf-8")
    if out.exists():need(out.read_bytes()==data,"A different selected output exists")
    else:
        with out.open("xb") as s:s.write(data)
    return dict(rows=len(seen),variant=selection["variant"],counts=counts,decision_sha256=approved_sha,range_table_sha256=digest(out))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--report",required=True,type=Path);p.add_argument("--decision",required=True,type=Path);p.add_argument("--decision-sha256",required=True);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args();print(json.dumps(materialize(a.report,a.decision,a.decision_sha256,a.out),sort_keys=True))
if __name__=="__main__":main()
