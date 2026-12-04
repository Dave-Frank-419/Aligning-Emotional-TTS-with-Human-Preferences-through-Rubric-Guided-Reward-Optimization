"""Report each retained timing interval with its denominator; compare full intervals only."""
import argparse
import json
import math
from pathlib import Path

FIELDS = ("training_updates_since_monitor","training_seconds_since_monitor","monitor_seconds")

def intervals(lines):
    live={}
    frequency=50
    latest_resume=None
    for line in lines:
        if not line.strip():continue
        row=json.loads(line)
        if row.get("event")=="start":
            frequency=int(row.get("args",{}).get("val_every",50))
            if frequency<1:raise ValueError("Invalid monitor rhythm")
        if row.get("event")=="resumed":
            checkpoint=int(row["step"])
            live={k:v for k,v in live.items() if k<=checkpoint}
            latest_resume=checkpoint
            continue
        if not any(k in row for k in FIELDS):continue
        if not all(k in row for k in ("step",*FIELDS)):raise ValueError("Incomplete interval entry")
        step=int(row["step"]);count=row[FIELDS[0]]
        train=float(row[FIELDS[1]]);measure=float(row[FIELDS[2]])
        if type(count) is not int or count<1 or count>frequency or train<=0 or measure<=0 or not math.isfinite(train+measure):
            raise ValueError("Invalid number of measured updates or wall-clock time")
        if step in live:raise ValueError("Duplicate monitor event without a resume record")
        classification=("complete" if count==frequency else "partial after a resume" if latest_resume is not None
                        and step-count==latest_resume else "partial interval")
        live[step]=dict(step=step,updates=count,expected_updates=frequency,training_seconds=train,monitor_seconds=measure,
                        kind=classification,share=(measure/(train+measure) if count==frequency else None))
        latest_resume=None
    return [v for _,v in sorted(live.items())]

def read(lines):
    rows=intervals(lines)
    full=[r for r in rows if r["kind"]=="complete"]
    first=full[0] if full else {}
    fraction=first.get("share")
    return dict(first_complete_block_ends_at=first.get("step"),updates=first.get("updates"),training_seconds=first.get("training_seconds"),
                monitor_seconds=first.get("monitor_seconds"),share=fraction,
                at_most_one_tenth=(9*first["monitor_seconds"]<=first["training_seconds"] if full else None),
                action="Report timing with the tested monitor schedule" if full else "Await first full interval",
                intervals=rows,partial_intervals=[r for r in rows if r["kind"]!="complete"])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("log",type=Path,nargs="?");p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        def block(s,t,m,n=50):return {"step":s,"training_updates_since_monitor":n,"training_seconds_since_monitor":t,"monitor_seconds":m}
        def ck(entries):return read(map(json.dumps,entries))
        assert ck([block(50,90,10)])["at_most_one_tenth"]
        assert not ck([block(50,90,10.00001)])["at_most_one_tenth"]
        assert ck([block(50,90,15),{"event":"resumed","step":0},block(50,90,5)])["at_most_one_tenth"]
        partial=ck([{"event":"resumed","step":2},block(50,80,40,48),block(100,190,10)])
        assert partial["first_complete_block_ends_at"]==100 and partial["partial_intervals"][0]["kind"]=="partial after a resume"
        assert partial["intervals"][0]["share"] is None and ck([block(50,10,1,7)])["share"] is None
        for bad in ([block(50,0,9)],[block(50,99,5),block(50,99,6)]):
            try:ck(bad)
            except ValueError:pass
            else:raise AssertionError
        print("PASS: clocks, denominator, shortened and rolled back intervals")
    else:
        if not args.log:p.error("log is required")
        with args.log.open(encoding="utf-8-sig") as src:print(json.dumps(read(src),indent=2))
