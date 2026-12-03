"""Summarise ordered training comparisons and the last monitored margins in each block."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

TIMES = ("0.02", "0.05", "0.1")
MARGINS = tuple(f"{part}_D_t{time}" for part in ("train", "val") for time in TIMES)


def updates(path):
    """A resume event rolls the display back to the durable optimizer step."""
    records = {}
    with path.open(encoding="utf-8-sig") as source:
        for index, line in enumerate(source, 1):
            if not line.endswith(chr(10)):
                break
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path.name}, invalid complete line {index}") from exc
            if row.get("event") == "resumed":
                step = row["step"]
                records = {k: v for k, v in records.items() if k <= step}
            elif "ordered" in row and "event" not in row:
                step = row["step"]
                if step in records:
                    raise ValueError(f"Duplicate update {step} without a resume event")
                records[step] = row
    return records


def summarise(records, first, last):
    rows = [records[i] for i in range(first, last + 1) if i in records]
    if not rows:
        return None
    monitored = next((row for row in reversed(rows) if all(k in row for k in MARGINS)), None)
    value = fmean(r["ordered"] for r in rows)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Invalid ordered fraction")
    return dict(n=len(rows), ordered=value,
                monitor_step=monitored["step"] if monitored else None,
                margins=[monitored[k] for k in MARGINS] if monitored else None)


def display(label, summary):
    if summary is None:
        return f"{label}  (no observations)"
    margins = summary["margins"]
    detail = "monitor pending"
    if margins is not None:
        vals = [f"{value:+.3f}" for value in margins]
        detail = f"monitor {summary['monitor_step']}   " + " ".join(vals[:3]) + "  |  " + " ".join(vals[3:])
    return f"{label:13}  {summary['ordered']:.3f}  ({summary['n']:3} updates)   {detail}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="run log.jsonl")
    parser.add_argument("--references", type=Path, required=True, help="transferred monitor_reference.json")
    parser.add_argument("--stop-reason", help="explicitly request a clean stop after the current update")
    args = parser.parse_args()
    refs = json.loads(args.references.read_text(encoding="utf-8"))
    if refs["times"] != list(TIMES):
        raise ValueError("Reference monitor times differ")
    current = updates(args.log)
    if not current:
        print("No completed training updates yet.")
        return
    print("Ordered fraction per update; margins at t=0.02, 0.05 and 0.1: training | held out. More negative D favours the requested ordering.")
    for first in range(1, max(current) + 1, 100):
        last = first + 99
        print(f"Updates {first} to {last}")
        print(display("current", summarise(current, first, last)))
        for key in ("first emphasis", "fourth pitch"):
            baseline = refs["blocks"][key].get(str(last))
            if baseline is not None:
                print(display(key, baseline))
    print("Historical ordering fractions for 1-100 / 101-300 / 301-600 / 601-900:")
    for key, values in refs["published_ranges"].items():
        print(key, " / ".join(f"{v:.2f}" for v in values))
    if args.stop_reason is not None:
        run = args.log.parent
        if not args.stop_reason.strip() or args.log.name != "log.jsonl" or not (run / ".pool").is_file():
            raise ValueError("A stop needs a reason and the log of a named cluster run")
        if (run / ".pool").read_text().strip() not in ("first", "wide"):
            raise ValueError("Unrecognised run identity")
        with (run / "STOP").open("x", encoding="utf-8") as handle:
            handle.write(args.stop_reason.strip() + chr(10))
        print("STOP requested. Check the trainer log for its acknowledgement.")


if __name__ == "__main__":
    main()
