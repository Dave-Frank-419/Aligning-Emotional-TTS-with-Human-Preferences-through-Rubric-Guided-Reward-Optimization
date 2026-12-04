"""Read the first complete, retained 50-update timing window and list all trailing or shortened intervals."""
from importlib.util import module_from_spec,spec_from_file_location
import json
from pathlib import Path
import sys
if len(sys.argv)!=2:raise SystemExit("usage: read_first_window.py /path/to/log.jsonl")
here=Path(__file__).resolve().parent
reader=here/"read_monitor_share.py"
spec=spec_from_file_location("timing",reader);m=module_from_spec(spec);spec.loader.exec_module(m)
p=Path(sys.argv[1]);raw=p.read_bytes();complete,sep,tail=raw.rpartition(bytes([10]))
report=m.read((complete+sep).decode("utf-8-sig").splitlines())
print("Incomplete bytes at the live end:",len(tail))
for entry in report["intervals"]:
    print("Update",entry["step"],"measured",entry["updates"],"of",entry["expected_updates"],"updates;",entry["kind"])
if report["share"] is None:print("No complete cost interval on the retained trajectory yet.");raise SystemExit(0)
t=report["training_seconds"];v=report["monitor_seconds"]
print(f"First full block ends at {report['first_complete_block_ends_at']}: training {t:.2f} s, monitor {v:.2f} s, "
      f"monitor/(training+monitor) {100*v/(t+v):.2f}%, monitor/training {100*v/t:.2f}%.")
print("Descriptive reading. The six flow times, cap and 50-update schedule remain the registered recipe.")
