"""Wait for one durable, logged trainer export and register its numeric measurement."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

STEPS = (*range(1800, 13500, 1800), 13500)
PARENT = "685f017cb526964692cbbf57d69cc1291bdda5f67305eaee3b59460192a78cef"
DIRECTED = "d4bfb7987fa7e59a95883d85fde6f40f25c7b8b29946f075e50a81c0ce1a02df"
# In the order used in prepare_long_inputs.py and saved in the generation checkpoint.
TABLES = {
    "neutral": "4dda045c8eaa0bb539c9d8152c0748fdffac6f77f09dd23ee23d742d5b8b4db2",
    "angry": "9de027e2b3fcd8fba1f239f74cdba48e79ee97992c3c30e00663f0650477a923",
    "happy": "7f5ac5c9a5e5b8f25459d519cebde950d42847a2166e65d0973537d41e4728bc",
    "sad": "3225f63893077240429038a930898cc587cccf734918cf1d2b8d66cbd50b3be9",
    "surprise": "d38a0dd54725c79de0620fa098ff5a893434f01069f76065ccfd30c55ba610dd",
}
POLL_SECONDS = 30
STOP_QUIET_SECONDS = 300
# Leave five minutes before Slurm's 10-hour limit to persist a distinct timeout failure.
TIMEOUT_SECONDS = 9 * 3600 + 55 * 60


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def encoded(record):
    # The manual registration used these exact bytes.
    return (json.dumps(record, indent=2, sort_keys=True) + "\n").encode()


def publish(path, record, *, replace=False):
    """Flush before publishing. The same-directory hard link never overwrites an old config."""
    raw = encoded(record)
    if path.exists() and path.read_bytes() == raw:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".register_", delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            tmp.write(raw)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        if os.name == "posix":
            pending.chmod(0o644)
        if replace:
            os.replace(pending, path)
        else:
            try:
                os.link(pending, path)
            except FileExistsError:
                check(path.read_bytes() == raw, "Conflicting existing registration: " + str(path))
    finally:
        pending.unlink(missing_ok=True)


class Events:
    """Only complete JSON lines. A torn last line stays unread until repaired by the trainer."""

    def __init__(self, step):
        self.step = step
        self.reset()

    def reset(self):
        self.signature = None
        self.offset = 0
        self.tail = b""
        self.saved = False
        self.end = None
        self.resumed = None

    def scan(self, path):
        try:
            opened = path.open("rb")
        except FileNotFoundError:
            # The trainer can rotate a pre-checkpoint log just as this poll opens it.
            self.reset()
            return
        with opened as stream:
            stat = os.fstat(stream.fileno())
            sig = (stat.st_dev, stat.st_ino)
            stream.seek(max(0, self.offset-len(self.tail)))
            if sig != self.signature or stat.st_size < self.offset or stream.read(len(self.tail)) != self.tail:
                self.reset()
            self.signature = sig
            stream.seek(self.offset)
            while True:
                line = stream.readline()
                if not line.endswith(b"\n"):
                    break
                record = json.loads(line)
                event = record.get("event")
                if event == "saved" and record.get("step") == self.step:
                    check(record.get("file") == f"model_{self.step}.pt", "Unexpected checkpoint name in saved event")
                    self.saved = True
                elif event == "end":
                    check(record.get("steps") == 13500, "Terminal event of a different training budget")
                    self.end = "trainer_end"
                elif event == "resumed":
                    self.end = None
                    self.resumed = record["step"]
                elif event == "stopped by the file STOP":
                    self.end = "trainer_acknowledged_STOP"
                # A nonfinite/disk failure or a time limit can still lead to a resumed training job.
                self.offset = stream.tell()
            stream.seek(max(0,self.offset-96))
            self.tail = stream.read(min(self.offset,96))


def trainer_is_active(run):
    """Probe the wrapper's existing exclusive flock without writing to the trainer directory."""
    import fcntl
    try:
        stream = (run/".submit.lock").open("rb")
    except FileNotFoundError:
        return False
    with stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(stream, fcntl.LOCK_UN)
    return False


def stop_unchanged(run, now, quiet, active):
    stop = run/"STOP"
    if not stop.is_file():
        return False
    newest = max(p.stat().st_mtime for p in (stop, run/"log.jsonl") if p.is_file())
    return now - newest >= quiet and not active(run) and stop.is_file()


def register_config(run, parent_path, receipt_path, step, weight, identity):
    parent = read(parent_path)
    root = run.parents[2]
    check(run == root/"emphasis_runs_long_20261204/runs/six_voice_emphasis", "Unexpected training folder")
    check(parent_path == root/"emphasis_measurement_inputs/config_parent.json"
          and receipt_path == root/"emphasis_runs_long_20261204/bundle/long/receipt.json", "Unexpected evidence paths")
    check(parent["state"] == dict(checkpoint_sha256=PARENT, step=16000, pair_tables=None)
          and parent["draws"] == [61], "Unexpected supervised parent configuration")
    receipt = read(receipt_path)
    pairs = receipt["historical_provenance"]["pair_tables_sha256"]
    check(receipt["accepted_directed_table_receipt_sha256"] == DIRECTED and pairs == list(TABLES.values()),
          "Unexpected approved table provenance")
    for emotion, expected in TABLES.items():
        check(sha(receipt_path.parent/(emotion+".csv")) == expected, "Changed training pair table for " + emotion)
    return dict(parent, state=dict(checkpoint_sha256=identity, step=step, pair_tables=pairs),
                checkpoint=str(weight), draws=[61], export_output=str(root/"emphasis_state_measurements"/identity/"draw61"))


def wait(run, parent, tables, step, dest, existing, *, pause=time.sleep, monotonic=time.monotonic,
         wall=time.time, active=trainer_is_active, timeout=TIMEOUT_SECONDS, poll=POLL_SECONDS, quiet=STOP_QUIET_SECONDS):
    check(step in STEPS, "Unregistered export step")
    event = Events(step)
    log, weight = run/"log.jsonl", run/f"model_{step}.pt"
    until = monotonic() + timeout
    while True:
        if (run/".pool").exists():
            check((run/".pool").read_text().strip() == "long", "Different registered pool")
        event.scan(log)
        if event.saved and weight.is_file():
            initial = weight.stat()
            check(initial.st_size > 0, "Empty saved weight file")
            identity = sha(weight)
            final = weight.stat()
            check((initial.st_dev,initial.st_ino,initial.st_size,initial.st_mtime_ns) ==
                  (final.st_dev,final.st_ino,final.st_size,final.st_mtime_ns), "Weight changed during registration")
            config = register_config(run, parent, tables, step, weight, identity)
            path = dest/"config.json"
            publish(path, config)
            record = dict(step=step, checkpoint_sha256=identity, config=str(path), config_sha256=sha(path))
            prior = existing(config)
            if prior is not None:
                return dict(record,status="already_measured",reason="verified_existing_numeric_archive",
                            archive=str(prior["path"]),sha256=prior["sha256"],bytes=prior["bytes"])
            return dict(record,status="ready",reason="trainer_saved_and_file_verified")
        if event.resumed is not None and event.resumed >= step and weight.is_file() and not event.saved:
            raise ValueError(f"Recovered numbered weight without required saved event at update {step}")
        terminal = event.end
        if terminal == "trainer_acknowledged_STOP" and not (run/"STOP").is_file():
            terminal = None
        if not terminal and stop_unchanged(run,wall(),quiet,active):
            terminal = "STOP_unchanged_and_trainer_lock_free"
        if terminal:
            check(not event.saved and not weight.exists(), "Ended with unmatched saved event or weight file")
            return dict(status="not_produced",step=step,reason=terminal)
        remaining = until-monotonic()
        if remaining <= 0:
            raise TimeoutError("No complete export or terminal training evidence before the waiter deadline")
        pause(min(poll,remaining))


@contextmanager
def exclusive(path):
    import fcntl
    with path.open("a+b") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def execute(args, existing, *, guard=exclusive, **clock):
    run,parent,tables,work = [p.resolve() for p in (args.run,args.parent_config,args.tables,args.work)]
    check(not work.is_relative_to(run) and not work.is_relative_to(tables.parent), "Write outside the training and bundle folders")
    check(args.step in STEPS, "Unregistered update")
    dest = work/str(args.step)
    dest.mkdir(parents=True,exist_ok=True)
    with guard(dest/"registration.lock"):
        error = dest/"registration_error.json"
        status = dest/"registration_status.json"
        try:
            result = wait(run,parent,tables,args.step,dest,existing,**clock)
            if status.exists():
                old = read(status)
                compatible = (old.get("status") == "ready" and result["status"] == "already_measured"
                              and old["config_sha256"] == result["config_sha256"])
                check(old == result or compatible, "Conflicting completed registration")
            publish(status,result,replace=True)
            error.unlink(missing_ok=True)
            return result
        except Exception as exc:
            publish(error,dict(step=args.step,stage="registration",reason=str(exc),exception=type(exc).__name__),replace=True)
            raise


if __name__ == "__main__":
    from export_index import verify_existing
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run","parent-config","tables","work"):
        parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--step",type=int,required=True,choices=STEPS)
    args = parser.parse_args()
    print(json.dumps(execute(args,verify_existing),sort_keys=True),flush=True)
