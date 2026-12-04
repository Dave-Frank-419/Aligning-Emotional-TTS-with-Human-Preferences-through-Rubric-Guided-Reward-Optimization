"""Calibrate the two registered criteria on the six-voice supervised parent at draw 61."""
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
from admission_paths import SCORING, REVISION
from grid_requests import CHAIN, INPUT_PIN, PARENT, selected

EMOTIONS = ("neutral", "angry", "happy", "sad", "surprise")
VOICES = {11, 13, 15, 16, 18, 20}
STAGES = {"detector", "whisper", "wavlm", "audiojev", "acoustics"}


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def maximum_integer_below(limit):
    return (limit.numerator - 1) // limit.denominator


def calibrate(rows):
    cells = {}
    for row in rows:
        key = (int(row["speaker"]), int(row["slot"]), row["emotion"])
        panel = cells.setdefault(key, {})
        arm = (row["role"], int(row["marker_guidance"]))
        need(arm not in panel, "Doppelte Bedingung im selben Kontext")
        panel[arm] = row
    arms = {(r, g) for r in ("usual", "alternate") for g in (0, 128)} | {("unmarked", 0)}
    need(len(cells) == 180 and {k[0] for k in cells} == VOICES and
         len({k[1] for k in cells}) == 6 and {k[2] for k in cells} == set(EMOTIONS),
         "Die sechs Stimmen, sechs Sätze und fünf Emotionen sind unvollständig")
    reports = {}
    for key, panel in cells.items():
        need(set(panel) == arms, f"Unvollständige Bedingungen in {key}")
        for field in ("shared_input_sha256", "text", "usual_position", "alternate_position", "words"):
            need(len({r[field] for r in panel.values()}) == 1, f"Verschiedene Eingaben in {key}: {field}")
        for row in panel.values():
            flags = [row["unique_top_" + name] for name in ("usual", "alternate")]
            need(row["measured"] in ("0", "1") and all(v in ("0", "1") for v in flags) and
                 sum(map(int, flags)) <= int(row["measured"]), "Ungültiges eindeutiges Detektorwort")
    for group in ("alle", *EMOTIONS):
        part = [p for k, p in cells.items() if group == "alle" or k[2] == group]
        n = len(part)
        counts = {}
        for role, strength in sorted(arms):
            current = [p[role, strength] for p in part]
            counts[f"{role}_{strength}"] = {name: sum(int(r["unique_top_" + name]) for r in current)
                                          for name in ("usual", "alternate")}
            counts[f"{role}_{strength}"]["measured"] = sum(int(r["measured"]) for r in current)
        u = counts["alternate_0"]["alternate"]
        v = counts["alternate_128"]["alternate"]
        reports[group] = dict(n=n, U=u, V=v, local_midpoint_count=(u + v + 1) // 2,
                              local_half_gap=str(Fraction(v - u, 2 * n)), arms=counts)
    total = reports["alle"]
    need(total["V"] > total["U"], f"Keine positive Kalibrierung: U={total['U']}, V={total['V']} von 180")
    gain = Fraction(total["V"] - total["U"], 2 * total["n"])
    for group, row in reports.items():
        bound = gain / 2 if group == "alle" else gain
        row["strict_unmarked_drift_fraction"] = str(bound)
        row["max_abs_unmarked_count_change"] = maximum_integer_below(row["n"] * bound)
    return dict(draw=61, contexts=180, voices=sorted(VOICES), bar1_minimum=total["local_midpoint_count"],
                pooled_half_gap=str(gain), groups=reports)


def calculate(parent_dir: Path, out_dir: Path) -> dict:
    src = Path(parent_dir)
    out_dir = Path(out_dir)
    seal = json.loads((src / "receipt.json").read_bytes())
    render = seal["render"]
    issued = SCORING / "export_inputs/requests.jsonl"
    draws = seal["draws"]
    need(seal["outputs"] == {p: sha(src / p) for p in ("per_clip.csv", "acoustics.csv")}, "Prüfsumme der Ausgangstabellen weicht ab")
    need(seal["checkpoint_sha256"] == render["checkpoint_sha256"] == PARENT and
         seal["step"] == render["training_step"] == 16000 and render["role"] == "supervised_parent" and
         render["origin"] == CHAIN and render["pair_tables"] is None, "Falsches Ausgangsmodell")
    need(seal["request_sha256"] == sha(issued) == render["issued_sha256"] and
         render["input_pin"] == INPUT_PIN == sha(issued.with_name("receipt.json")) and
         render["code_sha256"] == json.loads((REVISION/"inputs/render_sources.json").read_bytes())["full_code"],
         "Falsche Auftrags- oder Programmfassung")
    need(set(seal["sources"]) == STAGES and render["draws"] == draws, "Unvollständige Messkette oder abweichende Ziehung")
    with issued.open(encoding="utf-8") as stream:
        expected = {r["id"]: r for r in selected([json.loads(s) for s in stream], draws, PARENT)}
    rows = read_csv(src / "per_clip.csv")
    ac = read_csv(src / "acoustics.csv")
    identity = {r["id"]: r["sha256"] for r in ac}
    need(set(expected) == set(identity) == {r["id"] for r in rows} and
         len(ac) == len(rows) == len(expected) == seal["assigned"] == render["n"] == 900 * len(draws),
         "Falsche oder doppelte Zeilen im Ausgangsraster")
    for r in rows:
        w = expected[r["id"]]
        need(all(str(r[k]) == str(w[k]) for k in ("speaker", "slot", "emotion", "text", "role", "seed_offset", "usual_position", "alternate_position")) and
             int(r["marker_guidance"]) == w["marker_guidance"] and r["assigned"] == "1" and
             r["training_step"] == "16000" and r["checkpoint_sha256"] == PARENT and
             identity[r["id"]] == r["audio_sha256"], f"Falsche Zuordnung: {r['id']}")
    result = calibrate([r for r in rows if int(r["seed_offset"]) == 61])
    result["source_receipt_sha256"] = sha(src / "receipt.json")
    result["source_tables_sha256"] = seal["outputs"]
    out_dir.mkdir(exist_ok=True, parents=True)
    lines = ["## Schwellen aus dem überwachten Ausgangsmodell", "",
             "Sechs Stimmen, sechs Sätze, fünf Emotionen und die vorab festgelegte Ziehung 61. U und V zählen, wie oft das alternativ markierte Wort allein vorn lag, einmal ohne zusätzliche Führung und einmal mit Stärke 128. Jeder Auftrag zählt.", "",
             "| Gruppe | Kontexte | U | V | Halbweg, aufgerundet | Zulässige absolute Verschiebung ohne Marker, strikt kleiner als | Maximaler Unterschied in Treffern |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for group, r in result["groups"].items():
        lines.append(f"| {group} | {r['n']} | {r['U']} | {r['V']} | {r['local_midpoint_count']} | {r['strict_unmarked_drift_fraction']} | {r['max_abs_unmarked_count_change']} |")
    lines += ["", f"Für die erste Schranke gelten {result['bar1_minimum']} von 180 über alle Emotionen und eine Untergrenze über null im gepaarten 95-%-Intervall über 36 Sprecher-Satz-Blöcke (10.000 Ziehungen). Die Halbwege einzelner Emotionen dienen der Beschreibung.",
              "Für die zweite Schranke gelten die angegebenen Verschiebungsgrenzen jeweils für beide Zielwörter ohne Marker. Mit Marker müssen die mittleren Treffergewinne gegenüber dem Ausgangsmodell für beide Zielwörter positiv sein.", "",
              "| Gruppe | Markierung und Stärke | Messbar | Übliches Wort allein vorn | Alternativwort allein vorn | Alle Aufträge |",
              "|---|---|---:|---:|---:|---:|"]
    names = {"unmarked_0": "ohne Marker", "usual_0": "übliches Wort, 0", "usual_128": "übliches Wort, 128",
             "alternate_0": "Alternativwort, 0", "alternate_128": "Alternativwort, 128"}
    for group, r in result["groups"].items():
        for key, name in names.items():
            a = r["arms"][key]
            lines.append(f"| {group} | {name} | {a['measured']} | {a['usual']} | {a['alternate']} | {r['n']} |")
    for filename, value in (("bars.json", json.dumps(result, indent=2, ensure_ascii=False)), ("bars.md", "\n".join(lines))):
        with (out_dir / filename).open("x", encoding="utf-8", newline="\n") as f:
            f.write(value + "\n")
    return result
