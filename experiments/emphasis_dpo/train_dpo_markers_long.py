# Derived from experiments/emphasis_dpo/train_dpo_markers.py, commit 8078e42265905cc7b93ee751e7d0bdb100b35bd7, SHA-256 1bd5484feae2a86c86ad7d697b28cb637b33a419f7fc0ef145497d7ea8f205af. Differences: pool-wide slot draw, per-emotion exposure, capped monitors and timing.
"""Train the coupled word-emphasis comparisons or validate all inputs on the CPU.

The two marker positions in a slot share a time and noise draw. Compare the
policy and frozen parent on the generated frames of each matched rendition.
Compute a separate supervised gradient on the original real-speech replay.
"""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import time
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from omegaconf import OmegaConf

import clipped_sum
import preference_markers as markers
import slot_training
from portable_inputs_long import PortableInputs
from replay_dataset import load_replay
from marker_model import DATASET
from f5_tts.model.modules import MelSpec
from f5_tts.model.utils import list_str_to_idx


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--bundle", required=True, help="Verified portable input directory")
parser.add_argument("--pool", required=True, choices=["long"])
parser.add_argument("--run", required=True, help="Separate writable output directory")
parser.add_argument("--steps", type=int, required=True)
parser.add_argument("--save", default="")
parser.add_argument("--state-every", type=int, default=100)
parser.add_argument("--min-free-gb", type=float, default=5.0)
parser.add_argument("--check", action="store_true", help="Validate sources, model, pairs, replay and restart on CPU")
parser.add_argument("--resume", action="store_true")
parser.add_argument("--beta", type=float, default=1000.)
parser.add_argument("--lr", type=float, default=1e-5)
parser.add_argument("--warmup", type=int, default=75)
parser.add_argument("--pairs-per-step", type=int, required=True)
parser.add_argument("--slot-draw", choices=["all"], required=True)
parser.add_argument("--sft-items", type=int, default=8)
parser.add_argument("--sft-weight", type=float, default=2.5)
parser.add_argument("--sft-mix", type=float, default=1.0)
parser.add_argument("--val-every", type=int, default=50)
parser.add_argument("--val-max", type=int, default=0)
parser.add_argument("--monitor-times", default="0.02,0.05,0.1")
parser.add_argument("--mem-gb", type=float, default=10.5)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--level-match", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--couple-slots", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--separate-clipping", action=argparse.BooleanOptionalAction, default=True)
args = parser.parse_args()
inputs = PortableInputs(Path(args.bundle), args.pool)
args.start = str(inputs.parent)
args.dataset = DATASET
args.esd = str(inputs.esd)
args.pairs = ",".join(map(str, inputs.tables))
args.marker_labels = str(inputs.labels)
args.anchor, args.anchor_items, args.anchor_weight = "", 0, 0.0
inputs.verify_recipe(vars(args))
inputs.verify_files()
run, ESD = Path(args.run), Path(args.esd)
if run.resolve() == Path(inputs.legacy_state).resolve().parent:
    raise ValueError("The original state directory is read-only")
save_at = {int(s) for s in args.save.split(",") if s}
MONITOR_TIMES = tuple(float(t) for t in args.monitor_times.split(","))
if args.state_every < 1 or args.steps < 1 or args.min_free_gb < 0 or any(s < 1 or s > args.steps for s in save_at):
    raise ValueError("Invalid training budget, state interval, disk reserve or weight export")
if not args.check and not args.resume and ((run / "log.jsonl").exists() or (run / "state.pt").exists()):
    raise ValueError("An existing run requires --resume")
if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
    raise ValueError("The cluster trainer requires offline mode")

# Track all imported local training code, including models and replay. The
# original source identities in the input receipt remain distinct.
modules = ("train_dpo_markers_long.py", "preference_markers.py", "slot_training.py", "clipped_sum.py",
           "marker_model.py", "replay_dataset.py", "portable_inputs_long.py")
module_hashes = {name: markers.digest(Path(__file__).with_name(name)) for name in modules}
portable_provenance = {"input_digest": inputs.digest, "code": module_hashes}
restart = None
legacy_restart = False
if args.resume:
    state_path = run / "state.pt"
    legacy_restart = inputs.is_legacy_state(state_path)
    inputs.verify_resume(state_path, legacy=legacy_restart)
    restart = torch.load(state_path, map_location="cpu", mmap=args.check, weights_only=False)
    markers.check_resume(restart, vars(args), inputs, portable_provenance, legacy_restart)

dev = "cpu" if args.check else "cuda"
if not args.check:
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
cfg = OmegaConf.load(str(files("f5_tts").joinpath("configs/F5TTS_v1_Base.yaml")))
marker_origin = dict(inputs.ancestry)
model, parent_training = markers.build_marked(inputs, dev)
if not args.check:
    ref, _ = markers.build_marked(inputs, dev)
    ref.eval().requires_grad_(False)
assert all(q.requires_grad for q in model.parameters()), "a parameter of the policy is frozen"  # Ye et al.: all parameters are trained
model.emo_drop_prob = 0.1  # the baseline runs trained with --emo_drop_prob 0.1; the other dropout rates are the class defaults
assert (model.audio_drop_prob, model.cond_drop_prob) == (0.3, 0.2)
mel_spec = MelSpec(**OmegaConf.to_container(cfg.model.mel_spec))


def wave_of(path):  # as dataset.py: mono, 24 kHz
    audio, sr = torchaudio.load(str(path))
    audio = audio.mean(0, keepdim=True)
    if sr != mel_spec.target_sample_rate:
        audio = torchaudio.functional.resample(audio, sr, mel_spec.target_sample_rate)
    return audio


def mel_of(path, gain=1.0):  # mel of a file (d x t); gain scales the waveform first
    return mel_spec(wave_of(path) * gain).squeeze(0).cpu()


def level_gains(winner, loser):
    """Gains that set both clips of a pair to their common level (the geometric mean of their RMS values); returns the
    two gains and the level gap in dB before."""
    rw, rl = (float(wave_of(q).pow(2).mean().sqrt()) for q in (winner, loser))
    common = math.sqrt(rw * rl)
    return common / rw, common / rl, 20 * math.log10(rw / rl)


# ---------------------------------------------------------------------------------------------------------- the pairs
names = [Path(f).stem for f in args.pairs.split(",")]  # a group = one table (one emotion)
table = pd.concat([pd.read_csv(f,**({"float_precision":"round_trip"} if args.marker_labels else {})).assign(group=g) for g, f in enumerate(args.pairs.split(","))], ignore_index=True)
if args.marker_labels:
    if names!=["neutral","angry","happy","sad","surprise"] or any(
            set(table.loc[table.group==g,"emotion"]) - {name} for g,name in enumerate(names)):
        raise ValueError("Expected five emotion groups with the registered names and order")
pairs, gaps = [], []
has_vectors = "emo_vec" in table.columns  # the pairs carry the vector they were generated with: then every pair must name its file
for key in ("winner", "loser", "prompt_wav", "emo_vec"):
    table[key] = table[key].map(lambda path: str(inputs.resolve(path)))
for r in table.itertuples():
    gw, gl, gap = level_gains(r.winner, r.loser)
    gaps.append(gap)
    pairs.append(markers.marker_record(r, mel_spec, mel_of, gw, gl, ESD, marker_origin["parent_sha256"]))
train_pairs, val_pairs = [x for x in pairs if x["split"] == "train"], [x for x in pairs if x["split"] == "val"]
marker_val_texts=[]
if args.marker_labels:
    registered=inputs.splits
    marker_val_texts=registered["validation"]
    if not {x["target_text"] for x in train_pairs}<=registered["train"] or not {x["target_text"] for x in val_pairs}<=marker_val_texts:
        raise ValueError("Pair transcript is outside its registered split")
    if not val_pairs:
        raise ValueError("No validation slot in the whole pool; the held-out monitor has no support")
if args.couple_slots and args.marker_labels and args.val_max:
    if args.val_max < 2:
        raise ValueError("The monitor cap must allow both uses of a slot")
    slots, mates = slot_training.paired_slots(val_pairs)
    picker = random.Random(11)
    chosen_val = [i for group in slots for i in picker.sample(group, min(len(group), args.val_max//2))]
    val_pairs = [val_pairs[k] for i in chosen_val for k in (i, mates[i])]
elif args.val_max:  # the monitors on at most this many held-out pairs per table, one fixed draw
    pick, held = random.Random(11), len(val_pairs)
    val_pairs = [x for g in range(len(names)) for v in [[x for x in val_pairs if x["group"] == g]] for x in (v if len(v) <= args.val_max else pick.sample(v, args.val_max))]
    print(f"held-out pairs: {held}; the monitors use {len(val_pairs)} of them (at most {args.val_max} per table, a fixed draw)", flush=True)
watch_pairs = random.Random(7).sample(train_pairs, min(24, len(train_pairs)))  # training pairs that are measured like the held-out ones
if args.level_match:
    print(f"level matched inside every pair: the winner was louder by {np.mean(gaps):+.2f} dB on average (SD {np.std(gaps):.2f}); now 0", flush=True)
groups = [[i for i, x in enumerate(train_pairs) if x["group"] == g] for g in range(len(names))]  # indices of the training pairs of each table
print(f"pairs: {len(train_pairs)} for training, {len(val_pairs)} held out" + ("" if len(names) == 1 else "; per table: " + ", ".join(f"{n} {len(i)}" for n, i in zip(names, groups))), flush=True)
assert train_pairs and val_pairs, "The pool needs training and validation slots"
partner = {}  # --couple-slots: for every training use the other use of its slot (the same two clips with exchanged roles, under the other request code)
if args.couple_slots and args.marker_labels:
    slot_groups, partner = slot_training.paired_slots(train_pairs)
    slot_training.paired_slots(val_pairs)
    slot_groups = [[i for group in slot_groups for i in group]]
    if len(slot_groups[0]) < args.pairs_per_step:
        raise ValueError("Insufficient distinct training slots for one pooled update")
    usual_rows = table.loc[table.role == "usual"]
    speaker_ids = (11, 13, 15, 16, 18, 20)
    if not set(usual_rows.speaker.astype(int)) <= set(speaker_ids):
        raise ValueError("Unexpected speaker in long-run pair tables")
    supply = {split: {emotion: {str(voice): int(((usual_rows.split == split) &
              (usual_rows.emotion == emotion) & (usual_rows.speaker.astype(int) == voice)).sum())
              for voice in speaker_ids} for emotion in names} for split in ("train", "val")}
    held_ids = [q["slot_id"] for q in val_pairs if q["role"] == "usual"]
    draw_record = dict(slot_draw=args.slot_draw, admitted_slots=supply, monitor_slots=held_ids)
    print(json.dumps(draw_record, sort_keys=True), flush=True)
def pair_batch(q, gen, t=None):
    """The two sequences of one pair (winner, loser) as one batch of two, with the same noise and the same time step."""
    x1 = torch.stack([q["w"], q["l"]]).to(dev)  # 2 n d
    n = x1.shape[1]
    x0 = torch.randn(1, n, x1.shape[2], device=dev, generator=gen).expand(2, -1, -1)
    time_ = (torch.rand(1, device=dev, generator=gen) if t is None else torch.full((1,), t, device=dev)).expand(2)
    span = (torch.arange(n, device=dev) >= q["pf"])[None].expand(2, -1)  # the target frames; the prompt is the condition
    tb = time_[:, None, None]
    return dict(x=(1 - tb) * x0 + tb * x1, flow=x1 - x0, cond=torch.where(span[..., None], torch.zeros_like(x1), x1),
                text=list_str_to_idx([q["text"], q["text"]], model.vocab_char_map).to(dev), time=time_,
                mask=torch.ones(2, n, dtype=torch.bool, device=dev), emo=q["emo"][None].expand(2, -1).to(dev), span=span,
                ctrl=None if q.get("ctrl") is None else q["ctrl"][None].expand(2, -1).to(dev), **markers.marker_kwargs(q,2,dev))  # both members carry the request they were generated with


def err(m, b):  # per sequence: mean squared error of the predicted flow on the target frames (CHOICE: mean, not sum)
    pred = markers.field(m,b,x=b["x"], cond=b["cond"], text=b["text"], time=b["time"], drop_audio_cond=False, drop_text=False, mask=b["mask"], emo=b["emo"],
                         ctrl=b.get("ctrl"))
    return (((pred - b["flow"]) ** 2).mean(-1) * b["span"]).sum(1) / b["span"].sum(1)


def margin(q, gen, t=None):
    """D of one pair, the policy's errors (winner, loser) with gradient and the reference's errors without."""
    b = pair_batch(q, gen, t)
    with torch.no_grad():
        er = err(ref, b)
    em = err(model, b)
    return (em[0] - er[0]) - (em[1] - er[1]), em, er


@torch.no_grad()
def monitor(items):
    """The same noise and time steps at every call, so that the numbers of two calls can be compared."""
    was = model.training
    model.eval()
    gen, D, dw, dl, P = torch.Generator(device=dev).manual_seed(12345), [], [], [], []
    at_time = {t: dict(D=[], P=[]) for t in MONITOR_TIMES}  # the same quantities at every flow time on its own
    for q in items:
        d3, p3 = [], []
        for t in MONITOR_TIMES:
            d, em, er = margin(q, gen, t)
            d3.append(float(d)), dw.append(float(em[0] / er[0] - 1)), dl.append(float(em[1] / er[1] - 1)), p3.append(float(em[0] - em[1]))
            at_time[t]["D"].append(float(d)), at_time[t]["P"].append(float(em[0] - em[1]))
        D.append(float(np.mean(d3)))  # one number per pair
        P.append(float(np.mean(p3)))  # the policy's error on the winner minus its error on the loser
    model.train(was)
    D = np.array(D)
    if not len(D):  # an empty group: the size 0 says that the zeros are no measurement
        return dict(D=0.0, ordered=0.0, err_winner=0.0, err_loser=0.0, pref=0.0, n=0)
    out = dict(D=float(D.mean()), ordered=float((D < 0).mean()), err_winner=float(np.mean(dw)), err_loser=float(np.mean(dl)), pref=float((np.array(P) < 0).mean()), n=len(D))
    if MONITOR_TIMES != (0.2, 0.5, 0.8):  # with the three times used so far the output stays as it was
        for t, values in at_time.items():
            out[f"D_t{t:g}"], out[f"ordered_t{t:g}"], out[f"pref_t{t:g}"] = float(np.mean(values["D"])), float((np.array(values["D"]) < 0).mean()), float((np.array(values["P"]) < 0).mean())
    return out


# ------------------------------------------------------------------------------- the real items of the SFT term
data = load_replay(inputs.dataset_dir, inputs, **OmegaConf.to_container(cfg.model.mel_spec))
assert data.prompt_index is not None, "the data set has no cross-emotion prompts"
if data.ctrl is not None:  # a data set with the control bins: the SFT term as in stage 1 (each unit unspecified with probability 0.3)
    model.ctrl_drop_prob = 0.3
assert all((x["ctrl"] is None) == (data.ctrl is None) for x in pairs), "pairs with a request need an SFT data set with the control bins, and the other way round"
real_rng = random.Random(args.seed + 1)  # its own generator


real_indices=range(len(data))
if args.marker_labels:
    marked_data,fixed_data,real_indices=markers.replay_data(data,inputs,args.seed,
        parent_training["monitor_recordings"],marker_val_texts)
    labelled_replay = slot_training.labelled_pools(marked_data, real_indices)

def real_item(i,*,fixed=False):  # one training item of the baseline: prompt and target of the same speaker, vector of the target's emotion
    return markers.marked_replay_item(fixed_data if fixed else marked_data, i, dev)


random.seed(999)
fixed_real = [real_item(i,fixed=True) for i in random.Random(999).sample(real_indices, 24)]  # for the monitor below
assert all(x["emo"].shape[-1] == fixed_real[0]["emo"].shape[-1] for x in pairs), "a pair's emotion vector has another size than the data set's vectors"


@torch.no_grad()
def real_error():
    """Monitor: flow error on 24 fixed real training items, relative to the reference, with fixed noise and time steps,
    in the three branches of inference (full condition, without the vector, unconditional)."""
    was = model.training
    model.eval()
    gen, rel = torch.Generator(device=dev).manual_seed(54321), dict(real=[], real_novec=[], real_uncond=[])
    for b in fixed_real:
        x1 = b["inp"]
        n = x1.shape[1]
        span = torch.arange(n, device=dev)[None] >= b["prompt_frames"].to(dev)[:, None]
        text = list_str_to_idx(b["text"], model.vocab_char_map).to(dev)
        for t in MONITOR_TIMES:
            x0 = torch.randn(1, n, x1.shape[2], device=dev, generator=gen)
            kw = dict(x=(1 - t) * x0 + t * x1, cond=torch.where(span[..., None], torch.zeros_like(x1), x1), text=text, time=torch.full((1,), t, device=dev),
                      mask=torch.ones(1, n, dtype=torch.bool, device=dev))
            for name, branch in (("real", dict(drop_audio_cond=False, drop_text=False, emo=b["emo"])), ("real_novec", dict(drop_audio_cond=False, drop_text=False, emo=None)),
                                 ("real_uncond", dict(drop_audio_cond=True, drop_text=True, emo=b["emo"]))):
                extra={"ctrl":b["ctrl"]} if args.marker_labels else {}
                e = [float((((markers.field(m,b,**kw, **branch, **extra) - (x1 - x0)) ** 2).mean(-1) * span).sum() / span.sum()) for m in (model, ref)]
                rel[name].append(e[0] / e[1] - 1)
    model.train(was)
    return {k: float(np.mean(v)) for k, v in rel.items()}


def measure():
    out = dict(**{f"val_{k}": v for k, v in monitor(val_pairs).items()}, **{f"train_{k}": v for k, v in monitor(watch_pairs).items()}, **real_error(),
               gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), gpu_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2))
    if len(names) > 1:  # the held-out pairs of each table (emotion) on their own
        for g, n in enumerate(names):
            m = monitor([q for q in val_pairs if q["group"] == g])
            out[f"val_D_{n}"], out[f"val_ordered_{n}"], out[f"val_pref_{n}"] = m["D"], m["ordered"], m["pref"]
            out[f"val_n_{n}"] = m["n"]
            for t in MONITOR_TIMES:
                for field in ("D", "ordered", "pref"):
                    key = f"{field}_t{t:g}"
                    if key in m:
                        out[f"val_{n}_{key}"] = m[key]
    for kind in sorted({q["kind"] for q in val_pairs if q["kind"]}):  # the held-out pairs of each kind of pair on their own
        # A long-pool table contains only opposite requests. Its full pass has
        # identical input order, noise and times to this single kind.
        if all(q["kind"] == kind for q in val_pairs):
            m = {key: out["val_" + key] for key in ("D", "ordered", "pref", "n")}
        else:
            m = monitor([q for q in val_pairs if q["kind"] == kind])
        out[f"val_D_kind_{kind}"], out[f"val_ordered_kind_{kind}"], out[f"val_pref_kind_{kind}"], out[f"val_n_kind_{kind}"] = m["D"], m["ordered"], m["pref"], m["n"]
    if args.couple_slots and args.marker_labels:
        was = model.training
        model.eval()
        try:
            out.update(slot_training.held_mask_reading(val_pairs, margin, dev))
        finally:
            model.train(was)
    return out


if args.check:
    if restart is not None:
        policy_tensors = model.state_dict()
        if (policy_tensors.keys() != restart["model"].keys() or any(
                tensor.shape != restart["model"][key].shape or tensor.dtype != restart["model"][key].dtype
                for key, tensor in policy_tensors.items())):
            raise ValueError("Saved model tensors differ from the supervised architecture")
        for key in ("optimizer", "pair_rng", "order", "own_rng", "own_gen", "own_order", "real_rng", "gen",
                    "py_random", "np_random", "torch_cpu", "torch_cuda", "marker_replay_rng"):
            if key not in restart:
                raise ValueError("Missing resume field: " + key)
    print(json.dumps({"check": "passed", "device": dev, "pool": args.pool, "train_pairs": len(train_pairs),
                      "validation_pairs": len(val_pairs), "replay_rows": len(real_indices),
                      "labelled_replay": len(labelled_replay), "fixed_real": len(fixed_real),
                      "loaded_state_step": restart["step"] if restart else None}, sort_keys=True))
    raise SystemExit(0)

# ------------------------------------------------------------------------------------------------- start checks
gen = torch.Generator(device=dev).manual_seed(args.seed + 1000)  # the pairs' noise: not the stream of the global generator
model.eval()
with torch.no_grad():
    first = [margin(q, gen) for q in train_pairs[:3]]
D0 = torch.stack([d for d, _, _ in first])
loss0 = float(-F.logsigmoid(-args.beta * D0).mean())
assert float(D0.abs().max()) == 0.0 and abs(loss0 - math.log(2)) < 1e-6, f"start check failed: D {D0.tolist()}, loss {loss0}"
start = dict(step=0, **measure())
assert start["val_D"] == 0.0 and start["train_D"] == 0.0 and start["real"] == 0.0 and start["real_novec"] == 0.0 and start["real_uncond"] == 0.0, f"a monitor is not 0 at the start: {start}"
if args.couple_slots:  # a check with a known answer: under ONE request code the two uses of a slot have exactly opposite gradients at the same noise and flow time
    kept_gradient = lambda: torch.cat([q.grad.detach().flatten()[::64].float() for q in model.parameters() if q.grad is not None])
    residue = 0.0
    for a in list(partner)[:3]:
        under_one_code = dict(train_pairs[partner[a]], ctrl=train_pairs[a]["ctrl"])
        if args.marker_labels:
            under_one_code["marker_mask"] = train_pairs[a]["marker_mask"]
        margin(train_pairs[a], torch.Generator(device=dev).manual_seed(4242 + a))[0].backward()
        of_first_use = kept_gradient()
        model.zero_grad(set_to_none=True)
        margin(under_one_code, torch.Generator(device=dev).manual_seed(4242 + a))[0].backward()
        residue = max(residue, float((of_first_use + kept_gradient()).norm() / of_first_use.norm()))
        model.zero_grad(set_to_none=True)
    assert residue < 1e-3, f"slot check failed: under one request code the two uses of a slot do not cancel (their sum is {residue:.2e} of one gradient): the noise is not shared or the roles are not exchanged"
    print(f"slot check passed: under one request code the gradients of the two uses of a slot cancel at the same noise (their sum is at most {residue:.1e} of one gradient, 3 slots)", flush=True)
# memory: one pass with gradient through the longest training pair (no update), plus the state AdamW will hold
longest = max(train_pairs, key=lambda q: q["w"].shape[0] + q["l"].shape[0])
torch.cuda.reset_peak_memory_stats()
margin(longest, gen)[0].backward()
model.zero_grad(set_to_none=True)
need = (torch.cuda.max_memory_reserved() + 2 * sum(q.numel() * q.element_size() for q in model.parameters())) / 2**30
free = torch.cuda.mem_get_info()[0] / 2**30 + torch.cuda.memory_reserved() / 2**30
print(f"memory: longest pair {longest['w'].shape[0]} frames; this process will need about {need:.1f} GB (limit {args.mem_gb} GB); free on the card for it {free:.1f} GB", flush=True)
assert need < args.mem_gb and need < free, "not enough GPU memory: another job holds the card, or the limit is too low"
print(f"start check passed: D = 0 for every pair, loss = ln 2 = {loss0:.6f}; flow error of the first pairs: winner {[round(float(em[0]), 4) for _, em, _ in first]}, "
      f"loser {[round(float(em[1]), 4) for _, em, _ in first]}", flush=True)
print(f"at the start the flow error is lower on the winner than on the loser in {start['val_pref']:.2f} of the held-out pairs and in {start['train_pref']:.2f} of the watched training pairs"
      + ("" if len(names) == 1 else "; held-out pairs per table: " + ", ".join(f"{n} {start[f'val_pref_{n}']:.2f}" for n in names)), flush=True)
# ----------------------------------------------------------------------------------------------------- training
run.mkdir(parents=True, exist_ok=True)
def open_log():
    path = run / "log.jsonl"
    # Preserve a torn last record for inspection; only complete JSON events
    # are part of the journal read by the training monitor.
    if args.resume and path.is_file():
        with path.open("rb+") as handle:
            raw = handle.read()
            if raw and not raw.endswith(bytes([10])):
                head, ending, fragment = raw.rpartition(bytes([10]))
                try:
                    json.loads(fragment)
                except (ValueError, UnicodeDecodeError):
                    witness = run / ("partial-log-" + hashlib.sha256(fragment).hexdigest() + ".bin")
                    if not witness.exists():
                        witness.write_bytes(fragment)
                    handle.truncate(len(head) + len(ending))
                else:
                    handle.write(bytes([10]))
    return path.open("a", encoding="utf-8", newline=chr(10), buffering=1)


log = open_log()
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)  # as the baseline's trainer (default weight decay), one learning rate (CHOICE)
grad_norm = lambda: float(torch.sqrt(sum((q.grad.detach() ** 2).sum() for q in model.parameters() if q.grad is not None)))
pair_rng, order, t0 = random.Random(args.seed + 2), [[]], time.time()
own_rng, own_gen, own_order = random.Random(args.seed + 3), torch.Generator(device=dev).manual_seed(args.seed + 3000), []  # the anchor's own generators
first_step = 1


def code_version():
    """Digest of the actual variant and its condition helpers. No repository query."""
    return markers.digest(Path(__file__))+":"+markers.digest(Path(markers.__file__))


def free_gb():
    return shutil.disk_usage(run).free / 2**30


def save_state(step):
    """Everything a resumed run needs to continue exactly: weights, optimiser and every random generator."""
    tmp = run / "state.tmp"
    torch.save(dict(step=step, model=model.state_dict(), optimizer=optimizer.state_dict(), pair_rng=pair_rng.getstate(), order=order,
                    own_rng=own_rng.getstate(), own_gen=own_gen.get_state(), own_order=own_order, real_rng=real_rng.getstate(), gen=gen.get_state(),
                    py_random=random.getstate(), np_random=np.random.get_state(), torch_cpu=torch.get_rng_state(), torch_cuda=torch.cuda.get_rng_state_all(),
                    args=vars(args),marker_provenance=marker_origin,portable_provenance=portable_provenance,
                    marker_replay_rng=markers.replay_rng(marked_data) if args.marker_labels else None), tmp)
    inputs.commit_state(tmp, run / "state.pt")


if args.resume:
    st, restart = restart, None
    if args.marker_labels:
        markers.restore_replay_rng(marked_data,st["marker_replay_rng"])
    if st["step"] > args.steps:
        raise ValueError("Requested budget is below the saved update")
    model.load_state_dict(st["model"])
    if args.marker_labels and st["step"] in save_at:
        # A crash can land after the atomic state commit and before the matching export.
        path = run / f"model_{st['step']}.pt"
        markers.save_generation_checkpoint(path, markers.generation_checkpoint(model,st["step"],st["args"],marker_origin),
                                           resuming=True)
    optimizer.load_state_dict(st["optimizer"])
    pair_rng.setstate(st["pair_rng"]), own_rng.setstate(st["own_rng"]), real_rng.setstate(st["real_rng"]), random.setstate(st["py_random"]), np.random.set_state(st["np_random"])
    own_gen.set_state(st["own_gen"]), gen.set_state(st["gen"]), torch.set_rng_state(st["torch_cpu"]), torch.cuda.set_rng_state_all(st["torch_cuda"])
    order, own_order, first_step = st["order"], st["own_order"], st["step"] + 1
    log.write(json.dumps(dict(event="resumed", step=st["step"], code=code_version(),
                              origin="original-900" if legacy_restart else "portable", device=torch.cuda.get_device_name(0),
                              original_device="RTX 4070" if legacy_restart else None, inputs=inputs.digest,
                              original_trainer=marker_origin["trainer_sha256"], helpers=module_hashes, time=time.strftime("%Y-%m-%d %H:%M:%S"))) + chr(10))
    print(f"resumed after update {st['step']} from {run / 'state.pt'}", flush=True)
    del st
else:
    log.write(json.dumps(dict(event="start", args=vars(args), code=code_version(), helpers=module_hashes, device=torch.cuda.get_device_name(0), inputs=inputs.digest, pairs_train=len(train_pairs), pairs_val=len(val_pairs), tables=dict(zip(names, map(len, groups))), **draw_record,
                              time=time.strftime("%Y-%m-%d %H:%M:%S"))) + chr(10))
    log.write(json.dumps(start) + chr(10))
torch.cuda.synchronize()
training_seconds = 0.0
profiled_updates = 0
for step in range(first_step, args.steps + 1):
    update_start = time.perf_counter()
    if (run / "STOP").exists():  # written by the evaluation when a stop rule fires
        save_state(step - 1)
        log.write(json.dumps(dict(event="stopped by the file STOP", before_step=step, reason=(run / "STOP").read_text(encoding="utf-8").strip())) + chr(10))
        print(f"stopped by {run / 'STOP'} before update {step}", flush=True)
        raise SystemExit
    rec = dict(step=step)
    for g in optimizer.param_groups:
        g["lr"] = args.lr * min(1.0, step / max(1, args.warmup))
    chosen, noise_of = [], {}
    if args.couple_slots and args.marker_labels:
        chosen = slot_training.take_slots(slot_groups, order, args.pairs_per_step, pair_rng)
        for g, emotion in enumerate(names):
            rec["drawn_slots_" + emotion] = sum(train_pairs[i]["group"] == g for i in chosen)
        sampling_groups = []
    else:
        sampling_groups = groups[:1] if args.couple_slots else groups
    for g, idx in enumerate(sampling_groups):
        if len(order[g]) < args.pairs_per_step:  # the pairs left over from the last pass first, then a new pass in a new order
            more = list(idx)
            pair_rng.shuffle(more)
            order[g] += more
        chosen += order[g][: args.pairs_per_step]
        order[g] = order[g][args.pairs_per_step:]
    if args.couple_slots:  # the other use of every drawn slot joins the update; one seed per slot gives its two uses the same noise and flow time
        for i in list(chosen):
            noise_of[i] = noise_of[partner[i]] = int(torch.randint(0, 2**31 - 1, (1,), device=dev, generator=gen))
            chosen.append(partner[i])
    model.eval()  # CHOICE: no dropout in the pair passes, so that D is exactly 0 while the policy equals the reference
    Ds, losses, rw, rl = [], [], [], []
    for i in chosen:
        D, em, er = margin(train_pairs[i], torch.Generator(device=dev).manual_seed(noise_of[i]) if i in noise_of else gen)
        loss = -F.logsigmoid(-args.beta * D)
        (loss / len(chosen)).backward()  # the mean over the pairs of this update
        em = em.detach()
        Ds.append(float(D.detach())), losses.append(float(loss.detach())), rw.append(float(em[0] / er[0] - 1)), rl.append(float(em[1] / er[1] - 1))
    rec.update(loss_dpo=float(np.mean(losses)), D=float(np.mean(Ds)), ordered=float(np.mean(np.array(Ds) < 0)), err_winner=float(np.mean(rw)),
               err_loser=float(np.mean(rl)), grad_dpo=grad_norm())
    if args.separate_clipping:  # the pair term's gradient is clipped on its own and set aside; the supervised term's gradient is computed alone below
        _, pair_gradients = clipped_sum.keep_clipped(model.parameters(), 1.0)
        optimizer.zero_grad(set_to_none=True)
    sft = []
    model.train()  # the SFT term as in the baseline: dropout and the classifier-free dropout of prompt, text and emotion vector
    random.seed(real_rng.random())  # the data set draws the vector source and the model its dropout branch with the global generator
    if args.couple_slots and args.marker_labels:
        replay_draws = slot_training.real_draws(real_indices, labelled_replay, args.sft_items, real_rng)
        rec["sft_explicit_labels"] = sum(is_label for _, is_label in replay_draws)
        rec["sft_labels_after_word_dropout"] = 0
    else:
        replay_draws = [(i, False) for i in real_rng.sample(real_indices, args.sft_items)]
    for i, forced_label in replay_draws:
        b = real_item(i)
        if args.couple_slots and args.marker_labels:
            rec["sft_labels_after_word_dropout"] += int(bool(b["marker_mask"].any()))
        loss_sft, _, _ = model(b["inp"], text=b["text"], lens=b["lens"], emo=b["emo"], prompt_frames=b["prompt_frames"], ctrl=b["ctrl"], **({"marker_mask":b["marker_mask"]} if args.marker_labels else {}))
        (args.sft_weight * loss_sft / args.sft_items).backward()
        sft.append(float(loss_sft))
    if args.separate_clipping:  # update gradient = clip(pair) + sft_mix x clip(supervised); grad_sft is the supervised norm before clipping, grad_norm the norm of the update gradient
        grad_sft = clipped_sum.add_kept(model.parameters(), pair_gradients, 1.0, args.sft_mix)
        del pair_gradients
        rec.update(loss_sft=float(np.mean(sft)), grad_sft=grad_sft, grad_norm=grad_norm())
        assert rec["grad_norm"] <= 1.0 + args.sft_mix + 1e-3, f"the update gradient is longer than its two clipped parts allow: {rec['grad_norm']}"
    else:
        rec.update(loss_sft=float(np.mean(sft)) if sft else 0.0, grad_norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)))  # the norm before clipping
    if not all(math.isfinite(v) for v in rec.values()):  # no update with a broken loss or gradient
        log.write(json.dumps(dict(event="stopped: a loss or gradient is not finite", **rec)) + chr(10))
        raise SystemExit(f"update {step}: a loss or gradient is not finite, stopped before the update: {rec}")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    training_seconds += time.perf_counter() - update_start
    profiled_updates += 1
    if step % args.val_every == 0 or step == args.steps:
        rec["training_seconds_since_monitor"] = training_seconds
        rec["training_updates_since_monitor"] = profiled_updates
        training_seconds, profiled_updates = 0.0, 0
        torch.cuda.synchronize()
        monitor_start = time.perf_counter()
        rec.update(measure())
        torch.cuda.synchronize()
        rec["monitor_seconds"] = time.perf_counter() - monitor_start
        print(f"step {step:>4} ({(time.time() - t0) / (step - first_step + 1):.2f} s per step): " + ", ".join(f"{k} {v:+.5f}" for k, v in rec.items() if k != "step"), flush=True)
    log.write(json.dumps(rec) + chr(10))
    if step in save_at or step % args.state_every == 0 or step == args.steps:
        if free_gb() < args.min_free_gb + 4:  # the state takes about 4 GB, the weights 1.4 GB
            log.write(json.dumps(dict(event=f"stopped: less than {args.min_free_gb + 4:.0f} GB free on the disk", step=step, free_gb=round(free_gb(), 1))) + chr(10))
            raise SystemExit(f"update {step}: less than {args.min_free_gb + 4:.0f} GB free on the disk, stopped without saving")
    state_due = step % args.state_every == 0 or step == args.steps
    if args.marker_labels and (state_due or step in save_at):
        save_state(step)
    if step in save_at:
        weight_path=run/f"model_{step}.pt"
        markers.save_generation_checkpoint(weight_path,markers.generation_checkpoint(model,step,vars(args),marker_origin),
                                           resuming=args.resume)
        log.write(json.dumps(dict(event="saved", step=step, file=f"model_{step}.pt")) + chr(10))
        print(f"saved {run / f'model_{step}.pt'}", flush=True)
    if not args.marker_labels and state_due:
        save_state(step)
log.write(json.dumps(dict(event="end", steps=args.steps, seconds=round(time.time() - t0, 1))) + chr(10))
print("done", flush=True)
