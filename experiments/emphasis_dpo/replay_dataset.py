"""Word-marked replay with transportable recording IDs and the original source order."""
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from datasets import Dataset as ArrowDataset
import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from f5_tts.model.dataset import CustomDataset as BaseDataset, collate_fn as base_collate, trim_silence

# dataset.py, SHA-256 3481b10ac0990c188d43274d0fdc5241476b4254b4ac6561fc6252e9d8f5af29.
class ReplayDataset(BaseDataset):
    """Keep ordered recording identities in memory; resolve only actual filesystem reads."""
    def __init__(self, data, durations, pairs, controls, portable, **mel_spec_kwargs):
        super().__init__(data, durations=durations, **mel_spec_kwargs)
        self.portable = portable
        self.ctrl = controls
        paths = list(data["audio_path"])
        if len(set(paths)) != len(paths) or set(paths) != set(pairs) or set(paths) != set(controls):
            raise ValueError("Replay rows, prompt assignments and controls must name the same unique targets")
        if len(durations) != len(paths):
            raise ValueError("Replay durations do not cover the targets")
        row_of = {path: i for i, path in enumerate(paths)}
        self.prompt_index = [row_of[pairs[path][0]] for path in paths]
        self.emo_path = [pairs[path][1] for path in paths]
        if any(not choices for choices in self.emo_path):
            raise ValueError("Replay target without a conditioning source")

    def load_mel(self, row, trim=False, pad_ms=0):
        physical = {**row, "audio_path": str(self.portable.resolve(row["audio_path"]))}
        return super().load_mel(physical, trim=trim, pad_ms=pad_ms)

    def __getitem__(self, index):
        row = self.data[index]
        if not 0.3 <= row["duration"] <= 30:
            raise ValueError("Replay loader would substitute a target of different duration")
        prompt = self.data[self.prompt_index[index]]
        prefix = self.load_mel(prompt, trim=True, pad_ms=50)
        target = self.load_mel(row, trim=True)
        emotion_path = self.portable.resolve(random.choice(self.emo_path[index]) + ".emo.npy")
        return {
            "prompt_frames": prefix.shape[-1],
            "mel_spec": torch.cat([prefix, target], dim=-1),
            "text": prompt["text"] + [" "] + row["text"],
            "emo": torch.from_numpy(np.load(emotion_path, allow_pickle=False)).float(),
            "ctrl": torch.tensor(self.ctrl[row["audio_path"]], dtype=torch.long),
        }


def load_replay(dataset_dir, portable, **mel_spec_kwargs):
    dataset_dir = Path(dataset_dir)

    def json_data(name):
        return json.loads((dataset_dir / name).read_text(encoding="utf-8"))

    rows = ArrowDataset.from_file(str(dataset_dir / "raw.arrow"))
    return ReplayDataset(rows, json_data("duration.json")["duration"], json_data("pairs.json"),
                         json_data("ctrl_bins.json"), portable, **mel_spec_kwargs)


def collate_fn(batch):
    result = base_collate(batch)
    result["ctrl"] = torch.stack([item["ctrl"] for item in batch])
    return result

# emphasis_labels.py, SHA-256 eb7d642e620d32081726c599e7d539dd14b9e338e5584742f4f6cbd076cf2c44.
def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def literal(word):
    return "".join(c for c in word.casefold().replace("’", "'") if c.isalnum() or c in "'-").strip("-'")

def word_spans(text):
    spans = []
    for token in re.finditer(chr(92) + "S+", text):
        raw = token.group()
        start = next((i for i, c in enumerate(raw) if c.isalnum()), None)
        if start is None:
            continue
        end = max(i for i, c in enumerate(raw) if c.isalnum()) + 1
        spans.append((token.start() + start, token.start() + end, literal(raw[start:end])))
    return spans

# marker_dataset.py, SHA-256 14a901ac193497b4d05499b31f0b2805b76436c0d09e0fddb0bcb0103034d63c.
TRANSLATE = str.maketrans({";":",","“":'"',"”":'"',"‘":"'","’":"'"})
PAUSE_WORD = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*")

def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def key(path):
    text = str(path).replace(chr(92),"/")
    if not text or ".." in text.split("/") or "." in text.split("/"):
        raise ValueError(f"Unusable recording path: {text}")
    return text

def number(value):
    x = float(value)
    if not x.is_integer():
        raise ValueError(f"Invalid coordinate {value!r}")
    return int(x)

def get_span(row, prefix):
    a,b=row[prefix+"_start"],row[prefix+"_end"]
    if a==b=="":
        return None
    return number(a),number(b)

def sites(text):
    emphasis = [(s,e) for s,e,_ in word_spans(text)]
    # Eligible supervision is attached to one visible word. A half-hyphenated compound cannot be a pause site.
    pause_words = [m.span() for m in PAUSE_WORD.finditer(text)]
    pause = [s for i,s in enumerate(pause_words[:-1]) if s in emphasis and pause_words[i+1] in emphasis]
    return emphasis,pause

def marker_ids_for_text(text, model_tokens, emphasis_span=None, pause_span=None):
    """Raw half-open char spans into text (including prefix, when supplied); true tokens retain their exact order."""
    out=torch.zeros((len(model_tokens),2),dtype=torch.float32)
    raw=[(i,c) for i,c in enumerate(text.translate(TRANSLATE)) if not c.isspace()]
    seq=[(j,c) for j,c in enumerate(model_tokens) if not c.isspace()]
    if [v for _,v in raw]!=[v for _,v in seq]:
        raise ValueError("Transcript letters or punctuation differ from the actual ordered F5 tokens")
    token={i:j for (i,_),(j,_) in zip(raw,seq)}
    options=sites(text)
    for channel,span in enumerate((emphasis_span,pause_span)):
        if span is None:
            continue
        if tuple(span) not in options[channel]:
            raise ValueError(f"Marker {span} is not a complete eligible word occurrence for channel {channel}")
        start,end=span
        ids=[token[i] for i in range(start,end) if text[i].isalnum()]
        out[ids if channel==0 else ids[-1:],channel]=1.
    return out

def alternate(possibilities,span):
    if span is None or len(possibilities)<2:
        return None
    idx=possibilities.index(tuple(span))
    return possibilities[idx+1 if idx+1<len(possibilities) else idx-1]

def apply_marker_dropout(actual, other, probability, draws):
    if not 0<=probability<=1 or len(draws)!=2:
        raise ValueError("Need a dropout probability [0,1] and two independent uniforms")
    keep=actual.new_tensor([v>=probability for v in draws])
    return actual*keep,other*keep

class MarkerDataset(Dataset):
    def __init__(self, base, labels=None, mode="unmarked", dropout=.3, seed=0):
        if mode not in ("unmarked","emphasis","both") or not 0<=dropout<=1:
            raise ValueError("Unexpected marker mode or dropout")
        self.base,self.mode,self.dropout,self.seed=base,mode,dropout,seed
        self._random=None
        self.rows={}
        if mode!="unmarked":
            if labels is None:
                raise ValueError("Marked training requires built labels with approval")
            labels=Path(labels)
            receipt=json.loads(labels.with_suffix(".approval.json").read_text(encoding="utf-8"))
            if (receipt.get("schema")!="word-markers-v1" or receipt.get("labels_sha256")!=file_sha(labels)
                    or receipt.get("mode")!=mode or receipt.get("ear_authorized") is not True
                    or not receipt.get("operator") or (mode=="both" and not receipt.get("pause_audit_sha256"))):
                raise ValueError("Unapproved or changed labels, or a mismatch with the selected mode")
            for r in read_rows(labels):
                p=key(r["audio_path"])
                if p in self.rows:
                    raise ValueError(f"Repeated marker label row: {p}")
                self.rows[p]=r
        self.ids=[key(p) for p in base.data["audio_path"]]
        if len(set(self.ids))!=len(self.ids) or len(self.ids)!=len(base):
            raise ValueError("Invalid unique target audio IDs")
        if self.rows and set(self.rows)!=set(self.ids):
            raise ValueError("The approved corpus and actual Arrow dataset differ")
        if mode!="unmarked" and not self.rows:
            raise ValueError("Empty approved manifest")
        if any(not .3<=float(d)<=30 for d in base.data["duration"]):
            raise ValueError("The base loader would silently substitute a different target recording")
        if base.prompt_index is None:
            raise ValueError("The marker stage requires the paired-prompt dataset")
        self.labeled_indices=[]
        self.monitor_indices=[]
        self.monitor_indices_by_channel={"emphasis":[],"pause":[]}
        for i,p in enumerate(self.ids):
            if p not in self.rows:
                continue
            r=self.rows[p]
            e,pa=get_span(r,"emphasis"),get_span(r,"pause")
            if r["kind"] not in ("original","pitch_shift") or r["kind"]=="pitch_shift" and (e or pa):
                raise ValueError(f"Illegal shifted label: {p}")
            if pa and mode!="both":
                raise ValueError("Unexpected pause label in emphasis-only training")
            if not (e or pa):
                continue
            choices=sites(r["text"])
            if any(s and s not in choices[c] for c,s in enumerate((e,pa))):
                raise ValueError(f"Invalid approved word span: {p}")
            self.labeled_indices.append(i)
            if all(s is None or alternate(choices[c],s) is not None for c,s in enumerate((e,pa))):
                self.monitor_indices.append(i)
                for name,span in (("emphasis",e),("pause",pa)):
                    if span:
                        self.monitor_indices_by_channel[name].append(i)
        if mode!="unmarked" and not self.labeled_indices:
            raise ValueError("No approved training target")
        self.both_marker_indices=[i for i in self.labeled_indices if get_span(self.rows[self.ids[i]],"emphasis") and get_span(self.rows[self.ids[i]],"pause")]

    def __len__(self):
        return len(self.base)

    def get_frame_len(self,i):
        return self.base.get_frame_len(i)

    def __getitem__(self,i):
        source=self.base.data[i]
        p=key(source["audio_path"])
        if p!=self.ids[i]:
            raise ValueError("Target index changed under the marker dataset")
        item=self.base[i].copy()
        if not {"emo","ctrl","prompt_frames","mel_spec","text"}<=item.keys():
            raise ValueError(f"Base conditions incomplete: {p}")
        target=list(source["text"])
        prefix=[*self.base.data[self.base.prompt_index[i]]["text"]," "]
        if list(item["text"])!=prefix+target:
            raise ValueError(f"Wrong prompt or target sequence: {p}")
        actual=torch.zeros((len(target),2))
        other=actual.clone()
        eligible=False
        if p in self.rows:
            r=self.rows[p]; text=r["text"]
            e,pa=get_span(r,"emphasis"),get_span(r,"pause")
            actual=marker_ids_for_text(text,target,e,pa)
            choices=sites(text)
            wrong=[alternate(choices[c],s) for c,s in enumerate((e,pa))]
            eligible=bool(e or pa) and all(s is None or w is not None for s,w in zip((e,pa),wrong))
            other=marker_ids_for_text(text,target,*wrong)
        if self.dropout>0 and actual.any():
            info=get_worker_info()
            worker_seed=self.seed+(info.seed if info is not None else 0)
            if self._random is None or self._random[0]!=worker_seed:
                self._random=(worker_seed,random.Random(worker_seed))
            actual,other=apply_marker_dropout(actual,other,self.dropout,[self._random[1].random(),self._random[1].random()])
        zero=torch.zeros((len(prefix),2))
        item.update(marker_mask=torch.cat((zero,actual)),wrong_marker_mask=torch.cat((zero,other)),
                    wrong_marker_eligible=bool(eligible and actual.any()),target_audio_id=p)
        return item

def marker_collate(batch):
    from torch.nn.utils.rnn import pad_sequence
    out=collate_fn(batch)
    for name in ("marker_mask","wrong_marker_mask"):
        if any(r[name].shape!=(len(r["text"]),2) for r in batch):
            raise ValueError("Marker mask must match its own actual text sequence")
        out[name]=pad_sequence([r[name] for r in batch],batch_first=True,padding_value=0.)
    out["wrong_marker_eligible"]=torch.tensor([r["wrong_marker_eligible"] for r in batch],dtype=torch.bool)
    out["target_audio_id"]=[r["target_audio_id"] for r in batch]
    return out

# balanced_sampler.py, SHA-256 e493789bd25a3faf8ede38efb1590214afe99138a20ad5e310c2becdc2ddc9a9.
EMOTIONS = ("neutral", "angry", "happy", "sad", "surprise")

# monitor_holdout.py, SHA-256 3d63001aa4dd217847758e5c79f7bdd8a1966b32188aa4bc74029a5a61bd7338.
def original_families(data, shifted_csv):
    roots={p:p for p in data.ids if data.rows[p]["kind"]=="original"}
    with Path(shifted_csv).open(encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream):
            if row["kept"].lower()!="true":
                continue
            p,source=key(row["path"]),key(row["original"])
            if source not in roots or p in roots or data.rows[p]["kind"]!="pitch_shift":
                raise ValueError(f"Unknown/doubled pitch-shift origin {p}")
            roots[p]=source
    if set(roots)!=set(data.ids):
        raise ValueError("Missing or unexpected pitch-shift identity")
    return roots

def read_uses(data, roots):
    prompt_use=Counter(); vector_use=Counter()
    for i,source_indices in enumerate(data.base.emo_path):
        prompt_use[roots[data.ids[data.base.prompt_index[i]]]]+=1
        for source in {roots.get(key(p),key(p)) for p in source_indices}:
            vector_use[source]+=1
    return prompt_use,vector_use

def select_monitor(data, shifted_csv):
    """Eight distinct voices per emotion, every voice represented in four of the five groups."""
    roots=original_families(data,shifted_csv)
    prompt_use,vector_use=read_uses(data,roots)
    groups=defaultdict(list)
    for i in data.labeled_indices:
        p=data.ids[i];row=data.rows[p]
        span=get_span(row,"emphasis")
        if span is None or row["kind"]!="original":
            continue
        words=word_spans(row["text"])
        tagged=next((k for k,(a,b,_) in enumerate(words) if (a,b)==span),None)
        if tagged is None:
            raise ValueError(f"Released mark is not a word at {p}")
        options=[k for k in range(len(words)) if abs(k-tagged)>=2 and words[k][2]!=words[tagged][2]]
        if not options:continue
        far=min(options,key=lambda k:(-abs(k-tagged),k))
        parts=p.split("/")
        voice=int(parts[-4]);emotion=parts[-3].lower()
        if emotion not in EMOTIONS:
            raise ValueError(f"Unknown emotion {p}")
        rngseed=170000+i
        group=data.base.emo_path[i]
        chosen=key(random.Random(rngseed).choice(group))
        groups[voice,emotion].append(dict(index=i,speaker=voice,emotion=emotion,true_position=tagged,distant_position=far,
            true_span=list(span),distant_span=list(words[far][:2]),text=row["text"],source_key=p,
            raw_prompt_uses=prompt_use[p],raw_vector_uses=vector_use[p],monitor_noise_seed=260000+i,
            conditioning_seed=rngseed,prompt_source_key=data.ids[data.base.prompt_index[i]],emotion_source_key=chosen))
    voices=sorted({v for v,e in groups})
    if len(voices)!=10:raise ValueError("Expected ten English ESD voices")
    used_texts=set()
    rows=[]
    for n,e in enumerate(EMOTIONS):
        for j in range(8):
            voice=voices[(j+2*n)%len(voices)]
            choices=groups[voice,e]
            if not choices:raise ValueError(f"No distant eligible word for voice {voice}, {e}")
            def rank(r):
                relative="/".join(r["source_key"].split("/")[-4:])
                return (r["raw_prompt_uses"],r["raw_vector_uses"],r["text"] in used_texts,
                        hashlib.sha256(("emphasis-monitor-2026-12-01/"+relative).encode()).hexdigest())
            take=min(choices,key=rank)
            used_texts.add(take["text"]);rows.append(take)
    held={r["source_key"] for r in rows}
    excluded={i for i,p in enumerate(data.ids) if roots[p] in held or roots[data.ids[data.base.prompt_index[i]]] in held}
    return rows,excluded
