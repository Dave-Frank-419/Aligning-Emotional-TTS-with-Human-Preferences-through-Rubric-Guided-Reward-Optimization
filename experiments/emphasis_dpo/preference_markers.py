# Derived from preference_markers.py, SHA-256 2a15e4116b3b8d2de83acf75315d900fc9f858d11aa16a4a24d49311ad612bc1. Portable input identity and the shared replay loader replace host paths.
"""Word-local inputs, native prompt reconstruction and checkpoint provenance for the pair stage."""
import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

from marker_model import build_marked_model, check_checkpoint, load_strict, digest
from replay_dataset import MarkerDataset, marker_collate, marker_ids_for_text, word_spans, trim_silence, select_monitor
from f5_tts.model.utils import convert_char_to_pinyin


def require(test,why):
    if not test:raise ValueError(why)

def text_key(text):
    return tuple(word for _,_,word in word_spans(text))

def pair_request(prompt_text,target_text,span):
    require(isinstance(span,list) and len(span)==2 and all(type(k) is int for k in span) and
            tuple(span) in [w[:2] for w in word_spans(target_text)],"Invalid target emphasis span")
    prefix=prompt_text+(" " if len(prompt_text[-1].encode("utf-8"))==1 else "")
    full=prefix+target_text
    tokens=convert_char_to_pinyin([full])[0]
    shifted=[len(prefix)+k for k in span]
    return tokens,marker_ids_for_text(full,tokens,shifted,None)

def prompt_audio(audio,sr,target_sr):
    # generate_markers.render.read pads *at the physical sampling rate* before infer_batch_process resamples.
    audio=trim_silence(audio,sr)
    audio=F.pad(audio,(0,sr*50//1000))
    seconds=audio.shape[-1]/sr
    audio=audio.mean(0,keepdim=True)
    if sr!=target_sr:audio=torchaudio.transforms.Resample(sr,target_sr)(audio)
    return audio,seconds

def marker_record(row,mel_spec,mel_of,gw,gl,esd,parent_hash):
    required=("emphasis_span","prompt_seconds","total_seconds_budget","output_samples","checkpoint_sha256",
              "winner_sha256","loser_sha256","input_vector_sha256","emo_vec","ctrl","source","prompt_preprocessing")
    require(all(hasattr(row,key) for key in required),"Incomplete marker provenance in the preference table")
    require(row.prompt_preprocessing=="trim_plus_50ms","Unexpected renderer prompt preprocessing")
    require(row.split in ("train","val") and row.ctrl=="3,3,3" and row.checkpoint_sha256==parent_hash,
            "Unrecognised split, global pitch request or stale supervised parent")
    for key in ("second_emphasis_span","pause_span"):
        val=getattr(row,key,None)
        require(val is None or val=="null" or isinstance(val,float) and math.isnan(val),"Only a single emphasis mark is admitted")
    a,b=Path(row.winner),Path(row.loser)
    require(a.resolve()!=b.resolve() and row.winner_sha256!=row.loser_sha256 and
            digest(a)==row.winner_sha256 and digest(b)==row.loser_sha256,"Substituted or identical pair audio")
    prompt=Path(row.prompt_wav).resolve(strict=True)
    require(prompt.is_relative_to(Path(esd).resolve(strict=True)) and prompt.suffix.lower()==".wav",
            "Expected the original ESD prompt, before trim and 50-ms pad")
    source=(Path(esd)/row.source).resolve(strict=True)
    require(source.is_relative_to(Path(esd).resolve(strict=True)),"Emotion-vector source outside ESD")
    aud,sr=torchaudio.load(str(prompt))
    aud,seconds=prompt_audio(aud,sr,mel_spec.target_sample_rate)
    require(abs(float(row.prompt_seconds)-seconds)<1e-9 and float(row.seconds)>0 and
            abs(float(row.total_seconds_budget)-(seconds+float(row.seconds)))<1e-9,"Duration/trim mismatch with rendered request")
    head=mel_spec(aud).squeeze(0).cpu()
    w,l=mel_of(a,gw)[:,1:],mel_of(b,gl)[:,1:]
    total=int(float(row.total_seconds_budget)*mel_spec.target_sample_rate/mel_spec.hop_length)
    require(w.shape==l.shape and head.shape[-1]+w.shape[-1]==total,"Actual mel lengths differ from exact renderer frame budget")
    physical=[sf.info(str(p)) for p in (a,b)]
    require(all(i.samplerate==mel_spec.target_sample_rate and int(row.output_samples)==i.frames
                for i in physical),"Output wave samples differ from renderer record")
    vec=np.load(row.emo_vec,allow_pickle=False)
    require(vec.shape==(1024,) and vec.dtype==np.float32 and np.isfinite(vec).all() and
            hashlib.sha256(vec.tobytes(order="C")).hexdigest()==row.input_vector_sha256,"Wrong generated full-push vector")
    span=json.loads(row.emphasis_span)
    tokens,mask=pair_request(row.prompt_text,row.text,span)
    return dict(w=torch.cat([head,w],-1).T,l=torch.cat([head,l],-1).T,pf=head.shape[-1],text=tokens,
                marker_mask=mask,emo=torch.from_numpy(vec),split=row.split,group=int(row.group),ctrl=torch.full((3,),3,dtype=torch.long),
                kind=str(getattr(row,"kind","")),pair_id=str(getattr(row,"pair_id","")),target_text=row.text,
                role=str(getattr(row,"role","")),slot_id=str(getattr(row,"slot_id","")),
                winner_sha256=row.winner_sha256,loser_sha256=row.loser_sha256)

def marker_kwargs(q,n,device):
    if q.get("marker_mask") is None:return {}
    return {"marker_mask":q["marker_mask"][None].expand(n,-1,-1).to(device)}

def field(model,b,**conditions):
    if "marker_mask" in b:return model.field(marker_mask=b["marker_mask"],**conditions)
    return model.transformer(**conditions)

def build_marked(inputs, device):
    start = inputs.parent
    state=check_checkpoint(Path(start),stage="marker");fit=state["training"]
    require(fit.get("mode")=="emphasis" and fit.get("smoke") is False and fit.get("labels_sha256")==inputs.original_labels_hash
            and "preference" not in state,"Expected supervised non-smoke parent matching released labels")
    m=build_marked_model(inputs.dataset_dir / "vocab.txt")
    load_strict(m,state["model_state_dict"],old_checkpoint=False)
    return m.to(device).float(),fit

def replay_data(base, inputs, seed, held_paths, validation_texts):
    labels = inputs.labels
    tagged=MarkerDataset(base,labels=Path(labels),mode="emphasis",dropout=.3,seed=seed)
    fixed=MarkerDataset(base,labels=Path(labels),mode="emphasis",dropout=0.,seed=seed)
    roster, excluded = select_monitor(fixed, shifted_csv=inputs.dataset_dir / "shifted_examples.csv")
    require({r["source_key"] for r in roster} == {inputs.logical(p) for p in held_paths},
            "Parent held-out recordings changed after path relocation")
    validation={text_key(t) for t in validation_texts}
    allowed=[i for i,p in enumerate(tagged.ids) if i not in excluded and text_key(tagged.rows[p]["text"]) not in validation]
    require(len(allowed)>=24,"Insufficient independent real replay rows")
    return tagged,fixed,allowed

def marked_replay_item(dataset,i,dev):
    b=marker_collate([dataset[i]])
    return dict(inp=b["mel"].transpose(1,2).to(dev),text=b["text"],lens=b["mel_lengths"].to(dev),emo=b["emo"].to(dev),
                prompt_frames=b["prompt_frames"],ctrl=b["ctrl"].to(dev),marker_mask=b["marker_mask"].to(dev))

def replay_rng(dataset):
    return None if dataset._random is None else (dataset._random[0],dataset._random[1].getstate())

def restore_replay_rng(dataset,state):
    if state is None:dataset._random=None;return
    seed,s=state
    g=random.Random();g.setstate(s);dataset._random=(seed,g)

def generation_checkpoint(model,step,args,ancestry):
    payload=dict(model_state_dict=model.state_dict(),step=step,args=dict(args))
    if ancestry is not None:
        payload.update(marker_schema=1,training={"mode":"emphasis","smoke":False,"stage":"flow_dpo",
                       "parent_sha256":ancestry["parent_sha256"],"reference_sha256":ancestry["parent_sha256"],
                       "labels_sha256":ancestry["labels_sha256"],"pairs_sha256":ancestry["pair_tables_sha256"]},
                       preference=dict(ancestry))
    return payload

def save_generation_checkpoint(path,payload,*,resuming):
    """Keep immutable numbered weights and resume after interruption between the two saves."""
    path=Path(path)
    if path.exists():
        if not resuming:raise FileExistsError(path)
        previous=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
        before,now=previous["model_state_dict"],payload["model_state_dict"]
        require(previous["step"]==payload["step"] and previous.get("preference")==payload.get("preference") and
                before.keys()==now.keys() and all(torch.equal(before[k],v.detach().cpu()) for k,v in now.items()),
                "Existing export differs from the recomputed update; refusing to replace it")
        return
    temp=path.with_suffix(".partial")
    if temp.exists() and not resuming:raise FileExistsError(temp)
    torch.save(payload,temp)
    os.replace(temp,path)

def check_resume(state, current, inputs, derived_identity, legacy):
    """Bind path translations to the attested data and compare every learning option."""
    require(state.get("marker_provenance") == inputs.ancestry, "Saved parent, inputs or original trainer differ")
    if legacy:
        require(inputs.pool == "first" and state.get("step") == 900 and "portable_provenance" not in state,
                "Expected the original step-900 emphasis state")
    else:
        require(state.get("portable_provenance") == derived_identity, "Derived trainer or pool identity changed")
    path_options = {"run", "start", "esd", "pairs", "marker_labels", "bundle", "pool"}
    controls = {"steps", "save", "check", "resume", "state_every", "min_free_gb"}
    saved = {k:v for k,v in state["args"].items() if k not in path_options | controls}
    wanted = {k:v for k,v in current.items() if k not in path_options | controls}
    require(saved == wanted, "Saved training options differ: " + str(sorted(k for k in saved.keys() | wanted.keys()
                                                                           if saved.get(k) != wanted.get(k))))
    require(0 < state["step"] <= current["steps"], "Target update precedes the saved update")
