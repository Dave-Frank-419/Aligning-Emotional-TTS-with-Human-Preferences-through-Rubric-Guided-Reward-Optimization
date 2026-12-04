"""Derived from the archived speech scoring programs; models stay loaded while individual clips are sealed."""
import ast
import csv
import json
import math
from pathlib import Path
import sys
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

EMOTIONS = {"neutral":"emotionally neutral","angry":"angry","happy":"happy","sad":"sad","surprise":"surprised"}


def edit_count(ref,hyp):
    d=list(range(len(hyp)+1))
    for i,r in enumerate(ref,1):
        previous,d[0]=d[0],i
        for j,h in enumerate(hyp,1):
            previous,d[j]=d[j],min(d[j]+1,d[j-1]+1,previous+(r!=h))
    return d[-1]


def whisper(asset):
    import torch
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    processor=WhisperProcessor.from_pretrained(asset["asr"],local_files_only=True)
    model=WhisperForConditionalGeneration.from_pretrained(asset["asr"],local_files_only=True).to("cuda").eval()
    def score(row):
        wave,sr=sf.read(row["path"],dtype="float32",always_2d=True)
        wave=resample_poly(wave.mean(1),16000,sr).astype(np.float32)
        wave/=max(1.0,float(np.abs(wave).max()))
        features=processor(wave,sampling_rate=16000,return_tensors="pt").input_features.to("cuda")
        with torch.no_grad():
            heard=processor.batch_decode(model.generate(features,language="en",task="transcribe"),skip_special_tokens=True)[0].strip()
        ref=processor.tokenizer.normalize(row["text"]).split()
        hyp=processor.tokenizer.normalize(heard).split()
        return dict(heard=heard,errors=edit_count(ref,hyp),words=len(ref),normalised_transcript=hyp)
    return score


def audiojev(asset):
    import torch
    from audiojev_inference import AudioJev, Choice, Noul
    torch.cuda.set_per_process_memory_fraction(min(1.,10.5*2**30/torch.cuda.get_device_properties(0).total_memory))
    model=AudioJev(asset["audiojev"],adapter=Path(asset["emotion_adapter"]),device="cuda:0",local_files_only=True)
    prompts={e:Noul(f"The speaker sounds {value}.") for e,value in EMOTIONS.items()}
    prompts["choice"]=Choice("Which emotion does the speaker express?",EMOTIONS)
    def score(row):
        answers=model.system_one(state=row["path"],questions=prompts)["answers"]
        return {"scores":{e:float(format(answers[e]["noul"],".6g")) for e in EMOTIONS},
                "choice":{e:float(format(answers["choice"]["probabilities"][e],".6g")) for e in EMOTIONS}}
    return score


def wavlm(asset):
    import torch
    import torchaudio
    from torch.nn import functional as F
    from transformers import AutoFeatureExtractor,WavLMModel
    from f5_tts.model.dataset import trim_silence
    source_path=Path(__file__).resolve().parents[2]/"scripts/score_wavlm_judge.py"
    source=source_path.read_text(encoding="utf-8")
    syntax=ast.parse(source)
    features=next(n for n in syntax.body if isinstance(n,ast.FunctionDef) and n.name=="features")
    start='xtr, str_, ytr = data["train"]'
    end="# how well this judge separates"
    if source.count(start)!=1 or source.count(end)!=1:raise ValueError("Changed reference judge")
    heads=start+source.split(start)[1].split(end)[0]
    torch.manual_seed(0)
    ns=dict(torch=torch,torchaudio=torchaudio,F=F,trim_silence=trim_silence,emotions=list(EMOTIONS),device="cuda",
            data=torch.load(Path(asset["speaker_heldout_real_cache"])/"wavlm_esd_features.pt",weights_only=True,map_location="cpu"),
            extractor=AutoFeatureExtractor.from_pretrained(asset["wavlm_backbone"],local_files_only=True),
            model=WavLMModel.from_pretrained(asset["wavlm_backbone"],local_files_only=True).to("cuda").eval())
    exec(compile(ast.Module(body=[features],type_ignores=[]),str(source_path),"exec"),ns)
    exec(compile(heads,str(source_path),"exec"),ns)
    def score(row):
        vector=ns["probs"](ns["features"](row["path"]),f'{int(row["voice"]):04d}').tolist()
        return {"scores":{e:float(format(v,".6g")) for e,v in zip(EMOTIONS,vector,strict=True)}}
    return score


def detector(asset):
    import torch
    import librosa
    from transformers import WhisperConfig
    sys.path.insert(0,str(asset["detector_code"]))
    from whistress.inference_client.utils import get_word_emphasis_pairs
    from whistress.model import WhiStress
    model=WhiStress(WhisperConfig(),layer_for_head=9,whisper_backbone_name=asset["shared_detector_alignment"]).to("cuda")
    model.processor.tokenizer.model_input_names=["input_ids","attention_mask","labels_head"]
    weights=Path(asset["detector_heads"])
    for name in ("classifier","additional_decoder_block"):
        getattr(model,name).load_state_dict(torch.load(weights/f"{name}.pt",weights_only=True,map_location="cuda"))
    model.layer_for_head=json.loads((weights/"metadata.json").read_text())["layer_for_head"]
    model.eval()
    def score(row):
        text=row["text"]
        tokens=len(model.processor.tokenizer(text,padding=False,truncation=False)["input_ids"])
        if tokens>30 or sf.info(row["path"]).duration>30:
            return dict(scores=[],status="decoder_truncated" if tokens>30 else "encoder_truncated",decoder_tokens=tokens)
        wave,rate=sf.read(row["path"],dtype="float64")
        wave=librosa.resample(wave,orig_sr=rate,target_sr=16000)
        wave=wave/max(np.abs(wave).max(),1e-10)
        features=model.processor.feature_extractor(wave,sampling_rate=16000,return_tensors="pt")["input_features"]
        ids=model.processor.tokenizer(text,return_tensors="pt",padding="max_length",truncation=True,max_length=30)["input_ids"]
        with torch.no_grad():
            state=model.whisper_model(input_features=features.to("cuda"),decoder_input_ids=ids.to("cuda"),output_hidden_states=True)
            block=model.additional_decoder_block(hidden_states=state.decoder_hidden_states[model.layer_for_head],
                    encoder_hidden_states=state.encoder_hidden_states[model.layer_for_head])
            hidden=block[0] if isinstance(block,(tuple,list)) else block
            if hidden.dim()!=3 or hidden.shape[:2]!=ids.shape:raise ValueError("Detector tensor shape")
            prob=torch.softmax(model.classifier(hidden).float(),dim=-1)[...,1]
            shifted=torch.cat((prob[:,-1:],prob[:,:-1]),dim=1)[0].cpu()
        tokens_and_scores=get_word_emphasis_pairs(ids[0],shifted,model.processor,filter_special_tokens=True)
        words=[]
        for token,value in tokens_and_scores:
            if token.startswith(" ") or not words:words.append([token,float(value)])
            else:words[-1][0]+=token;words[-1][1]=max(words[-1][1],float(value))
        scores=[[w.strip(),v] for w,v in words if any(c.isalpha() or c=="'" for c in w)]
        return dict(status="scored",decoder_tokens=tokens,scores=scores)
    return score


def acoustics(asset):
    import opensmile
    smile=opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,feature_level=opensmile.FeatureLevel.Functionals)
    def score(row):
        wave,sr=sf.read(row["path"],dtype="float32",always_2d=True)
        wave=wave.mean(1)
        level=float(20*np.log10(max(float(np.sqrt(np.mean(wave.astype(np.float64)**2))),1e-10)))
        chunk=sr//100
        n=len(wave)//chunk
        rms=np.sqrt(np.mean(wave[:n*chunk].reshape(n,chunk).astype(np.float64)**2,axis=1))
        loud=np.flatnonzero(20*np.log10(np.maximum(rms,1e-10))>=-42.)
        part=wave[loud[0]*chunk:(loud[-1]+1)*chunk] if len(loud) else wave
        x16=resample_poly(part,2,3).astype(np.float32)
        gain=20*np.log10(max(float(np.sqrt(np.mean(x16.astype(np.float64)**2))),1e-10))
        u=smile.process_signal((x16*10**((-26.-gain)/20)).astype(np.float32),16000).iloc[0]
        wave64=wave.astype(np.float64)
        spec=np.abs(np.fft.rfft(wave64))**2;freq=np.fft.rfftfreq(len(wave64),1/sr)
        def band(low,high):return max(float(spec[(freq>=low)&(freq<high)].sum()),1e-20)
        def functional(name):
            value=float(u[name]);return value if math.isfinite(value) else None
        return dict(voiced_segments_per_second=functional("VoicedSegmentsPerSec"),level_db=level,trimmed_seconds=len(part)/sr,inside_db=10*np.log10(band(5000,8000)/band(50,5000)),
                    voiced_alpha_db=functional("alphaRatioV_sma3nz_amean"),mean_f0_st=functional("F0semitoneFrom27.5Hz_sma3nz_amean"),
                    range_f0_st=functional("F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2"))
    return score


def words(asset):
    from word_acoustics import DirectWordTiming,measure
    align=DirectWordTiming(model_path=asset["shared_detector_alignment"])
    with (Path(asset["real_duration_reference"])/"lexical_norms.csv").open(newline="",encoding="utf-8-sig") as f:
        norms={(int(r["voice"]),r["target_word"]):float(r["median_relative_duration"]) for r in csv.DictReader(f)}
    return lambda row:measure(row,align,norms)


FACTORIES={"detector":detector,"whisper":whisper,"audiojev":audiojev,"wavlm":wavlm,"acoustics":acoustics,"words":words}
REQUIRES={"detector":["detector_code","detector_heads","shared_detector_alignment"],"whisper":["asr"],"audiojev":["audiojev","emotion_adapter"],
          "wavlm":["wavlm_backbone","speaker_heldout_real_cache"],"acoustics":[],"words":["shared_detector_alignment","real_duration_reference"]}
