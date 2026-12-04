"""Audit one offline measurement environment and every model file. Does not read requests, journals or audio."""
import argparse,csv,hashlib,importlib,importlib.metadata as md,json,os,platform,sys
from pathlib import Path
from pool_scores import ASSET_PIN,sha,checked_asset_path
STAGES={
 "detector":(["torch","numpy","scipy","soundfile","transformers","librosa","numba","soxr","safetensors"],["transformers:WhisperConfig","whistress.model:WhiStress","whistress.inference_client.utils:get_word_emphasis_pairs","librosa:resample"]),
 "whisper":(["torch","numpy","scipy","soundfile","transformers","tokenizers","safetensors"],["transformers:WhisperProcessor","transformers:WhisperForConditionalGeneration"]),
 "wavlm":(["torch","torchaudio","numpy","scipy","soundfile","transformers","einops","f5-tts"],["transformers:WavLMModel","transformers:AutoFeatureExtractor","f5_tts.model.dataset:trim_silence"]),
 "audiojev":(["torch","numpy","scipy","soundfile","transformers","peft","audiojev-inference","accelerate","safetensors"],["audiojev_inference:AudioJev","audiojev_inference:Choice","audiojev_inference:Noul"]),
 "acoustics":(["numpy","scipy","soundfile","opensmile"],["opensmile:Smile","scipy.signal:resample_poly"]),
 "words":(["torch","numpy","scipy","soundfile","opensmile","librosa","numba","transformers","tokenizers","safetensors"],["word_acoustics:DirectWordTiming","transformers:WhisperForConditionalGeneration","transformers.models.whisper.generation_whisper:_dynamic_time_warping","transformers.models.whisper.generation_whisper:_median_filter","librosa:pyin"])}
GROUPS={"detector":["detector_code","detector_heads","shared_detector_alignment"],"whisper":["asr"],"wavlm":["wavlm_backbone","speaker_heldout_real_cache"],"audiojev":["audiojev","emotion_adapter"],"acoustics":[],"words":["shared_detector_alignment","real_duration_reference"]}
def check(config,stage):
    if os.getenv("CUDA_VISIBLE_DEVICES")!="-1" or os.getenv("HF_HUB_OFFLINE")!="1" or os.getenv("TRANSFORMERS_OFFLINE")!="1":raise ValueError("CPU and offline modes are required")
    problems=[];differences=[];result=dict(stage=stage,python=platform.python_version(),assets=[],packages={},imports={},problems=problems,version_differences=differences)
    manifest=Path(config["assets_csv"])
    if sha(manifest)!=ASSET_PIN:raise ValueError("Unknown asset inventory")
    version_file=Path(config["version_receipt"])
    if sha(version_file)!=config["version_receipt_sha256"]:raise ValueError("Unknown reference versions")
    venv=".venv-jev" if stage in ("words","acoustics","audiojev") else ".venv"
    reference=json.loads(version_file.read_bytes())["versions"][venv]
    if result["python"]!=reference["python"]:differences.append("python")
    with manifest.open(encoding="utf-8-sig",newline="") as f:inventory=list(csv.DictReader(f))
    for group in GROUPS[stage]:
        root=Path(config["roots"][group]).resolve();selected=[x for x in inventory if x["group"]==group]
        if not selected:raise ValueError("Unknown group "+group)
        for row in selected:
            file=checked_asset_path(root,row["file"],group)
            data=dict(group=group,file=row["file"],path=str(file),wanted_size=int(row["bytes"]),wanted_sha256=row["sha256"])
            if file.is_file():
                data.update(bytes=file.stat().st_size,sha256=sha(file))
                data["valid"]=data["bytes"]==data["wanted_size"] and data["sha256"]==data["wanted_sha256"]
            else:data["valid"]=False
            if not data["valid"]:problems.append("asset "+str(file))
            result["assets"].append(data)
    if stage=="detector":sys.path.insert(0,str(config["roots"]["detector_code"]))
    for pack in STAGES[stage][0]:
        try:
            actual=md.version(pack);expected=reference["packages"][pack];result["packages"][pack]={"present":actual,"local_reference":expected}
            if actual!=expected:differences.append(pack)
        except Exception as exc:problems.append(pack+" "+str(exc))
    for name in STAGES[stage][1]+["numpy:asarray","soundfile:read","scipy.signal:resample_poly"]:
        mod,attr=name.split(":")
        try:getattr(importlib.import_module(mod),attr);result["imports"][name]=True
        except Exception as exc:result["imports"][name]=False;problems.append(name+" "+repr(exc))
    if stage=="wavlm" and result["imports"]["f5_tts.model.dataset:trim_silence"]:
        module=sys.modules["f5_tts.model.dataset"]
        if Path(module.__file__).resolve()!=Path(config["repo"]).resolve()/"F5-TTS/src/f5_tts/model/dataset.py":problems.append("wrong dataset source")
    result["ready_for_parity"]=not problems
    return result
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--config",type=Path,required=True);p.add_argument("--instrument",choices=STAGES,required=True);a=p.parse_args()
    result=check(json.loads(a.config.read_bytes()),a.instrument)
    print(json.dumps(result,indent=2))
    if not result["ready_for_parity"]:raise SystemExit(2)
if __name__=="__main__":main()
