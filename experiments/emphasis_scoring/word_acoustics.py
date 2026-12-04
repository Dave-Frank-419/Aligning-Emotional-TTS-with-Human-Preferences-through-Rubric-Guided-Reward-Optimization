"""Derived from the December real-word and pool readers; original arithmetic with injected corpus paths."""
# SHA-256 of parent sources: {'measure_pool.py': '95e0b453524a7db2bcf7e06f9291092a1e5773d02cb0cf5a90493c62c6e7d126', 'inputs.py': '6d7d2a175544b8f0e8bb5c52117aac733c712e1f311175d871610f61425027fc', 'word_timing.py': '8db6a891dc979ecfde86abb984e2c62654c1581078e905559e8d2778470c9d8c', 'word_pitch.py': '98dadbfc44eef04401dbf3485814fd61d6a1c3272556bbc3b7dce63ffabc8b6a'}
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import resample_poly
import soundfile as sf

DEFAULT_MODEL = None
SAMPLE_RATE = 16000
HOP = 160
MIN_WORD_FRAMES = 5
MIN_UTTERANCE_FRAMES = 20
TRACK_VERSION = 1

def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_waveform(path):
    samples, sr = sf.read(path, dtype="float32", always_2d=True)
    wave = samples.mean(axis=1)
    if sr != 16000:
        factor = math.gcd(sr, 16000)
        wave = resample_poly(wave, 16000 // factor, sr // factor).astype("float32")
    if len(wave) == 0 or not np.isfinite(wave).all():
        raise ValueError(f"Empty or invalid waveform: {path}")
    return wave


def word_spans(text):
    """Match replay_dataset.word_spans without importing its training-data dependencies."""
    spans = []
    for token in re.finditer(chr(92)+"S+", text):
        raw = token.group()
        letters = [index for index, character in enumerate(raw) if character.isalnum()]
        if not letters:
            continue
        left, right = letters[0], letters[-1] + 1
        word = raw[left:right].casefold().replace("’", "'")
        word = "".join(c for c in word if c.isalnum() or c in "'-").strip("-'")
        spans.append((token.start() + left, token.start() + right, word))
    return spans


class DirectWordTiming:
    """A fixed teacher-forced transcript follows the original WAV's untrimmed 20-ms time grid."""
    def __init__(self, model_path=DEFAULT_MODEL):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        from transformers.models.whisper.generation_whisper import _dynamic_time_warping, _median_filter

        torch.set_num_threads(1)
        self.torch = torch
        self.dtw = _dynamic_time_warping
        self.filter = _median_filter
        self.model = WhisperForConditionalGeneration.from_pretrained(
            str(model_path),local_files_only=True,attn_implementation="eager").cpu().eval()
        self.processor = WhisperProcessor.from_pretrained(str(model_path),local_files_only=True)
        self.heads = self.model.generation_config.alignment_heads
        self.tokenizer = self.processor.tokenizer
        self.prefix = [self.model.config.decoder_start_token_id, self.tokenizer.convert_tokens_to_ids("<|notimestamps|>")]
        self.encoder = self.model.model.encoder
        self.max_positions = self.encoder.config.max_source_positions

    def word_times(self, wave16, words, *, short_padding=True):
        if not words or not (320 <= len(wave16) <= self.max_positions * 320):
            raise ValueError("Need a nonempty transcript and a 20 ms to 30 s recording")
        segments = [self.tokenizer.encode(" " + word, add_special_tokens=False) for word in words]
        ids = self.prefix + [token for piece in segments for token in piece]
        if len(ids) > self.model.config.max_target_positions:
            raise ValueError("Transcript too long for Whisper")
        # Original feature extractor preserves the same log-mel scaling before cropping its silence tail.
        features = self.processor.feature_extractor(wave16, sampling_rate=16000, return_tensors="pt").input_features
        frames = math.ceil(len(wave16) / 320) + 50 if short_padding else self.max_positions
        frames = min(frames, self.max_positions)
        torch = self.torch
        with torch.inference_mode():
            self.encoder.config.max_source_positions = frames
            self.encoder.embed_positions.num_embeddings = frames
            try:
                encoded = self.encoder(features[:, :, :2 * frames], output_attentions=False)
                decoded = self.model.model.decoder(input_ids=torch.tensor([ids]),
                    encoder_hidden_states=encoded.last_hidden_state, output_attentions=True, use_cache=False)
            finally:
                self.encoder.config.max_source_positions = self.max_positions
                self.encoder.embed_positions.num_embeddings = self.max_positions
            att = torch.stack([decoded.cross_attentions[layer][0, head] for layer, head in self.heads])
            att = att[:, len(self.prefix)-1:, :len(wave16)//320]
            sd, avg = torch.std_mean(att, dim=-2, unbiased=False, keepdim=True)
            filtered = self.filter((att-avg)/sd.clamp_min(1e-8),self.model.config.median_filter_width).mean(dim=0)
            token_indices, frame_indices = self.dtw(-filtered.double().numpy())
        spans = []
        first = 0
        for piece in segments:
            selected = frame_indices[(token_indices >= first) & (token_indices < first + len(piece))]
            # As in the original direct reader, neighboring spans can share one 20-ms frame.
            spans.append([.02*int(selected.min()), .02*(int(selected.max())+1)] if selected.size else None)
            first += len(piece)
        return spans

@lru_cache(maxsize=1)
def _extractors():
    import opensmile

    return tuple(opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=level)
                 for level in (opensmile.FeatureLevel.LowLevelDescriptors, opensmile.FeatureLevel.Functionals))


def _pitch_features(time, raw, voiced, prefix):
    raw = np.array(raw, dtype=np.float64, copy=True)
    time = np.asarray(time, dtype=np.float64)
    voiced = np.asarray(voiced, dtype=bool) & np.isfinite(raw)
    raw[~voiced] = np.nan
    which = np.flatnonzero(voiced)
    smoothed = np.full_like(raw, np.nan)
    relative = np.full_like(raw, np.nan)
    p20 = p80 = np.nan
    if len(which):
        interior = np.arange(which[0], which[-1] + 1)
        filled = np.interp(time[interior], time[which], raw[which])
        filtered = median_filter(filled, size=5, mode="nearest")
        smoothed[which] = filtered[which - which[0]]
        if len(which) >= MIN_UTTERANCE_FRAMES:
            relative[which] = smoothed[which] - np.median(smoothed[which])
            p20, p80 = np.percentile(raw[which], [20, 80])
    return {prefix + "_time": time, prefix + "_voiced": voiced,
            prefix + "_raw_st": raw.astype(np.float32), prefix + "_absolute_st": smoothed.astype(np.float32),
            prefix + "_relative_st": relative.astype(np.float32), prefix + "_p20_st": p20,
            prefix + "_p80_st": p80, prefix + "_range_st": p80 - p20,
            prefix + "_utterance_voiced_frames": len(which)}


def _measure(x, sr):
    import librosa

    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Empty or non-finite waveform")
    chunk = sr * 10 // 1000
    full = len(x) // chunk
    boundaries = np.arange(0, len(x), chunk)
    ends = np.append(boundaries[1:], len(x))
    power = np.add.reduceat(x.astype(np.float64) ** 2, boundaries) / (ends - boundaries)
    active = np.flatnonzero(10 * np.log10(np.maximum(power[:full], 1e-20)) >= -42)
    a, b = (int(active[0]*chunk), int((active[-1]+1)*chunk)) if active.size else (0, len(x))
    part = x[a:b]
    g = math.gcd(sr, SAMPLE_RATE)
    if sr != SAMPLE_RATE:
        part = resample_poly(part, SAMPLE_RATE // g, sr // g).astype(np.float32)
    raw_rms = max(float(np.sqrt(np.mean(part.astype(np.float64)**2))), 1e-10)
    gain_db = -26 - 20 * math.log10(raw_rms)
    audio = (part * 10**(gain_db / 20)).astype(np.float32)
    lld, functionals = _extractors()
    frames = lld.process_signal(audio, SAMPLE_RATE)
    sm_raw = frames["F0semitoneFrom27.5Hz_sma3nz"].to_numpy()
    # Frame support comes from openSMILE. Use its midpoint, not the pYIN index.
    starts = frames.index.get_level_values("start").total_seconds().to_numpy()
    ends_sm = frames.index.get_level_values("end").total_seconds().to_numpy()
    sm_time = a / sr + 0.5 * (starts + ends_sm)
    exact = functionals.process_signal(audio, SAMPLE_RATE).iloc[0]
    f0, voiced, _ = librosa.pyin(audio, fmin=60, fmax=700, sr=SAMPLE_RATE, frame_length=1024, hop_length=HOP)
    py_time = a / sr + np.arange(len(f0)) * HOP / SAMPLE_RATE  # pYIN defaults to center=True
    with np.errstate(divide="ignore", invalid="ignore"):
        py_st = 12 * np.log2(f0 / 27.5)
    features = _pitch_features(sm_time, sm_raw, sm_raw > 0, "sm")
    features.update(_pitch_features(py_time, py_st, voiced, "pyin"))
    source_db = 10 * np.log10(np.maximum(power, 1e-20))
    features.update(trim_start_s=a/sr, trim_end_s=b/sr, wav_duration_s=len(x)/sr,
                    gain_db=gain_db, track_version=TRACK_VERSION,
                    sm_functional_range_st=float(exact["F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2"]),
                    level_edges=np.append(boundaries, len(x)) / sr,
                    level_time=0.5 * (boundaries + ends) / sr,
                    level_power=power.astype(np.float32),
                    level_db=(source_db + gain_db).astype(np.float32))
    return features


def extract_track(path, expected_sha256=None):
    """Read one WAV once, bind the features to its bytes, and return a numeric-only record."""
    import soundfile as sf

    contents = Path(path).read_bytes()
    actual = hashlib.sha256(contents).hexdigest()
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"WAV bytes disagree with the manifest SHA-256 for {path}")
    samples, sr = sf.read(io.BytesIO(contents), dtype="float32", always_2d=True)
    return _measure(samples.mean(axis=1, dtype=np.float32), sr)


def word_reading(track, start_seconds, end_seconds):
    """Measure one half-open aligned word interval on the original WAV timeline.

    Relative pitch is centered separately for each tracker on that utterance's voiced
    median of the smoothed contour. Report missing values and the reason explicitly.
    Word level uses overlap-weighted 10-ms RMS blocks of the original-rate mono signal.
    The normalized level adds the same gain used during pitch preprocessing.
    """
    left, right = float(start_seconds), float(end_seconds)
    valid = np.isfinite(left) and np.isfinite(right) and 0 <= left < right <= float(track["wav_duration_s"])+1e-7
    result = {"duration_s": right-left if valid else np.nan, "level_dbfs": np.nan, "original_level_dbfs": np.nan}
    if valid:
        edges = track["level_edges"]
        overlap = np.clip(np.minimum(edges[1:], right) - np.maximum(edges[:-1], left), 0, None)
        source_power = float(np.dot(track["level_power"], overlap) / overlap.sum())
        result["original_level_dbfs"] = 10 * math.log10(max(source_power, 1e-20))
        result["level_dbfs"] = result["original_level_dbfs"] + float(track["gain_db"])
    for prefix in ("sm", "pyin"):
        times = track[prefix + "_time"]
        select = (times >= left) & (times < right) & track[prefix + "_voiced"]
        count = int(select.sum()) if valid else 0
        if not valid:
            status = "outside_recording"
        elif int(track[prefix + "_utterance_voiced_frames"]) < MIN_UTTERANCE_FRAMES:
            status = "too_few_utterance_frames"
        elif count < MIN_WORD_FRAMES:
            status = "too_few_word_frames"
        else:
            status = "ok"
        result[prefix + "_voiced_frames"] = count
        result[prefix + "_status"] = status
        for key in ("_absolute_st", "_relative_st"):
            result[prefix + key] = float(np.median(track[prefix + key][select])) if status == "ok" else np.nan
    return result

def f(x):
    return float(x) if x not in ("",None) and math.isfinite(float(x)) else None


def ratio(words,i):
    dur=f(words[i]["duration_s"]); others=[f(w["duration_s"]) for j,w in enumerate(words) if j!=i]
    if dur and others and all(x is not None and x>0 for x in others): return dur/statistics.median(others)

def union_excluding(spans, index):
    target=spans[index]
    if not target or not all(v is not None and math.isfinite(v) for v in target): return []
    l,r=target
    if r<=l:return []
    pieces=[]
    for j,s in enumerate(spans):
        if j==index or not s or None in s or s[1]<=s[0]:continue
        if s[0]<l:pieces.append((s[0],min(s[1],l)))
        if s[1]>r:pieces.append((max(s[0],r),s[1]))
    merged=[]
    for a,b in sorted(pieces):
        if b<=a:continue
        if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(merged[-1][1],b))
        else:merged.append((a,b))
    return merged


def word_over_rest(level_edges,level_power,spans,i,target_original_db):
    if target_original_db is None or any(not s or None in s for s in spans):return None
    pieces=union_excluding(spans,i)
    if not pieces:return None
    weights=np.zeros(len(level_power))
    for a,b in pieces:weights+=np.clip(np.minimum(level_edges[1:],b)-np.maximum(level_edges[:-1],a),0,None)
    if not weights.sum():return None
    assert np.all(weights<=np.diff(level_edges)+1e-8)
    db=10*math.log10(max(np.dot(weights,level_power)/weights.sum(),1e-20))
    return target_original_db-db


def row_signature(r):
    return hashlib.sha256(json.dumps(r,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def measure(req,align,norms):
    i=int(req['word_index']);lex=word_spans(req['text'])
    assert lex[i]==(int(req['char_start']),int(req['char_end']),req['target_word'])
    p=Path(req['path'])
    if not p.is_absolute(): raise ValueError('Expected a verified absolute WAV path')
    track=extract_track(p,req['audio_sha256'])
    times=align.word_times(read_waveform(p),[w for a,b,w in lex])
    assert len(times)==len(lex) and sha256(p)==req['audio_sha256']
    words=[word_reading(track,*(s if s else [math.nan,math.nan])) for s in times]
    target=words[i];norm=norms.get((int(req['voice']),req['target_word']));rel_d=ratio(words,i)
    row={k:req[k] for k in ('id','audio_sha256','target_word','text','voice','emotion','sentence','word_index')}
    row.update(input_row_sha256=row_signature(req),word_times_s=times,sm_relative_st=f(target['sm_relative_st']),pyin_relative_st=f(target['pyin_relative_st']),sm_status=target['sm_status'],pyin_status=target['pyin_status'],level_dbfs=f(target['level_dbfs']),level_over_rest_db=word_over_rest(track['level_edges'],track['level_power'],times,i,f(target['original_level_dbfs'])),duration_ms=1000*target['duration_s'] if f(target['duration_s']) is not None else None,relative_duration=rel_d,lexical_duration_ratio=rel_d/norm if norm and rel_d else None)
    for k in ('sm','pyin'):
        selected=track[k+'_voiced'].copy()
        if times[i]: selected&=~((track[k+'_time']>=times[i][0])&(track[k+'_time']<times[i][1]))
        use=f(target[k+'_absolute_st'])
        row[k+'_over_rest_st']=float(use-np.median(track[k+'_absolute_st'][selected])) if use is not None and selected.sum()>=5 else None
    return row

