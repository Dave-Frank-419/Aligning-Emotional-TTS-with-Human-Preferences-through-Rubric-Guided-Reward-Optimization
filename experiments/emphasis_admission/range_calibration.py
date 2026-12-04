"""Sentence-separated duration reference and admissible acoustic bounds."""
import csv, hashlib, json, math, statistics
from collections import defaultdict
from functools import lru_cache
from itertools import groupby
from admission_paths import PROJECT, STEP3

B=STEP3/"word_range"
METRICS=('sm_relative_st','pyin_relative_st','level_over_rest_db','lexical_duration_ratio')
SCOPES=('speaker_emotion','six_speakers_by_emotion')

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def num(x):
    if x=='' or x is None:return None
    y=float(x);assert math.isfinite(y);return y

def fold(sentence):
    salt=f'emphasis-joint95-v1|{int(sentence)}'
    return int.from_bytes(hashlib.sha256(salt.encode()).digest()[:8],'big')%5

def normed_words(words):
    durations=[num(w['duration_s']) for w in words]
    if len(durations)<2 or any(d is None or d<=0 for d in durations):return
    for i,w in enumerate(words):
        yield (int(w['speaker']),w['word'],fold(w['sentence'])),durations[i]/statistics.median(durations[:i]+durations[i+1:])

def real_norms():
    path=PROJECT/'local_runs/control/range_markers_20261203/real_words.csv'
    inputs=json.loads((B/'inputs_receipt.json').read_text('utf-8'))
    assert sha(path)==inputs[path.relative_to(PROJECT).as_posix()]
    buckets=defaultdict(list)
    with path.open(newline='',encoding='utf-8-sig') as f:
        for _,items in groupby(csv.DictReader(f),lambda r:r['recording']):
            for key,ratio in normed_words(list(items)):
                buckets[key].append(ratio)
    @lru_cache(maxsize=None)
    def norm(voice,word,outer):
        vals=[x for s in range(11,21) if s!=voice for h in range(5) if h not in (outer,(outer+1)%5) for x in buckets.get((s,word,h),())]
        return statistics.median(vals) if vals else None
    return norm

def all_status(vals):
    if 'missing' in vals:return 'missing'
    return 'inside' if all(x=='inside' for x in vals) else 'outside'

def bounds_decisions(observation,metrics):
    original=[metrics[m] for m in METRICS]
    expected=set(original);assert expected<=set(('inside','above','below','missing'))
    out={m:(all_status([z]),False) for m,z in zip(METRICS,original)}
    out['baseline']=(all_status(original),False)
    upper=['inside' if z=='below' else z for z in original]
    out['upper_only']=(all_status(upper),False)
    raw_missing=observation['pyin_relative_st']==''
    rest=original[:]
    abstain=raw_missing and original[0]!='missing'
    if abstain:rest.pop(1)
    out['pyin_abstains']=(all_status(rest),abstain)
    return out
