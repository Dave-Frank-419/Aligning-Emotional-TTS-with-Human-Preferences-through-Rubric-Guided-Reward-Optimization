"""The historical word boundaries, detector alignment, request roles and scalar score definitions."""
import re

def literal(word):
    return "".join(c for c in word.casefold().replace("’", "'") if c.isalnum() or c in "'-").strip("-'")


def word_spans(text):
    spans = []
    for token in re.finditer(r"\S+", text):
        raw = token.group()
        start = next((i for i, c in enumerate(raw) if c.isalnum()), None)
        if start is None:
            continue
        end = max(i for i, c in enumerate(raw) if c.isalnum()) + 1
        spans.append((token.start() + start, token.start() + end, literal(raw[start:end])))
    return spans
def require(ok, message):
    if not ok:
        raise ValueError(message)


def index(rows):
    by={}
    for row in rows:
        key=row["id"]
        require(key not in by,"Duplicate ID: "+key)
        by[key]=row
    return by


def target_positions(t):
    spans=[(a,b) for a,b,w in word_spans(t["text"])]
    result=[]
    for field in ("emphasis_span","second_emphasis_span"):
        mark=t[field]
        if mark is not None:
            require(tuple(mark) in spans,"Marker does not coincide with a whole word in the training transcript")
            result.append(spans.index(tuple(mark)))
    require(len(set(result))==len(result),"Duplicate target position")
    return result


def validated_scores(record,text):
    if record.get("status")!="scored":
        return [],record.get("status","missing_score_row")
    if type(record.get("decoder_tokens")) is not int or not 1<=record["decoder_tokens"]<=30:
        return [],"decoder_truncated"
    expected=[w for a,b,w in word_spans(text)]
    pairs=record.get("scores")
    if not isinstance(pairs,list) or len(pairs)!=len(expected) or any(
        not isinstance(x,list) or len(x)!=2 or not isinstance(x[0],str) for x in pairs):
        return [],"alignment_failed"
    if expected!=[literal(x[0]) for x in pairs]:
        return [],"alignment_failed"
    if any(type(x[1]) not in (int,float) or not 0<=x[1]<=1 for x in pairs):
        return [],"invalid_score"
    return [x[1] for x in pairs],"measured"
def metric(scores,wanted):
    if not scores:
        return dict(top=False,strict=False,both_high=False,requested_min=None,gap=None,unique_top=None)
    winners=[i for i,v in enumerate(scores) if v==max(scores)]
    unique=winners[0] if len(winners)==1 else None
    if not wanted:
        return dict(top=False,strict=False,both_high=False,requested_min=None,gap=None,unique_top=unique)
    own=min(scores[i] for i in wanted)
    rest=[v for i,v in enumerate(scores) if i not in wanted]
    require(bool(rest),"Need at least one non-target position")
    competitor=max(rest)
    return dict(top=own>competitor,strict=own>=.75 and competitor<=.25,both_high=own>=.75,
                requested_min=own,gap=own-competitor,unique_top=unique)
