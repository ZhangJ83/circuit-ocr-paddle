"""Locate answer coordinate queries without transferring target coordinates to the predictor."""
import json
import re
from collections import Counter


# Quoted references, values, pin numbers and label names are never coordinate tokens.
FIELD = re.compile(r'"(?:\\.|[^"\\])*"|-?\d+')


def query_targets(task,answer):
    records = json.loads(answer)
    if not isinstance(records,list):
        raise ValueError("Expected a JSON list")
    result = []
    if task=="component":
        for ref,kind,value,center,pins in records:
            result.append((6,center))
            result.extend((0,point) for name,point in pins)
    elif task=="attachment":
        result.extend((5,point) for role,name,point in records)
    elif task=="device":
        ref,kind,value,pins = records
        result.extend((0,[x,y]) for name,x,y in pins)
    else:
        raise ValueError("Requires a localization task")
    if any(len(point)!=2 or any(type(x) is not int or not 0<=x<=1000 for x in point)
           for _,point in result):
        raise ValueError("Invalid coordinate pair")
    return result


def positions(tokenizer,task,answer):
    targets = query_targets(task,answer)
    numbers = [match for match in FIELD.finditer(answer) if match[0][0]!='"']
    values = [int(x[0]) for x in numbers]
    if values != [integer for _,pair in targets for integer in pair]:
        raise ValueError("Mismatched coordinates")
    tokens = tokenizer(answer,add_special_tokens=False,return_offsets_mapping=True)
    # The final layer state at this index predicts the first digit. The decoder
    # has seen the name of the current pin or label but has not seen its location.
    offsets = {start:i for i,(start,end) in enumerate(tokens["offset_mapping"]) if end>start}
    indices = [offsets[m.start()] for m in numbers[::2]]
    roles = [role for role,_ in targets]
    return dict(indices=indices,roles=roles,points=[point for _,point in targets],tokens=len(tokens["input_ids"])+1)


def frame_labels(task,answer,box,frame,triples=None):
    """Change the scale and origin of one fully visible crop, preserving every identity."""
    from spatial_pointer import replace_coordinates
    left,top,extra=frame
    side = box[2]-box[0]
    if (side!=box[3]-box[1] or not 0<extra<=side//5
            or not 0<=left<=extra or not 0<=top<=extra):
        raise ValueError("Invalid square crop margins")

    def place(point):
        return [round((value*side+shift*1000)/(side+extra))
                for value,shift in zip(point,(left,top),strict=True)]

    targets=query_targets(task,answer)
    adjusted=replace_coordinates(task,json.loads(answer),[place(p) for _,p in targets])
    paths=[[place(p) for p in triple] for triple in (triples or [])]
    return adjusted,paths


def check_plan(tokenizer,folder):
    counts = Counter()
    cached = {}
    skipped = Counter()
    for row in map(json.loads,(folder/"rows.jsonl").open()):
        task = row["task"]
        if task not in ("component","attachment","device"):
            continue
        key = (task,row["answer"])
        if key not in cached:
            cached[key] = positions(tokenizer,*key)
        record=cached[key]
        if record["tokens"]!=row["tokens"]:
            raise ValueError("Token count changed")
        if not record["points"]:
            skipped[task]+=1
        counts[task]+=len(record["points"])
    return dict(records=len(cached),queries=counts,empty=skipped)


if __name__=="__main__":
    from pathlib import Path
    import sys
    from transformers import AutoTokenizer
    from full_model import BASE
    tokenizer=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    for name in sys.argv[1:]:
        print(name,check_plan(tokenizer,Path(name)),flush=True)
