"""Score a second, neural coordinate readout from the same image and greedy generation."""
import json

import torch

from coordinate_queries import positions
from fast_decode import fast_batch
from model import sized
from spatial_pointer import replace_coordinates


def enabled(model):
    return hasattr(getattr(model.topology,"fine",None),"pointer")


@torch.inference_mode()
def local_view(model,image):
    view = sized(image,1280)
    encoded = model._encode_page(view,True,None)
    inputs,graph = model._topology(encoded,None,None,False)
    keys = None
    if enabled(model):
        keys = model.topology.fine.pointer.key_grid(encoded[0],graph["geometry_features"])
    return inputs,graph,keys


def read_coordinates(model,answer,task,grid,trace):
    """Only consider complete answers with exact offsets in the decoder's own token stream."""
    if answer["stopped"]!="end":
        return dict(status="incomplete")
    ids,hidden = trace
    raw = answer["raw"]
    if model.tok.encode(raw,add_special_tokens=False)!=ids:
        return dict(status="token_mismatch")
    try:
        query = positions(model.tok,task,raw)
    except (TypeError,ValueError,KeyError,IndexError,RecursionError):
        return dict(status="invalid")
    if not query["indices"]:
        return dict(status="empty")
    if hidden.shape[0]!=len(ids) or query["tokens"]!=len(ids)+1:
        raise RuntimeError("Off-by-one in the greedy hidden trajectory")
    # Only the causal state before the x coordinate, its semantic role and visual
    # keys enter the predictor. The coordinate digits are never supplied as features.
    head = model.topology.fine.pointer
    points,confidence = head.locate(hidden,query["indices"],query["roles"],grid)
    records = replace_coordinates(task,json.loads(raw),points)
    return dict(status="located",raw=json.dumps(records,ensure_ascii=False,separators=(",",":")),
                confidence=confidence)


def decoded(answer):
    """Keep invalid, empty or truncated generations unchanged and count them in the denominator."""
    pointer = answer["pointer"]
    if pointer["status"]!="located":
        return answer
    return dict(answer,raw=pointer["raw"])


@torch.inference_mode()
def predict(model,inputs,prompts,tasks,grids,cap):
    trace = [] if enabled(model) else None
    answers = fast_batch(model,inputs,prompts,cap,context_size=model.context,trajectory=trace)
    if trace is not None:
        for answer,task,grid,history in zip(answers,tasks,grids,trace,strict=True):
            answer["pointer"] = read_coordinates(model,answer,task,grid,history)
    return answers
