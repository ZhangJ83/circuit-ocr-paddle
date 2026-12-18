"""Read a circuit page using only files in an exported CircuitRead directory."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from PIL import Image
from safetensors.torch import load_file
import torch

from full_model import CONTEXT, FullCircuitRead
from fast_decode import fast_batch, precast_projections
from predict import exported_graph, grid_for, parse_raw, schema_check
from verify_full import facts

ROOT = Path(__file__).resolve().parent


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(8 << 20), b""):
            result.update(data)
    return result.hexdigest()


def load(directory, device):
    meta = json.loads((directory/"release.json").read_text(encoding="utf8"))
    if meta["stage"] not in {"P2", "S1", "S2"} or meta["vision"]!="sparse":
        raise ValueError("expected a full Sparse-1280 export")
    for name, sha in meta["files"].items():
        path = directory/name
        if not path.resolve().is_relative_to(directory.resolve()) or digest(path)!=sha:
            raise ValueError("missing or modified file "+name)
    model = FullCircuitRead(path=directory/"backbone", **meta["spec"])
    extra = load_file(str(directory/"topology.safetensors"), device="cpu")
    expected = {name for name in model.state_dict() if not name.startswith("base.")}
    if expected!=extra.keys():
        raise ValueError("incomplete topology, projector or fusion weights")
    model.load_state_dict(extra, strict=False)
    model.context = CONTEXT[meta["stage"]]
    model.vision_mode = meta["vision"]
    model.cache_layout = True
    if torch.device(device).type=="cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        precast_projections(model, dtype)
    return model.to(device).eval(), meta


def validate_answer(task, response, grid):
    if response["stopped"]!="end":
        raise ValueError("generation stopped before EOS")
    answer = parse_raw(response["raw"])
    if task=="cr1":
        schema_check(answer, grid)
    elif task=="electrical":
        facts(answer, set())
    elif task=="inventory":
        if not isinstance(answer,list) or not answer:
            raise ValueError("expected a component inventory")
        for row in answer:
            if not isinstance(row,list) or len(row)!=3 or not all(isinstance(s,str) for s in row):
                raise ValueError("invalid inventory row")
    elif task=="text":
        schema_check(dict(c=[],w=[],j=[],t=answer), grid)
    return answer


@torch.inference_mode()
def read_image(model, meta, filename, task, grid=None, limit=None, evidence=False, fast=False, syntax=False, trim=False):
    with Image.open(filename) as image:
        image = image.convert("RGB")
    original_size = image.size
    if trim:
        from sheet_view import sheet_box
        if task != "electrical" or evidence:
            raise ValueError("Use --trim for the electrical task without coordinate evidence")
        box = sheet_box(image)
        image = image.crop(box)
    grid = grid or grid_for(image)
    message = meta["prompts"][task].replace("GRID_VALUE",str(grid))
    cuda = next(model.parameters()).is_cuda
    if syntax and (task != "electrical" or not cuda):
        raise ValueError("The electrical syntax decoder requires CUDA and --task electrical")
    precision = nullcontext()
    if cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        precision = torch.autocast("cuda", dtype)
    with precision:
        encoded, graph = model.view(image, budget=1280)
        if (fast or syntax) and cuda:
            cap = min(limit or model.context, model.context)
            decode = fast_batch
            if syntax:
                from netlist_decode import decode_netlists
                decode = decode_netlists
            response, = decode(model, [encoded], [message], cap, context_size=model.context)
        else:
            response = model.decode(encoded, message, limit or model.context)
    result = dict(file=filename.name, size=list(image.size), grid=grid, stage=meta["stage"],
                  task=task, response=response, valid_format=False)
    if trim:
        result.update(original_size=list(original_size), box=list(box))
    if evidence:
        result["local_graph"] = exported_graph(encoded,graph)
    try:
        result["answer"] = validate_answer(task,response,grid)
        result["valid_format"] = True
    except (IndexError, TypeError, ValueError, KeyError, RecursionError) as error:
        result["format_error"] = str(error)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    parser.add_argument("--model",type=Path,default=ROOT)
    parser.add_argument("--task",choices=["electrical","inventory","text","cr1"],default="electrical")
    parser.add_argument("--device",choices=["cpu","cuda","auto"],default="auto")
    parser.add_argument("--grid",type=int)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--evidence",action="store_true")
    parser.add_argument("--fast",action="store_true",help="use grouped static KV decoding on CUDA")
    parser.add_argument("--syntax", action="store_true", help="mask invalid JSON continuations for electrical on CUDA")
    parser.add_argument("--trim", action="store_true", help="enlarge the visible circuit using only image pixels")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if (args.grid is not None and args.grid<=0) or (args.limit is not None and args.limit<=0):
        parser.error("grid and limit must be positive")
    if args.output and args.output.exists():
        parser.error("use a new output name")
    if not args.image.is_file():
        parser.error("image file does not exist")
    device = args.device
    if device=="auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.syntax and (device != "cuda" or args.task != "electrical"):
        parser.error("--syntax requires CUDA and --task electrical")
    if device=="cpu":
        torch.set_num_threads(min(torch.get_num_threads(),6))
    model, meta = load(args.model.resolve(),device)
    result = read_image(model,meta,args.image,args.task,args.grid,args.limit,args.evidence,args.fast,args.syntax,args.trim)
    text = json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)
    if args.output:
        args.output.parent.mkdir(exist_ok=True,parents=True)
        with args.output.open("x",encoding="utf8") as f:
            f.write(text+"\n")
    else:
        print(text)
    if not result["valid_format"]:
        print("Incomplete or invalid output. Inspect the raw response.",file=sys.stderr)
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())
