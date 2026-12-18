"""One RGB input, one greedy decode using separate page and local features."""
import argparse
from pathlib import Path

from PIL import Image
import torch

from continuous_netlist import generate
from fast_decode import fast_batch
from joint_view import joint_view
from predict import save
from read_trained import load, validate_answer


@torch.inference_mode()
def decode(model, meta, paths, cap=None, *, overview=False, on_window=None):
    contexts = []
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for path in paths:
            with Image.open(path) as image:
                image = image.convert("RGB")
            context = model.view(image,1280)[0] if overview else joint_view(model,image)
            contexts.append(context)
        prompt = meta["prompts"]["electrical"]
        if cap is None:
            return generate(model,contexts,[prompt]*len(paths),on_window=on_window)
        # Only explicit reproduction of older fixed-budget comparisons uses this path.
        return fast_batch(model,contexts,[prompt]*len(paths),cap,context_size=model.context)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image",type=Path)
    cli.add_argument("--directory",type=Path,default=Path(__file__).resolve().parent)
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    model, meta = load(args.directory,"cuda")
    def record_window(index,response):
        if response["stopped"]=="continuing":
            save(args.output,dict(answer=response,weights=meta["checkpoint_sha256"],
                                  incomplete=True,manual_review_required=True))
    answer, = decode(model,meta,[args.image],on_window=record_window)
    result = dict(answer=answer, weights=meta["checkpoint_sha256"], manual_review_required=True)
    try:
        result["netlist"] = validate_answer("electrical",answer,None)
    except (ValueError,TypeError,IndexError,RecursionError) as exc:
        result["error"] = str(exc)[:128]
    save(args.output, result)


if __name__ == "__main__":
    main()
