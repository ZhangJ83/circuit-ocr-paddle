"""Draft an independent pin checklist from visible labels on rectangular IC bodies."""
from argparse import ArgumentParser
from pathlib import Path

from PIL import Image

import link_body_edges
import read_body_edges
from predict import save
from read_trained import digest, load


def review(model, checkpoint, image):
    checksum = digest(image)
    with Image.open(image) as original:
        size = list(original.size)
        raw = read_body_edges.review(model, original.convert("L"))
    links = link_body_edges.link(raw)
    if checksum != digest(image):
        raise RuntimeError("The input image changed during recognition")
    return dict(
        checkpoint=checkpoint, image=checksum, size=size, units=raw["units"],
        method=raw["method"], automatic_import_allowed=False, manual_review_required=True,
        reader=digest(Path(read_body_edges.__file__)), postprocess=digest(Path(link_body_edges.__file__)),
        observations=raw["observations"], headings=raw["headings"],
        bodies=[dict(box=item["box"], proposed=ref)
                for item, ref in zip(raw["bodies"], links["labels"], strict=True)],
        candidates=links["unique"], conflicts=links["conflicts"], unresolved=links["rejected"],
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json" or args.output.exists() or args.output.is_symlink():
        parser.error("Use a new JSON file")
    model, info = load(Path(__file__).resolve().parent, "cuda")
    result = review(model, info["checkpoint_sha256"], args.image)
    save(args.output, result)
    print(args.output, len(result["candidates"]), "candidates,",
          len(result["conflicts"]), "conflicts,", len(result["unresolved"]), "unresolved.")
    print("Manual review required. No electrical connections were modified.")


if __name__ == "__main__":
    main()
