"""Read one schematic with JSON grammar and unique component and terminal keys.

Only syntax and key uniqueness constrain generation. A valid result can still
contain incorrect identities and wiring. Compare every result against the image.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
import torch

from continuous_netlist import Response, repeated_identity
from fast_decode import SingleToken, prefill
from joint_view import joint_view
from netlist_decode import transitions, INDEX
from predict import save
from read_trained import digest, load, validate_answer
from thermal import pause_if_hot


@dataclass
class ConstrainedResponse(Response):
    syntax: int = INDEX["start"]
    format_changes: int = 0
    identity_changes: int = 0

    def finalize(self, tokenizer):
        answer = self.result(tokenizer)
        answer.update(backend="rolling_unique_json", format_changes=self.format_changes,
                      identity_changes=self.identity_changes)
        return answer


def collision(response, token, tokenizer):
    """A previously used identity becomes irrevocable at its closing quote."""
    if token == 2:
        return False
    piece = tokenizer.convert_ids_to_tokens(token)
    if '"' not in piece:
        return False
    # Only an end-of-key token can complete a duplicate. A merged token may
    # include both quotes, so allow such tokens through the slow check too.
    if response.syntax not in (INDEX["ref"], INDEX["pin"]) and piece.count('"') < 2:
        return False
    raw = tokenizer.decode([*response.ids, token], skip_special_tokens=True)
    return repeated_identity(raw) in {"repeated_reference", "repeated_terminal"}


def unique_candidate(response, token, tokenizer, allowed):
    if not collision(response, token, tokenizer):
        return token
    # Alternatives remain sorted by model logits. Do not invent an identifier.
    response.identity_changes += 1
    for candidate in torch.argsort(allowed, descending=True, stable=True).tolist():
        if not collision(response, candidate, tokenizer):
            if not torch.isfinite(allowed[candidate]):
                raise ValueError("No admissible token")
            return candidate
    raise ValueError("No new identity available")


def window(model, contexts, prompts, responses):
    pause_if_hot()
    histories = [response.history(model.context) for response in responses]
    logits, cache, positions, mask, lengths = prefill(model, contexts, prompts, return_logits=True,
                                                       histories=histories)
    capacity = model.context - max(lengths)
    if capacity < 1:
        raise ValueError("No space for the next token")
    machine = transitions(model.tok, logits.shape[1], logits.device)
    for response, history, length in zip(responses, histories, lengths, strict=True):
        prefix = length - len(history)
        if response.prefix and response.prefix != prefix:
            raise ValueError("Image or prompt changed")
        response.prefix = prefix
        response.windows.append(dict(start=len(response.ids), history=len(history), input=length, capacity=capacity))
    tokens = None
    for step in range(capacity):
        if step == 1:
            decoder = SingleToken(model, cache, tokens[:, None], positions, mask, capacity)
            del cache
            decoder.capture(return_logits=True)
        if step:
            if step % 64 == 0:
                pause_if_hot()
            logits = decoder.next()
        states = torch.as_tensor([r.syntax for r in responses], device=logits.device)
        table = machine.index_select(0, states)
        filtered = logits.masked_fill(table < 0, -torch.inf)
        raw = logits.argmax(-1)
        chosen = filtered.argmax(-1)
        sequence = []
        for i, (token, preferred) in enumerate(torch.stack((chosen, raw), dim=1).tolist()):
            response = responses[i]
            if response.stopped:
                sequence.append(2)
                continue
            response.format_changes += int(token != preferred)
            token = unique_candidate(response, token, model.tok, filtered[i])
            sequence.append(token)
            if token == 2:
                if response.syntax != INDEX["done"]:
                    raise ValueError("Unexpected EOS")
                response.stopped = "end"
                continue
            ids = response.ids
            ids.append(token)
            if len(ids) % 128 == 0 and any(ids[-k*8:] == ids[-k:]*8 for k in range(1, 25)):
                response.stopped = "loop"
        tokens = torch.as_tensor(sequence, device=logits.device)
        if step:
            decoder.token.copy_(tokens[:, None])
        for response, new in zip(responses, table.gather(1, tokens[:, None]).flatten().tolist(), strict=True):
            if not response.stopped:
                if new < 0:
                    raise ValueError("Invalid transition")
                response.syntax = new
        if all(r.stopped for r in responses):
            break
    for response in responses:
        response.windows[-1]["end"] = len(response.ids)


@torch.inference_mode()
def decode(model, paths, prompt):
    contexts = []
    responses = [ConstrainedResponse() for _ in paths]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for path in paths:
            with Image.open(path) as image:
                contexts.append(joint_view(model, image.convert("RGB")))
        window(model, contexts, [prompt] * len(contexts), responses)
        for image, answer in zip(contexts, responses, strict=True):
            while not answer.stopped:
                window(model, [image], [prompt], [answer])
    return [a.finalize(model.tok) for a in responses]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.image.resolve() == args.output.resolve():
        parser.error("Output path must differ from the image")
    model, meta = load(args.directory, "cuda")
    answer, = decode(model, [args.image], meta["prompts"]["electrical"])
    record = dict(answer=answer, image=digest(args.image), weights=meta["checkpoint_sha256"],
                  manual_review_required=True, automatic_import_allowed=False)
    try:
        record["netlist"] = validate_answer("electrical", answer, None)
    except (ValueError, TypeError, IndexError, RecursionError) as exc:
        record["error"] = str(exc)[:128]
    save(args.output, record)


if __name__ == "__main__":
    main()
