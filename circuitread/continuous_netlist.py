"""Greedy electrical decoding with a rolling image-conditioned context.

Only the model's own generated token IDs cross a window boundary. A repeated
component or terminal makes an append-only answer invalid. It is reported as a
failure, never corrected or scored as a complete answer.
"""
from dataclasses import dataclass, field
import json
import re

import torch

from fast_decode import SingleToken, prefill
from thermal import pause_if_hot

# Tokenize only completed JSON strings. A string unfinished at the end of the
# current window is checked again on the next pass.
# Stop on an unmatched opening quote. Brackets in the unfinished value are
# still text, even if the current decode window ends partway through a name.
STRUCTURE = re.compile(r'"(?:[^"\\]|\\.)*"|[\[\]]|"')


def repeated_identity(raw):
    depth = 0
    references = set()
    terminals = set()
    expecting = 0
    for match in STRUCTURE.finditer(raw):
        text = match.group()
        if text == "[":
            depth += 1
            # Sheet -> component -> terminals -> [pin, net]. A fifth list
            # cannot be fixed by appending tokens. Never cap valid row counts.
            if depth > 4:
                return "invalid_nesting"
            if depth in (2,4):
                expecting = depth
            if depth == 2:
                terminals.clear()
        elif text == "]":
            if depth == 0:
                return "invalid_nesting"
            if expecting == depth:
                expecting = 0
            depth -= 1
        elif text == '"':
            break
        elif expecting == depth and depth in (2,4):
            try:
                key = json.loads(text)
            except ValueError:
                return "invalid_string"
            used = references if depth == 2 else terminals
            if key in used:
                return "repeated_reference" if depth == 2 else "repeated_terminal"
            used.add(key)
            expecting = 0
    return None


@dataclass
class Response:
    ids: list = field(default_factory=list)
    prefix: int = 0
    windows: list = field(default_factory=list)
    stopped: str = ""

    def history(self, context):
        available = context - self.prefix
        if not self.ids:
            return []
        # Preserve every preceding ID until the context actually fills. Once
        # full, retain the opening and recent suffix and leave room for progress.
        if len(self.ids)<available:
            return self.ids
        keep = available//2
        opening = min(64,keep//8)
        return self.ids[:opening] + self.ids[-(keep-opening):] if keep else []

    def result(self, tokenizer):
        return dict(raw=tokenizer.decode(self.ids,skip_special_tokens=True).strip(),tokens=len(self.ids),
                    prefix=self.prefix,windows=self.windows,stopped=self.stopped or "continuing",
                    backend="rolling_greedy",complete=self.stopped=="end")


def generate_window(model, contexts, prompts, states):
    """Use as much of the current batch's padded cache as physically possible."""
    pause_if_hot()
    histories = [state.history(model.context) for state in states]
    tokens, cache, positions, mask, lengths = prefill(model,contexts,prompts,histories=histories)
    capacity = model.context-max(lengths)
    if capacity<1:
        raise ValueError("Empty language context")
    for state, history, length in zip(states,histories,lengths,strict=True):
        prefix = length-len(history)
        if state.prefix and state.prefix!=prefix:
            raise ValueError("Image or prompt changed during decoding")
        state.prefix = prefix
        state.windows.append(dict(start=len(state.ids),history=len(history),input=length,capacity=capacity))
    decoder = None
    for step in range(capacity):
        if step==1:
            decoder = SingleToken(model,cache,tokens,positions,mask,capacity)
            del cache
            decoder.capture()
        if step:
            if step%64==0:
                pause_if_hot()
            tokens = decoder.next()
        for state,token in zip(states,tokens[:,0].tolist(),strict=True):
            if state.stopped:
                continue
            if token==2:
                state.stopped = "end"
                continue
            state.ids.append(token)
            # Stop provably invalid duplicate keys, without imposing a length
            # ceiling on a valid list of distinct parts or a high-pin-count IC.
            if (step+1)%256==0 or step+1==capacity:
                raw = model.tok.decode(state.ids,skip_special_tokens=True)
                state.stopped = repeated_identity(raw) or ""
                if not state.stopped and any(state.ids[-k*8:]==state.ids[-k:]*8 for k in range(1,25)):
                    state.stopped = "loop"
        if all(state.stopped for state in states):
            break
    for state in states:
        state.windows[-1]["end"] = len(state.ids)


@torch.inference_mode()
def generate(model, contexts, prompts, *, on_window=None):
    """Keep one uninterrupted answer per page. No reference input or repair."""
    if not contexts or len(contexts)!=len(prompts):
        raise ValueError("One prompt per page is required")
    states = [Response() for _ in contexts]
    generate_window(model,contexts,prompts,states)
    for i,state in enumerate(states):
        if on_window:
            on_window(i,state.result(model.tok))
    # First free the batch allocation. Keep the original RGB features and
    # re-prefill long pages one at a time to stay inside the laptop's VRAM.
    for i,state in enumerate(states):
        while not state.stopped:
            generate_window(model,[contexts[i]],[prompts[i]],[state])
            if on_window:
                on_window(i,state.result(model.tok))
    return [state.result(model.tok) for state in states]
