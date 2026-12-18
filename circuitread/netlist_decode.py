"""Greedy one-pass electrical decoding with a JSON syntax mask.

Only brackets, field order, string boundaries and required nonempty strings
are constrained. Component identities and links always come from model logits.
Duplicate identities, loops and truncated outputs still fail validation.
"""
from functools import lru_cache
import re

import numpy as np
import torch

from fast_decode import SingleToken, prefill
from thermal import pause_if_hot


DELIMITERS = {
    "start": {"[": "component"},
    "component": {"[": "open_ref"},
    "open_ref": {'"': "empty_ref"},
    "kind_comma": {",": "open_kind"},
    "open_kind": {'"': "kind"},
    "value_comma": {",": "open_value"},
    "open_value": {'"': "value"},
    "pins_comma": {",": "pins"},
    "pins": {"[": "pin_row"},
    "pin_row": {"[": "open_pin"},
    "open_pin": {'"': "empty_pin"},
    "net_comma": {",": "open_net"},
    "open_net": {'"': "empty_net"},
    "close_pin": {"]": "after_pin"},
    "after_pin": {",": "pin_row", "]": "close_component"},
    "close_component": {"]": "after_component"},
    "after_component": {",": "component", "]": "done"},
    "done": {},
}
STRINGS = {"ref": "kind_comma", "kind": "value_comma", "value": "pins_comma",
           "pin": "net_comma", "net": "close_pin"}
STATES = list(DELIMITERS) + list(STRINGS) + ["empty_ref", "empty_pin", "empty_net"]
STATES.extend("escape_"+field for field in STRINGS)
INDEX = {s: i for i, s in enumerate(STATES)}


def advance(state, piece):
    for char in piece:
        if state in DELIMITERS:
            state = DELIMITERS[state].get(char)
            if state is None:
                return -1
        elif state.startswith("escape_"):
            if char not in '"\\/bfnrt':
                return -1
            state = state[7:]
        elif char == '"':
            if state not in STRINGS:
                return -1
            state = STRINGS[state]
        elif ord(char) < 32:
            return -1
        else:
            state = state.removeprefix("empty_")
            if char == "\\":
                state = "escape_" + state
    return INDEX[state]


@lru_cache(maxsize=1)
def transitions(tokenizer, vocab_size, device):
    """Compile the exported Paddle tokenizer once. A single token can span delimiters."""
    table = np.full((len(STATES), vocab_size), -1, dtype=np.int8)
    special = set(tokenizer.all_special_ids)
    plain = []
    for token, index in tokenizer.get_vocab().items():
        if index in special or not token:
            continue
        if re.fullmatch(r"<0x[0-9a-fA-F]{2}>", token):
            if int(token[3:5], 16) < 128:
                continue
            # A non-ASCII UTF-8 byte never contributes JSON punctuation.
            plain.append(index)
            continue
        piece = token.replace("▁", " ")
        if not any(c in piece for c in '"[]\\,') and piece.isprintable():
            plain.append(index)
            if piece not in set("/bfnrt"):
                continue
        for row, state in enumerate(STATES):
            table[row, index] = advance(state, piece)
    for state in STRINGS:
        table[INDEX[state], plain] = INDEX[state]
    for field in ("ref", "pin", "net"):
        table[INDEX["empty_"+field], plain] = INDEX[field]
    if tokenizer.eos_token_id != 2:
        raise ValueError("Unexpected EOS")
    table[INDEX["done"], 2] = INDEX["done"]
    return torch.as_tensor(table, device=device)


@torch.inference_mode()
def decode_netlists(model, contexts, messages, cap, *, context_size):
    pause_if_hot()
    logits, cache, positions, mask, lengths = prefill(model, contexts, messages, return_logits=True)
    limit = min(cap, context_size-max(lengths))
    if not 0 < limit <= context_size <= model.context:
        raise ValueError("Invalid decoder budget")
    grammar = transitions(model.tok, logits.shape[-1], logits.device)
    states = torch.full((len(contexts),), INDEX["start"], device=logits.device, dtype=torch.long)
    sequences = [[] for _ in lengths]
    flags = [None]*len(lengths)
    changed = [0]*len(lengths)
    for step in range(limit):
        if step == 1:
            decoder = SingleToken(model, cache, tokens[:, None], positions, mask, limit)
            del cache
            decoder.capture(return_logits=True)
        if step:
            if step % 64 == 0:
                pause_if_hot()
            logits = decoder.next()
        table = grammar.index_select(0, states)
        raw = logits.argmax(-1)
        tokens = logits.masked_fill(table < 0, -torch.inf).argmax(-1)
        states = table.gather(1, tokens[:, None]).flatten().long()
        if step:
            decoder.token.copy_(tokens[:, None])
        for i, (token, previous) in enumerate(torch.stack((tokens, raw), dim=1).tolist()):
            if flags[i]:
                continue
            changed[i] += int(token != previous)
            if token == 2:
                flags[i] = "end"
                continue
            ids = sequences[i]
            ids.append(token)
            if len(ids) >= 160 and len(ids)%32 == 0 and any(ids[-p*8:] == ids[-p:]*8 for p in range(1, 25)):
                flags[i] = "loop"
            elif step+1 == limit:
                flags[i] = "limit"
        if all(flags):
            break
    return [dict(raw=model.tok.decode(ids, skip_special_tokens=True).strip(), tokens=len(ids),
                 prefix=lengths[i], stopped=flags[i], limit=limit, changes=changed[i],
                 backend="electrical_syntax_greedy") for i, ids in enumerate(sequences)]
