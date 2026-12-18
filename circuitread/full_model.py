"""CircuitRead full-parameter path. The original CircuitRead remains the adapter baseline."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForImageTextToText, AutoTokenizer

from dfhp import Resampler, Topology, target_maps
from model import CircuitRead, sized
from sparse1280 import encode_small_pages, select_patches, sparse_encode

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "models/PaddleOCR-VL-1.8"
CONTEXT = {"P0": 4096, "P1": 4096, "P2": 6144, "S1": 8192, "S2": 8192}
GROUPS = ("vision", "projector", "decoder", "dfhp", "fusion", "pair")
RATES = {
    "P0": (0, 0, 0, 3e-4, 0, 0),
    "P1": (0, 1e-5, 5e-6, 3e-5, 1e-4, 1e-4),
    "P2": (2e-6, 1e-5, 1e-5, 3e-5, 5e-5, 5e-5),
    "S1": (5e-7, 3e-6, 3e-6, 1e-5, 1e-5, 1e-5),
}
RATES["S2"] = RATES["S1"]  # verified rejection-sampling SFT


def answer_loss(hidden, labels, head, chunk=128):
    """Recompute just the head in backward. Preserve gradients for both inputs and weights."""
    def part(x, y):
        return F.cross_entropy(head(x).float(), y, reduction="sum")

    if not len(labels) or len(hidden) != len(labels):
        raise ValueError("one hidden state per supervised token required")
    if len(labels) <= chunk:
        return part(hidden, labels) / len(labels)
    losses = [checkpoint(part, x, y, use_reentrant=False)
              for x, y in zip(hidden.split(chunk), labels.split(chunk))]
    return torch.stack(losses).sum() / len(labels)


class GatedFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(1024, 512, bias=False)
        self.k = nn.Linear(1024, 512, bias=False)
        self.v = nn.Linear(1024, 512, bias=False)
        self.out = nn.Linear(512, 1024, bias=False)
        self.alpha = nn.Parameter(torch.tensor(.01))

    def forward(self, visual, topology):
        # A small learned gate can underflow the query/key gradient on T4.
        # Compute the complete residual, including its scaling, in FP32.
        if self.training and getattr(self, "fp32_residual", False):
            with torch.autocast(visual.device.type, enabled=False):
                return self._fuse(visual.float(),topology.float()).to(visual.dtype)
        return self._fuse(visual,topology)

    def _fuse(self, visual, topology):
        def heads(x):
            return x.reshape(1, -1, 8, 64).transpose(1, 2)
        context = F.scaled_dot_product_attention(
            heads(self.q(visual)), heads(self.k(topology)), heads(self.v(topology)))
        delta = self.out(context.transpose(1, 2).reshape(-1, 512))
        return visual + self.alpha * delta


class PairHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.pin = nn.Sequential(nn.Linear(768, 256), nn.LayerNorm(256), nn.SiLU())
        self.score = nn.Sequential(nn.Linear(512, 256), nn.SiLU(), nn.Linear(256, 1))

    def features(self, graph):
        nodes = graph["nodes"]
        pins = nodes[graph["kind"] == 0]
        labels = graph["kind"] == 5
        # Label attachment proposals come from DFHP, never the gold net names.
        context = F.scaled_dot_product_attention(
            pins[None], nodes[labels][None], nodes[labels][None])[0]
        patches = graph["patch_features"][graph["kind"] == 0]
        return self.pin(torch.cat((pins, context, patches), dim=-1))

    def forward(self, left, right):
        return self.score(torch.cat(((left-right).abs(), left*right), dim=-1)).flatten()

    def objective(self, graph, refs):
        points = graph["p"][graph["kind"] == 0].detach()
        zero = graph["nodes"].sum() * 0
        if not refs:
            return zero, 0, 0
        truth = points.new_tensor(refs)
        dist = torch.cdist(points.float(), truth[:, :2].float())
        nearest, idx = dist.min(1)
        unique = dist.argmin(0)[idx] == torch.arange(len(points), device=points.device)
        matched = ((nearest < 1) & unique).nonzero().flatten()
        if len(matched) < 2:
            return zero, len(matched), 0
        ids = truth[idx[matched], 2]
        u = self.features(graph)[matched]
        # Bound activation memory for dense sheets. All unordered matches contribute.
        i, j = torch.triu_indices(len(u), len(u), 1, device=u.device)
        def block(features, a, b):
            scores = self(features[a], features[b]).float()
            return F.binary_cross_entropy_with_logits(scores, (ids[a] == ids[b]).float(), reduction="sum")
        losses = [checkpoint(block, u, a, b, use_reentrant=False)
                  for a, b in zip(i.split(2048), j.split(2048))]
        return torch.stack(losses).sum() / len(i), len(matched), len(i)


class FullCircuitRead(CircuitRead):
    """Reuse the pilot prompt, M-RoPE positions and generation, without its adapters."""
    def __init__(self, path=BASE, variant="C", pin_cap=512, pair_weight=.10, recompute=False, fine_geometry=None):
        nn.Module.__init__(self)
        if variant not in ("A", "B", "C") or not 1 <= pin_cap <= 512 or pair_weight < 0:
            raise ValueError("invalid ablation")
        self.spec = dict(variant=variant, pin_cap=pin_cap, pair_weight=pair_weight)
        self.variant = variant
        self.answer_chunk = 128
        self.vision_mode = "dense"
        self.fast_ce = False
        self.fast_patch = False
        self.cache_layout = False
        self.decoder_keep_tokens = 0
        self.recompute = recompute
        self.selective_recompute = False
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.base, info = AutoModelForImageTextToText.from_pretrained(
            path, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa",
            output_loading_info=True)
        if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "unexpected_keys")):
            raise RuntimeError(str(info)[:500])
        if recompute:
            self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if variant != "A":
            self.topology = Topology()
            self.resampler = Resampler()
            self.pair = PairHead()
        if variant == "C":
            self.fusion = GatedFusion()
        self.context = CONTEXT["P2"]
        if fine_geometry is not None:
            self.enable_fine(fine_geometry)

    def enable_fine(self, specification):
        from fine_geometry import FineGeometry, validate_schema
        validate_schema(specification)
        if self.variant != "C" or hasattr(self.topology,"fine"):
            raise ValueError("Invalid fine geometry initialization")
        self.topology.fine = FineGeometry(pointer=specification.get("pointer",False))
        self.spec["fine_geometry"] = specification

    def configure(self, stage):
        if self.variant == "A" and stage == "P0":
            raise ValueError("A has no geometry branch, start at P1")
        self.context = CONTEXT[stage]
        self.stage = stage
        self.train()
        modules = [(self.base.model.visual,), (self.base.model.projector,),
                   (self.lm, self.base.lm_head),
                   (self.topology,) if self.variant != "A" else (),
                   tuple(getattr(self, key) for key in ("resampler", "fusion") if hasattr(self, key)),
                   (self.pair,) if self.variant != "A" and self.spec["pair_weight"] else ()]
        self.requires_grad_(False)
        groups = []
        for name, rate, parts in zip(GROUPS, RATES[stage], modules):
            buckets = {True: [], False: []}
            for module in parts:
                module.train(bool(rate)).requires_grad_(bool(rate))
                if rate:
                    for p in module.parameters():
                        buckets[p.ndim >= 2].append(p)
            for decay, params in buckets.items():
                if params:
                    groups.append(dict(name=name, params=params, lr=rate, peak=rate,
                                       weight_decay=.01 if decay else 0.))
        return groups

    def _pixels(self, im):
        device = next(self.parameters()).device
        h, w = im.height // 14, im.width // 14
        x = torch.from_numpy(np.array(im, dtype=np.uint8, copy=True)).to(device)
        pixels = (x.float() * (2 / 255.) - 1).view(h, 14, w, 14, 3)
        pixels = pixels.permute(0, 2, 4, 1, 3).reshape(1, -1, 3, 14, 14)
        return pixels, h, w

    def _vision_checkpoints(self, kept):
        if self.selective_recompute and self.training and self.recompute:
            layers = self.base.model.visual.vision_model.encoder.layers
            # Bound uncheckpointed activations on a 24 GB card. Long or dense
            # views retain the conservative full recomputation path.
            save = 0 if kept >= 3200 else min(len(layers), 45000 // kept)
            for i, layer in enumerate(layers):
                layer.gradient_checkpointing = i < len(layers)-save

    def _encode_page(self, im, need_project, selection):
        if selection is None and self.vision_mode != "dense" and need_project:
            selection = select_patches(im, self.vision_mode)
        if selection is False:
            selection = None
        pixels, h, w = self._pixels(im)
        outer = self.base.model
        self._vision_checkpoints(h*w if selection is None else len(selection[0]))
        if selection is not None:
            patches, visual, indices = sparse_encode(outer, pixels, h, w, selection, self.fast_patch)
            return patches, visual, h, w, indices
        device = pixels.device
        grid = torch.tensor([[1, h, w]], device=device)
        layout = {}
        if self.cache_layout:
            # The dense page is one contiguous image. SDPA calls tolist() three
            # times per layer, so supply split boundaries directly on the host.
            from sparse1280 import grid_positions
            emb = outer.visual.vision_model.embeddings
            indices, weights, positions = grid_positions(h, w, emb.num_grid_per_side, device)
            layout = dict(cu_seqlens=torch.tensor([0,h*w], dtype=torch.int32, device="cpu"),
                          position_ids=positions, bilinear_indices=indices, bilinear_weights=weights)
        patches = outer.visual(pixel_values=pixels, grid_thw=grid, **layout).last_hidden_state.reshape(h*w, 1152)
        return patches, outer.projector(patches, grid) if need_project else None, h, w, None

    def encode(self, im, need_project=True):
        return self._encode_page(im, need_project, None)[:4]

    def streams(self, image, obj=None, selection=None, prepared_targets=None):
        local = self.training and self.stage == "P0"
        encoded = self._encode_page(image, not local, selection)
        return self._topology(encoded, obj, prepared_targets, local)

    def _topology(self, encoded, obj, prepared_targets, local):
        patches, visual, h, w, indices = encoded
        graph, topo = {}, None
        if self.variant != "A":
            if prepared_targets is not None:
                target = tuple(torch.from_numpy(x) for x in prepared_targets)
            else:
                target = target_maps(obj, h, w) if obj else None
            if obj and obj.get("crop"):
                # Out-of-frame bridges cannot supervise local membership.
                target = (*target[:4], target[4][:0], target[5])
            graph = self.topology(patches, h, w, target, not local, pin_cap=self.spec["pin_cap"])
            if not local:
                topo = self.resampler(graph["states"])
        inputs = dict(visual=visual, topo=topo, h=h, w=w)
        if indices is not None:
            inputs["visual_idx"] = indices
        return inputs, graph

    def prefix(self, prompt, visual, topo, h, w, answer=None, disable_gate=False, visual_idx=None):
        # Recompute the residual after any swap or mask, using the same T on both paths.
        if self.variant == "C" and not disable_gate:
            visual = self.fusion(visual, topo)
        return super().prefix(prompt, visual, topo, h, w, answer, visual_idx)

    @torch.inference_mode()
    def view(self, im, budget=1280):
        return self.streams(sized(im, budget))

    def _features(self, item, encoded=None):
        if encoded is None:
            inputs, graph = self.streams(item["image"], item.get("objects"), item.get("selection"),
                                         item.get("prepared_targets"))
        else:
            inputs, graph = self._topology(encoded, item.get("objects"), item.get("prepared_targets"), False)
        metrics = {k: graph[k].detach() for k in ("geo", "hyp", "edge") if k in graph}
        if self.stage == "P0":
            metrics.update(tokens=0, positions=inputs["h"]*inputs["w"]//4)
            return None, graph["loss"], metrics
        metrics.update(visual=len(inputs["visual"]), total_visual=inputs["h"]*inputs["w"]//4)
        auxiliary = .35 * graph.get("loss", 0.)
        if self.variant != "A" and self.spec["pair_weight"]:
            pair, matches, count = self.pair.objective(graph, item.get("refs"))
            auxiliary = auxiliary + self.spec["pair_weight"] * pair
            metrics.update(pair=pair.detach(), matches=matches, pairs=count)
        return inputs, auxiliary, metrics

    def _example(self, item, encoded=None):
        inputs, auxiliary, metrics = self._features(item, encoded)
        if inputs is None:
            return None, auxiliary, metrics
        return self.prefix(item["prompt"], **inputs, answer=item["answer"]), auxiliary, metrics

    def _answer_loss(self, hidden, labels):
        if self.fast_ce:
            from sparse1280 import streamed_ce
            return streamed_ce(hidden, labels, self.base.lm_head, self.answer_chunk)
        return answer_loss(hidden, labels, self.base.lm_head, self.answer_chunk)

    def _decoder_checkpoints(self, length):
        if not (self.decoder_keep_tokens and self.training and self.recompute):
            return
        layers = self.lm.layers
        keep = min(len(layers), self.decoder_keep_tokens // length)
        for i, layer in enumerate(layers):
            layer.gradient_checkpointing = i < len(layers)-keep

    def backward_view(self, items, scale):
        """One graph per view, independent causal answer contexts, one vision VJP.

        Backpropagate each language loss immediately to bound memory. The
        temporary leaves only span this group. Their accumulated gradients are
        fed back into the original graph before the next view or optimizer step.
        """
        inputs, auxiliary, metrics = self._features(items[0])
        if self.variant == "C":
            inputs["visual"] = self.fusion(inputs["visual"], inputs["topo"])
        proxies = dict(inputs)
        outputs = []
        leaves = []
        for name in ("visual", "topo"):
            value = inputs[name]
            if value is not None and value.requires_grad:
                outputs.append(value)
                proxies[name] = value.detach().requires_grad_(True)
                leaves.append(proxies[name])
        results = []
        for item in items:
            x, pos, labels = self.prefix(item["prompt"], **proxies, answer=item["answer"], disable_gate=True)
            self._decoder_checkpoints(x.size(1))
            hidden = self.lm(inputs_embeds=x, position_ids=pos, use_cache=False).last_hidden_state
            ce = self._answer_loss(hidden[0, -len(labels):], labels)
            (ce * scale).backward()
            row = dict(metrics, ce=ce.detach(), tokens=len(labels), positions=x.shape[1]+1)
            results.append(((ce + auxiliary).detach(), row))
            del ce, hidden, x
        gradients = [leaf.grad for leaf in leaves]
        if any(g is None for g in gradients):
            raise RuntimeError("missing shared visual gradient")
        if torch.is_tensor(auxiliary) and auxiliary.requires_grad:
            outputs.append(auxiliary)
            gradients.append(torch.full_like(auxiliary, scale*len(items)))
        torch.autograd.backward(outputs, gradients)
        return results

    def forward(self, items, *, pack_views=False):
        single = isinstance(items, dict)
        if pack_views:
            if single or not 2<=len(items)<=4 or self.stage!="P2" or self.fast_patch:
                raise ValueError("expected two to four independent P2 views with native patch gradients")
            pages = [(*self._pixels(item["image"]), item["selection"]) for item in items]
            self._vision_checkpoints(sum(len(s[0]) if s else h*w for _, h, w, s in pages))
            encoded = encode_small_pages(self.base.model, pages)
            examples = [self._example(item, page) for item, page in zip(items,encoded,strict=True)]
        else:
            examples = [self._example(item) for item in ([items] if single else items)]
        if self.stage == "P0":
            results = [(loss, metrics) for _, loss, metrics in examples]
            return results[0] if single else results

        # Each image keeps its original aspect ratio and independent 3D positions.
        # Right padding is excluded from both attention and the per-answer mean.
        maximum = max(x.size(1) for (x, _, _), _, _ in examples)
        inputs, positions, lengths = [], [], []
        for (x, pos, _), _, _ in examples:
            length = x.size(1)
            lengths.append(length)
            inputs.append(F.pad(x, (0, 0, 0, maximum-length)))
            positions.append(F.pad(pos, (0, maximum-length)))
        mask = None
        if min(lengths) != maximum:
            device = inputs[0].device
            mask = torch.arange(maximum, device=device)[None] < torch.tensor(lengths, device=device)[:, None]
        self._decoder_checkpoints(maximum*len(inputs))
        hidden = self.lm(inputs_embeds=torch.cat(inputs, 0), position_ids=torch.cat(positions, 1),
                         attention_mask=mask, use_cache=False).last_hidden_state
        results = []
        for i, ((_, _, labels), auxiliary, metrics) in enumerate(examples):
            end = lengths[i]
            ce = self._answer_loss(hidden[i, end-len(labels):end], labels)
            metrics.update(ce=ce.detach(), tokens=len(labels), positions=end+1)
            results.append((ce+auxiliary, metrics))
        return results[0] if single else results
