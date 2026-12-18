"""Single-page visual sparsity for the native PaddleOCR-VL encoder.

Selection uses image pixels only. The original page grid defines both rotary
positions and DFHP geometry, including when the language prefix is compressed.
"""
from functools import lru_cache

import numpy as np
import torch
from torch.nn import functional as F
from transformers.vision_utils import get_vision_bilinear_indices_and_weights, get_vision_position_ids


def select_patches(image, mode):
    """Prepare compact integer indices on the CPU, outside the CUDA critical path."""
    h, w = image.height // 14, image.width // 14
    pixels = np.asarray(image, dtype=np.uint8).reshape(h, 14, w, 14, 3)
    pixels = pixels.transpose(0, 2, 1, 3, 4).reshape(h, w, -1)
    # Compare sample variance to 3**2 without forming a floating-point copy of the page.
    n = pixels.shape[-1]
    total = pixels.sum(-1, dtype=np.int64)
    squares = np.einsum("ijk,ijk->ij", pixels, pixels, dtype=np.int64)
    active = n*squares - total*total > 9*n*(n-1)
    if mode == "halo":
        active = F.max_pool2d(torch.from_numpy(active).float()[None, None], 3, 1, 1)[0, 0].numpy() > 0
    elif mode != "sparse":
        raise ValueError("unknown sparse selection mode")
    # Keep sparse background samples for the residual grid. A nearly blank,
    # nearly dense or constant image falls back to the unpruned encoder.
    merged = active.reshape(h//2, 2, w//2, 2).any(axis=(1, 3))
    keep = active.copy()
    keep[::8, ::8] = True
    if merged.sum() < 16 or keep.sum() >= .8*h*w or not (keep & ~active).any():
        return None
    return tuple(torch.from_numpy(np.flatnonzero(mask)) for mask in
                 (keep, ~active[keep], merged))


@lru_cache(maxsize=32)
@torch.inference_mode(False)
@torch.no_grad()
def grid_positions(h, w, side, device):
    # Cache only indices and interpolation coefficients, never learned features.
    grid = torch.tensor([[1, h, w]], device=device)
    indices, weights = get_vision_bilinear_indices_and_weights(
        grid, num_grid_per_side=side, spatial_merge_size=1)
    return indices, weights, get_vision_position_ids(grid, 1)


def _vision_input(vision, pixels, h, w, selection, fast_patch):
    device = pixels.device
    emb, encoder = vision.embeddings, vision.encoder
    indices, weights, positions = grid_positions(h, w, emb.num_grid_per_side, device)
    # Keep the original Conv2d and its autocast semantics. The FP32 identity of
    # a flattened linear layer did not guarantee identical BF16 pin matching.
    patches = pixels[0]
    layout = None
    if selection:
        keep, background, visual_idx = (t.to(device, non_blocking=True) for t in selection)
        layout = (keep, background, visual_idx)
        patches = patches.index_select(0, keep)
        indices = indices.index_select(1, keep)
        weights = weights.index_select(1, keep)
        positions = positions.index_select(0, keep)
    hidden = patch_projection(emb.patch_embedding, patches, fast_patch)
    pos = emb.position_embedding(indices)
    hidden = hidden + (pos * weights.unsqueeze(-1)).sum(0).to(hidden.dtype)
    rotary = encoder.rotary_pos_emb(positions).repeat(1, 2)
    return hidden, rotary, layout


def _vision_layers(vision, hidden, rotary, lengths):
    rope = (rotary.cos(), rotary.sin())
    # SDPA splits Q/K/V at each page boundary. Keep the lengths on the host
    # so .tolist() does not synchronize the GPU at every layer.
    lengths = torch.tensor(lengths, dtype=torch.int32, device="cpu")
    for layer in vision.encoder.layers:
        hidden = layer(hidden, cu_seqlens=lengths, position_embeddings=rope)
    return vision.post_layernorm(hidden)


def _project_page(projector, hidden, h, w, layout):
    if layout is None:
        grid_size = torch.tensor([[1,h,w]], device="cpu")
        return hidden, projector(hidden, grid_size), None
    keep, background, visual_idx = layout
    blank = hidden.index_select(0, background).mean(0, keepdim=True)
    grid = blank.expand(h*w, -1).index_copy(0, keep, hidden)
    # Normalize only cells consumed by the projector. Each cell preserves the
    # original top-left, top-right, bottom-left, bottom-right order.
    cells = grid.view(h//2, 2, w//2, 2, -1).transpose(1, 2).reshape(h*w//4, 4, -1)
    cell_features = projector.pre_norm(cells.index_select(0, visual_idx)).flatten(1)
    visual = projector.linear_2(projector.act(projector.linear_1(cell_features)))
    return grid, visual, visual_idx


def sparse_encode(outer, pixels, h, w, selection, fast_patch=False):
    vision = outer.visual.vision_model
    hidden, rotary, layout = _vision_input(vision, pixels, h, w, selection, fast_patch)
    hidden = _vision_layers(vision, hidden, rotary, [0, len(hidden)])
    return _project_page(outer.projector, hidden, h, w, layout)


def encode_small_pages(outer, pages):
    """Share linear layers for independent pages, retaining each page's 2D RoPE."""
    vision = outer.visual.vision_model
    parts = [_vision_input(vision, *page, fast_patch=False) for page in pages]
    patches, rotary, layouts = zip(*parts, strict=True)
    sizes = [len(x) for x in patches]
    lengths = [0]
    for count in sizes:
        lengths.append(lengths[-1]+count)
    states = _vision_layers(vision, torch.cat(patches), torch.cat(rotary), lengths)
    results = []
    for page, hidden, layout in zip(pages, states.split(sizes), layouts, strict=True):
        _, h, w, _ = page
        grid, visual, idx = _project_page(outer.projector, hidden, h, w, layout)
        results.append((grid, visual, h, w, idx))
    return results


class _StreamedCE(torch.autograd.Function):
    """Compute first derivatives per chunk, avoiding a second vocabulary projection.

    Keep the same torch loss kernel and low-precision projection as the normal
    path. Accumulate the weight gradient in FP32, including across chunks.
    """

    @staticmethod
    def forward(ctx, hidden, labels, weight, chunk):
        dtype = hidden.dtype
        if torch.is_autocast_enabled(hidden.device.type):
            dtype = torch.get_autocast_dtype(hidden.device.type)
        x, w = hidden.to(dtype), weight.to(dtype)
        dx = torch.empty_like(x)
        # A 103424 x 1024 FP32 head gradient costs 404 MiB for each packed
        # answer. For one chunk, keep its much smaller factors until backward.
        ctx.deferred = len(labels) <= min(chunk,192)
        if not ctx.deferred:
            dw = torch.zeros_like(weight)
        total = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, len(labels), chunk):
            section = slice(start, start + chunk)
            logits = F.linear(x[section], w)
            with torch.enable_grad():
                logits.requires_grad_(True)
                loss = F.cross_entropy(logits.float(), labels[section], reduction="sum") / len(labels)
                delta, = torch.autograd.grad(loss, logits)
            total.add_(loss.detach())
            del loss, logits
            dx[section] = delta @ w
            if not ctx.deferred:
                dw.add_(delta.T @ x[section])
        if ctx.deferred:
            ctx.save_for_backward(dx, delta, x)
        else:
            ctx.save_for_backward(dx, dw)
        ctx.input_dtype = hidden.dtype
        return total

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, scale):
        if ctx.deferred:
            dx, delta, x = ctx.saved_tensors
            dw = (delta.T @ x).float()
        else:
            dx, dw = ctx.saved_tensors
        return (dx.float()*scale).to(ctx.input_dtype), None, dw*scale, None


def streamed_ce(hidden, labels, head, chunk):
    if head.bias is not None or head.weight.dtype != torch.float32:
        raise ValueError("streamed CE requires the bias-free FP32 training head")
    if chunk < 1 or not len(labels) or len(hidden) != len(labels):
        raise ValueError("invalid streamed CE shape or chunk")
    return _StreamedCE.apply(hidden, labels, head.weight, chunk)


class _PatchProjection(torch.autograd.Function):
    """Keep native autocast Conv2d forward. One 14x14 kernel covers each entire patch."""

    @staticmethod
    def forward(ctx, pixels, weight, bias):
        out = F.conv2d(pixels, weight, bias, stride=14)
        ctx.save_for_backward(pixels.flatten(1).to(out.dtype))
        ctx.weight_shape = weight.shape
        ctx.weight_dtype = weight.dtype
        ctx.has_bias = bias is not None
        return out.flatten(1)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        pixels, = ctx.saved_tensors
        grad_weight = (grad.T @ pixels).reshape(ctx.weight_shape)
        grad_bias = grad.float().sum(0).to(grad.dtype) if ctx.has_bias else None
        return None, grad_weight.to(ctx.weight_dtype), grad_bias


def patch_projection(layer, pixels, fast):
    if (fast and not pixels.requires_grad and layer.groups == 1
            and layer.kernel_size == layer.stride == (14, 14)
            and layer.padding in ((0, 0), "valid") and layer.dilation == (1, 1)
            and pixels.shape[-2:] == (14, 14)):
        return _PatchProjection.apply(pixels, layer.weight, layer.bias)
    return layer(pixels).flatten(1)
