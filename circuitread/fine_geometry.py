"""Trainable 4x DFHP maps and a symmetric local connectivity residual.

Inputs at inference are the same raster as the visual encoder, learned DFHP
fields, and query pins. No mask, wire location or component template is given.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dfhp import target_maps


SCALE = 4
FINE_NAME = "dfhp4"
FINE_RATE = 8.e-4


EXTRA_AXES = 4
SAMPLES = 385


def horizontal_candidates(wire,start,end):
    """Propose a middle row from learned support on all three legs of a path."""
    h,w = wire.shape
    scale = wire.new_tensor([w,h])
    a,b = [(point*scale).long().clamp_min(0) for point in (start,end)]
    xa,ya = a[:,0].clamp_max(w-1),a[:,1].clamp_max(h-1)
    xb,yb = b[:,0].clamp_max(w-1),b[:,1].clamp_max(h-1)
    lo,hi = torch.minimum(xa,xb),torch.maximum(xa,xb)
    horizontal = F.pad(wire.cumsum(1),(1,0))
    support = (horizontal[:,hi+1]-horizontal[:,lo]).T
    vertical = wire.cumsum(0)
    rows = torch.arange(h,device=wire.device)
    length = (hi-lo+1)[:,None]
    for x,y in ((xa,ya),(xb,yb)):
        support = support + (vertical[:,x].T-vertical[y,x][:,None]).abs()
        length = length + (rows-y[:,None]).abs()
    score = support / length
    peaks = F.max_pool1d(score[:,None],5,stride=1,padding=2)[:,0]
    # Only candidate selection is discrete. The resulting learned path scores
    # receive gradients through every sampled heatmap value.
    ranked = torch.where(score>=peaks,score,score-2)
    indices = ranked.topk(EXTRA_AXES,dim=1).indices
    return (indices.float()+.5)/h


@torch.no_grad()
def path_samples(wire,points):
    """Sample the chord, both single bends, and two-bend proposals along either axis."""
    start,end = points.unbind(1)
    reverse = (start[:,0]>end[:,0]) | ((start[:,0]==end[:,0]) & (start[:,1]>end[:,1]))
    a,b = torch.where(reverse[:,None],end,start),torch.where(reverse[:,None],start,end)
    rows = horizontal_candidates(wire,a,b)
    cols = horizontal_candidates(wire.T,a.flip(-1),b.flip(-1))
    base = torch.stack(((a+b)/2,torch.stack((a[:,0],b[:,1]),1),torch.stack((b[:,0],a[:,1]),1)),1)
    def turns(p):
        x,y = p[:,0:1].expand_as(rows),p[:,1:2].expand_as(cols)
        return torch.cat((base,torch.stack((x,rows),-1),torch.stack((cols,y),-1)),1)
    first,last = turns(a),turns(b)
    nodes = torch.stack((a[:,None].expand_as(first),first,last,b[:,None].expand_as(last)),2)
    lines = nodes[:,:,1:]-nodes[:,:,:-1]
    lengths = lines.norm(dim=-1)
    distance = lengths.sum(-1,keepdim=True)*torch.linspace(0,1,SAMPLES,device=points.device)
    path = a[:,None,None,:]
    for i in range(3):
        span = lengths[:,:,i:i+1]
        fraction = (distance/span.clamp_min(1.e-6)).clamp(0,1)
        path = path + fraction[...,None]*lines[:,:,i:i+1,:]
        distance = distance-span
    return path


class SpatialBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.layers = nn.Sequential(
            nn.GroupNorm(4,32),nn.SiLU(),
            nn.Conv2d(32,32,3,padding=dilation,dilation=dilation,groups=4,bias=False),
            nn.GroupNorm(4,32),nn.SiLU(),nn.Conv2d(32,32,1,bias=False))

    def forward(self,x):
        return x+self.layers(x)


class FineGeometry(nn.Module):
    """Fuse pixel-shuffled DFHP features and fine-grained raster evidence."""
    def __init__(self, pointer=False):
        super().__init__()
        self.project = nn.Sequential(nn.Conv2d(262,8*SCALE*SCALE,1),nn.PixelShuffle(SCALE))
        self.channels = 3 if pointer else 1
        self.spatial = nn.Sequential(
            nn.Conv2d(14+16*self.channels,32,3,padding=1,bias=False),
            SpatialBlock(1),SpatialBlock(2),SpatialBlock(4),SpatialBlock(1),
            nn.GroupNorm(4,32),nn.SiLU())
        self.heat = nn.Conv2d(32,7,1)
        nn.init.constant_(self.heat.bias,-3.)
        # Evaluate each candidate polyline in both directions. Learn local
        # discontinuity features from the score profiles along each.
        self.profile = nn.Sequential(
            nn.Conv1d(7,24,5,padding=2),nn.SiLU(),
            nn.Conv1d(24,24,5,padding=2),nn.SiLU())
        self.relation = nn.Sequential(nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
        if pointer:
            from spatial_pointer import SpatialPointer
            self.pointer = SpatialPointer()

    def forward(self, image, features, probabilities):
        h,w = features.shape[:2]
        raster_image = image.convert("RGB" if self.channels==3 else "L")
        array = np.array(raster_image,dtype=np.uint8,copy=True)
        values = torch.from_numpy(array).to(features.device,non_blocking=True)
        values = values.reshape(image.height,image.width,self.channels).permute(2,0,1).float()
        raster = F.interpolate(1.-values[None]/255.,(h*SCALE*4,w*SCALE*4),
                               mode="bilinear",align_corners=False)
        pixels = F.pixel_unshuffle(raster,4)
        coarse = torch.cat((features.permute(2,0,1),probabilities),0)
        detail = self.project(coarse[None])
        maps = F.interpolate(probabilities[None],scale_factor=SCALE,mode="bilinear",align_corners=False)
        evidence = self.spatial(torch.cat((pixels,detail,maps),1))
        return self.heat(evidence)[0].float()

    def relations(self, logits, pairs):
        """Sample in raster coordinates. Pool identically for A→B and B→A."""
        points = logits.new_tensor(pairs).reshape(-1,2,2)/1000.
        path = path_samples(logits[4].detach().float().sigmoid(),points)
        routes = path.size(1)
        grid = 2*path.flatten(0,1)[None]-1
        # Preserve sharp evidence of short gaps along long segments.
        fields = torch.cat((logits[:6].sigmoid(),logits[4:5].clamp(-8,8)/4),0)
        along = F.grid_sample(fields[None],grid,padding_mode="border",align_corners=False)
        sample = along[0].transpose(0,1)
        both = self.profile(torch.cat((sample,sample.flip(-1)),0))
        pooled = torch.cat((both.mean(-1),both.amax(-1)),-1)
        path_scores = self.relation(pooled).reshape(2,-1,routes).float().mean(0)
        return torch.logsumexp(path_scores,1)-math.log(routes)


def schema(pointer=False):
    with torch.device("meta"):
        head = FineGeometry(pointer=pointer)
    spec = dict(name=FINE_NAME,scale=SCALE,rate=FINE_RATE,
                tensors=len(head.state_dict()),parameters=sum(p.numel() for p in head.parameters()))
    if pointer:
        spec.update(pointer=True,routes=3+2*EXTRA_AXES,samples=SAMPLES,channels=head.channels)
    return spec


def validate_schema(value):
    if not isinstance(value,dict) or value!=schema(pointer=value.get("pointer",False)):
        raise ValueError("Unrecognized DFHP refinement architecture")


def verify_extension(previous,current):
    """Permit exactly one append-only DFHP extension, checking every new shape."""
    if not set(previous).issubset(current):
        raise ValueError("Missing predecessor weights")
    with torch.device("meta"):
        pointer = any(key.startswith("topology.fine.pointer.") for key in current)
        reference = FineGeometry(pointer=pointer).state_dict()
    additions = {"topology.fine."+key:value.shape for key,value in reference.items()}
    if (current.keys()-previous.keys()!=additions.keys()
            or any(current[key].shape!=shape or current[key].dtype!=torch.bfloat16
                   for key,shape in additions.items())):
        raise ValueError("Invalid fine head parameters")
    if any(current[k].shape!=v.shape or current[k].dtype!=v.dtype for k,v in previous.items()):
        raise ValueError("Incompatible predecessor parameters")


def erase_center(wire,x,y,native_side):
    h,w=wire.shape
    a,b=int(x*w),int(y*h)
    for j in range(b-1,b+2):
        for i in range(a-1,a+2):
            if abs((j+.5)/h-y)*native_side<4 and abs((i+.5)/w-x)*native_side<4:
                wire[j,i]=0


def target(obj,size,centers,broken,interventions,native_side=1024):
    """Direct supervision at the new resolution, including both sides of each break."""
    h,w = size
    heat, _, _, valid, _, _ = target_maps(obj,h,w)
    center = heat.new_zeros((1,h,w))
    for x,y in centers:
        if 0<=x<1 and 0<=y<1:
            center[0,int(y*h),int(x*w)] = 1
    mask = torch.cat((valid,valid.new_tensor([1.])))
    for x,y in interventions:
        a,b = int(x*w),int(y*h)
        if broken:
            erase_center(heat[4],x,y,native_side)
        else:
            heat[4,b,a]=1
    return torch.cat((heat,center),0),mask


def spatial_loss(logits,truth,valid):
    """Balanced foreground, Dice overlap and additional emphasis on wire recall."""
    truth = truth.to(logits.device,non_blocking=True)
    valid = valid.to(logits.device,non_blocking=True)
    prob = logits.sigmoid()
    count = truth.sum((1,2))
    p = count.clamp_min(1)
    area = logits.shape[1]*logits.shape[2]
    weights = ((area-count)/p).sqrt().clamp(1,96)
    bce = F.binary_cross_entropy_with_logits(logits,truth,pos_weight=weights[:,None,None],reduction="none")
    hard = bce.flatten(1).topk(384,dim=1).values.mean(1)
    dice = 1.-(2*(truth*prob).sum((1,2))+1.)/(count+prob.sum((1,2))+1.)
    # Scale the positive and negative portions independently. Empty views
    # retain background supervision but cannot dominate the positive batches.
    pos = (F.softplus(-logits)*truth).sum((1,2))/p
    neg = (F.softplus(logits)*(1-truth)).sum((1,2))/(area-count).clamp_min(1)
    each = bce.mean((1,2))+.1*hard/weights+.2*pos+neg+dice*(count>0)
    importance = valid*valid.new_tensor([1.5,1.,1.,1.,3.,1.5,1.5])
    return (each*importance).sum()/importance.sum().clamp_min(1)


def field_sample(logits,positions):
    locations = logits.new_tensor(positions).view(1,-1,1,2)
    p = F.grid_sample(logits[None,4:5].sigmoid(),2*locations-1,align_corners=False)
    return torch.logit(p.flatten().clamp(1.e-6,1.-1.e-6))

