"""DFHP geometry, physical (pre-label) graph, hyperedge objective and topology queries."""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

MAPS=('pin','endpoint','junction','crossing','wire','attachment')

class Union:
    def __init__(self):self.p={}
    def find(self,x):
        p=self.p
        p.setdefault(x,x)
        while p[x]!=x:
            p[x]=p[p[x]]
            x=p[x]
        return x
    def join(self,x,y):
        a,b=self.find(x),self.find(y)
        if a!=b:self.p[b]=a

def target_maps(obj,h,w):
    """Coordinates for a view measured in patches. No extrapolated border pins.
    Local connectivity uses the wire geometry before symbolic label merging.
    """
    m=np.zeros((6,h,w),np.float32)
    valid=np.ones(6,np.float32)
    off=np.zeros((6,2,h,w),np.float32)
    mask=np.zeros_like(m)
    count=np.zeros_like(m)
    scale=np.array((w,h),np.float32)
    def point(k,x,y):
        x,y=x*w,y*h
        if not (0<=x<w and 0<=y<h):return
        j,i=int(x),int(y)
        m[k,i,j]=1
        count[k,i,j]+=1
        off[k,:,i,j]=(x-j-.5,y-i-.5)
        mask[k,i,j]=int(count[k,i,j]==1)
    def key(x,y):return (round(x,6),round(y,6))
    u=Union()
    segs=[]
    hseg=[];vseg=[]
    endpoints=set()
    for net,x,y,a,b in obj['w']:
        start,end=key(x,y),key(a,b)
        u.join(start,end)
        endpoints.update((start,end))
        segs.append([x*w,y*h,a*w,b*h])
        if abs(y-b)<1e-6:hseg.append((min(x,a),max(x,a),y,net))
        if abs(x-a)<1e-6:vseg.append((min(y,b),max(y,b),x,net))
        n=2+int(max(abs(x-a)*w,abs(y-b)*h)*4)
        xx=np.linspace(x*w,a*w,n);yy=np.linspace(y*h,b*h,n)
        ok=(xx>=0)&(xx<w)&(yy>=0)&(yy<h)
        m[4,yy[ok].astype(int),xx[ok].astype(int)]=1
    for x,y in endpoints:point(1,x,y)
    for net,x,y in obj['j']:
        point(2,x,y)
        for n,x1,y1,x2,y2 in obj['w']:
            if n==net and min(x1,x2)-1e-7<=x<=max(x1,x2)+1e-7 and min(y1,y2)-1e-7<=y<=max(y1,y2)+1e-7:
                u.join(key(x,y),key(x1,y1))
    if obj.get('native'):
        # Native root sheets have no reliable explicit dot, crossing or label-anchor labels.
        valid[[2,3,5]]=0
    else:
        for l,r,y,n in hseg:
            for t,b,x,other in vseg:
                if l<x<r and t<y<b and n!=other:point(3,x,y)
        for x,y in obj.get('anchors',[]):point(5,x,y)
        if not obj.get('anchors'):valid[5]=0
    pins=[];group={}
    for x,y in obj['pins']:
        point(0,x,y)
        if not (0<=x<1 and 0<=y<1):continue
        k=key(x,y)
        if k not in endpoints:continue
        root=u.find(k)
        pins.append([x*w,y*h,group.setdefault(root,len(group))])
    return (torch.from_numpy(m),torch.from_numpy(off),torch.from_numpy(mask),
            torch.from_numpy(valid),torch.tensor(pins,dtype=torch.float32).reshape(-1,3),
            torch.tensor(segs,dtype=torch.float32).reshape(-1,4))

class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.GroupNorm(16,256),nn.Conv2d(256,256,3,padding=1,groups=256),
                               nn.GELU(),nn.Conv2d(256,256,1))
    def forward(self,x):return x+self.net(x)

class Message(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate=nn.Sequential(nn.Linear(512+8,64),nn.SiLU(),nn.Linear(64,1))
        self.msg=nn.Linear(256,256,bias=False)
        self.norm=nn.LayerNorm(256)
    def forward(self,x,near,attr,legal):
        nb=x[near]
        e=torch.cat([x[:,None,:].expand_as(nb),nb,attr],-1)
        g=self.gate(e).sigmoid()*legal[...,None]
        return self.norm(x+(g*self.msg(x)[near]).sum(1))

def candidates(p,kind,wire,strict=False):
    """Local and axial candidates, keeping the two crossing directions separate."""
    h,w=wire.shape
    n=p.shape[0]
    a=p.detach()
    d=a[None,:,:]-a[:,None,:]
    dx,dy=d.abs().unbind(-1)
    dist=d.norm(dim=-1)
    selfpair=dist<.08
    k=min(8,n)
    local=dist.masked_fill(selfpair,1e5).topk(k,largest=False).indices
    choices=[local]
    for j in (0,1):
        for sign in (-1,1):
            hit=(d[...,j]*sign>0)&(d[...,1-j].abs()<.8)
            if strict:
                hit = hit & ~selfpair
            index = dist.masked_fill(~hit,1e5).argmin(dim=-1,keepdim=True)
            if strict:
                # A missing direction must never select node zero.
                index = index.masked_fill(~hit.any(dim=-1, keepdim=True), n)
            choices.append(index)
    near=torch.cat(choices,dim=-1)
    order=near.sort(-1).values
    unique=torch.ones_like(order,dtype=torch.bool)
    unique[:,1:]=order[:,1:]!=order[:,:-1]
    if strict:
        unique &= order < n
        order = order.clamp_max(n - 1)
    near=order
    diff=p[near]-p[:,None,:]
    mag=diff.norm(dim=-1).clamp_min(.01)
    unit=diff/mag[...,None]
    vx,vy=unit.abs().unbind(-1)
    same=(kind[:,None]==3)|(kind[near]==3)
    vertical=(kind[:,None]==6)|(kind[near]==6)
    legal=unique&(mag>.08)&(~same|(vy<.22))&(~vertical|(vx<.22))
    # Clamp the number of bilinear samples per segment to 2..48.
    bins=min(48,max(h,w)+1)
    ns=(mag.detach().ceil().long()+1).clamp(2,bins)
    t=torch.arange(bins,device=p.device)
    alpha=(t/(ns[...,None]-1)).clamp(max=1)
    path=p[:,None,None,:]+diff[:,:,None,:]*alpha[...,None]
    grid=path*path.new_tensor((2/w,2/h))-1
    prob=F.grid_sample(wire.float()[None,None],grid.flatten(0,1)[None].float(),
                       align_corners=False,padding_mode='border')[0,0].view(*path.shape[:-1])
    evidence=(prob*(t<ns[...,None])).sum(-1)/ns
    attr=torch.cat([unit,diff/max(w,h),mag[...,None]/max(w,h),evidence[...,None],
                    vx[...,None],vy[...,None]],-1)
    return near,attr,legal

def membership(z,p,kind,pins):
    if not pins.numel():return z.sum()*0
    # One-to-one nearest matches for local pin contrast. No reference state is a graph input.
    dist=torch.cdist(p.detach(),pins[:,:2]).masked_fill(kind[:,None]!=0,1e5)
    val,idx=dist.min(1)
    ok=(val<1.)&(dist.argmin(0)[idx]==torch.arange(len(idx),device=p.device))
    group=pins[:,2].long()[idx]
    members=ok[:,None]&ok[None,:]
    same=(group[:,None]==group[None,:])&members
    size=same.sum(1).float()
    rest=same&~torch.eye(len(z),device=z.device,dtype=torch.bool)
    z=z.float()
    mean=(rest.float()@z)/(size-1).clamp_min(1)[:,None]
    pos=F.softplus(8*(.65-F.cosine_similarity(z,mean.float())))*(size>1)
    different=(~same)&members
    ds,near=torch.cdist(p.detach(),p.detach()).masked_fill(~different,1e5).topk(min(8,len(z)),largest=False)
    neg=F.softplus(8*(F.cosine_similarity(z[:,None],z[near],dim=-1)-.2))*(ds<1e4)
    neg=neg.sum(1)/(ds<1e4).sum(1).clamp_min(1)
    weight=ok.float()/size.clamp_min(1)
    return ((pos+neg)*weight).sum()/weight.sum().clamp_min(1)

def edge_objective(logit,p,near,legal,segments):
    if not segments.numel():return logit.sum()*0
    # Evidence on the true continuous segment, only when both landmarks match.
    ab=segments.view(-1,2,2)
    a,b=ab.unbind(1)
    d=torch.cdist(p.detach(),ab.flatten(0,1))
    matched=d.amin(1)<.82
    support=d.reshape(len(p),-1,2)<.82
    f,g=support.unbind(-1)
    edge=(f.float()@g.T.float())>0
    truth=(edge|edge.T).gather(1,near)
    valid=legal&matched[:,None]&matched[near]
    # Ambiguous collinear skips are not trained as negatives.
    lim=min(8,len(near))
    pos=truth&valid
    neg=~truth&valid
    loss=F.binary_cross_entropy_with_logits(logit.float(),truth.float(),reduction='none')
    return (loss*pos).sum()/pos.sum().clamp_min(1)+.5*(loss*neg).sum()/neg.sum().clamp_min(1)

def local_groups(logits,near,legal):
    active=(logits.detach().sigmoid()>.60)&legal
    src,col=active.nonzero(as_tuple=True)
    pairs=torch.stack((src,near[src,col]),1).tolist()
    u=Union()
    for i,j in pairs:u.join(i,j)
    labels={}
    index=[labels.setdefault(u.find(i),len(labels)) for i in range(len(near))]
    return torch.tensor(index,dtype=torch.long,device=near.device),len(labels)

class Topology(nn.Module):
    def __init__(self):
        super().__init__()
        self.geometry=nn.Sequential(nn.Conv2d(1152,256,1),Residual(),Residual(),nn.GroupNorm(16,256),nn.SiLU())
        self.maps=nn.Conv2d(256,6,1)
        self.shifts=nn.Conv2d(256,12,1)
        nn.init.constant_(self.maps.bias,-2)
        self.node=nn.Sequential(nn.Linear(256+2+7+6,256),nn.LayerNorm(256))
        self.gnn=nn.ModuleList([Message() for _ in range(3)])
        self.edge=nn.Sequential(nn.Linear(512+8,128),nn.SiLU(),nn.Linear(128,1))
        self.emb=nn.Linear(256,128)
    def fields(self,patches,h,w):
        x=self.geometry(patches.T.reshape(1,1152,h,w).float())
        return (x[0].permute(1,2,0),self.maps(x)[0].float(),
                .5*self.shifts(x)[0].float().reshape(6,2,h,w).tanh())
    def forward(self,patches,h,w,target=None,need_tokens=True,*,pin_cap=None):
        feat,maps,offset=self.fields(patches,h,w)
        prob=maps.sigmoid()
        # Retain a bounded number of proposals per view. Dense geometry stays uncapped.
        k=min(h*w,max(16,min(128,(h*w)//24)))
        ps=prob[[0,1,2,3,5]]
        peaks=(ps>=F.max_pool2d(ps,3,1,1))
        pin_count = k
        if pin_cap is not None:
            # Only predicted evidence and image size determine the proposal count.
            dense = (peaks[0] & (ps[0] >= .25)).sum().item()
            pin_count = min(pin_cap, h*w, max(k, math.ceil(1.25*dense)))
        hints=[]
        for layer,num,kind in [(0,pin_count,0),(1,k,1),(2,max(4,k//4),2),(3,max(4,k//4),3),(4,max(4,k//4),5)]:
            scores=ps[layer].detach()*(.15+.85*peaks[layer].float())
            indices=scores.flatten().topk(min(num,h*w)).indices
            hints.append((indices,torch.full_like(indices,kind)))
            if kind==3:hints.append((indices,torch.full_like(indices,6)))
        ix=torch.cat([i for i,t in hints]);kind=torch.cat([t for i,t in hints])
        y=ix//w;x=ix%w
        typ=torch.where(kind==6,3,kind)
        p=torch.stack([x,y],1).float()+.5+offset[typ,:,y,x]
        score=prob[typ,y,x]
        onehot=torch.arange(7,device=x.device)[None,:]==kind[:,None]
        v=self.node(torch.cat([feat[y,x],p/p.new_tensor([w,h]),onehot.float(),prob[:,y,x].T],-1))
        near,attr,legal=candidates(p,kind,prob[4],strict=pin_cap is not None)
        # Weak proposals may carry messages in early training but cannot join unrelated subnets.
        for layer in self.gnn:v=layer(v,near,attr,legal)
        logits=self.edge(torch.cat([v[:,None,:].expand_as(v[near]),v[near],attr],-1)).squeeze(-1)
        out=dict(prob=prob,offset=offset,p=p,kind=kind,confidence=score,near=near,edges=logits,legal=legal)
        if hasattr(self,"fine"):
            out.update(geometry_features=feat,geometry_logits=maps)
        if pin_cap is not None:
            out.update(nodes=v, patch_features=feat[y,x], pin_count=pin_count)
        if need_tokens:
            group,n=local_groups(logits,near,legal&(score[:,None]>.25)&(score[near]>.25))
            pool=v.new_zeros(n,v.shape[-1],dtype=torch.float32)
            pool.index_add_(0,group,v.float())
            counts=pool.new_zeros(n).index_add_(0,group,torch.ones_like(score))
            pooled=pool/counts[:,None].clamp_min(1)
            out.update(groups=group,states=torch.cat((v,pooled),0))
        if target is not None:
            truth,shift,mask,valid,pins,segments=[x.to(maps.device,non_blocking=True) for x in target]
            pos=truth.sum((1,2))
            ratio=((w*h-pos)/pos.clamp_min(1)).clamp(1,48).sqrt().view(6,1,1)
            loss=F.binary_cross_entropy_with_logits(maps,truth,pos_weight=ratio,reduction='none')
            bce=(loss.mean((1,2))*valid).sum()/valid.sum().clamp_min(1)
            dice=1-(2*(prob*truth).sum((1,2))+1)/((prob+truth).sum((1,2))+1)
            dc=(dice*valid*(pos>0)).sum()/((pos>0)*valid).sum().clamp_min(1)
            mm=mask*valid[:,None,None]
            shiftloss=((offset-shift).abs()*mm[:,None]).sum()/(mm.sum()*2).clamp_min(1)
            geo=bce+dc+.3*shiftloss
            edge=edge_objective(logits,p,near,legal,segments)
            hyp=membership(self.emb(v),p,kind,pins)
            out.update(geo=geo,edge=edge,hyp=hyp,loss=geo+.15*edge+.05*hyp)
        return out

class Cross(nn.Module):
    def __init__(self):
        super().__init__()
        self.qnorm=nn.LayerNorm(512)
        self.vnorm=nn.LayerNorm(512)
        self.cross=nn.MultiheadAttention(512,8,batch_first=True)
        self.ffn=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,1024),nn.GELU(),nn.Linear(1024,512))
    def forward(self,x,u):
        v=self.vnorm(u)
        x=x+self.cross(self.qnorm(x),v,v,need_weights=False)[0]
        return x+self.ffn(x)

class Resampler(nn.Module):
    def __init__(self):
        super().__init__()
        self.queries=nn.Parameter(torch.randn(1,128,512)*.02)
        self.proj=nn.Linear(256,512)
        self.layers=nn.ModuleList([Cross(),Cross()])
        self.out=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,1024))
        nn.init.normal_(self.out[-1].weight,std=.0008)
        nn.init.zeros_(self.out[-1].bias)
    def forward(self,states):
        u=self.proj(states[None])
        q=self.queries
        for layer in self.layers:q=layer(q,u)
        return self.out(q)

