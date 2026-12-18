"""CircuitRead DFHP on the native Transformers PaddleOCR-VL-1.8 checkpoint.
One image sequence at a time. No gold graph or question answer is a prefix input.
"""
from pathlib import Path
import os,math,json,random
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS','1')
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForImageTextToText,AutoProcessor
from dfhp import Topology,Resampler,target_maps
from PIL import Image

class Adapter(nn.Module):
    def __init__(self,layer,rank=16,alpha=32):
        super().__init__()
        self.base=layer
        self.scale=alpha/rank
        self.A=nn.Parameter(torch.empty(rank,layer.in_features,device=layer.weight.device))
        self.B=nn.Parameter(torch.zeros(layer.out_features,rank,device=layer.weight.device))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
    def forward(self,x):
        z=F.linear(x,self.A.to(x.dtype))
        return self.base(x)+self.scale*F.linear(z,self.B.to(x.dtype))
    @property
    def weight(self):return self.base.weight
    @property
    def bias(self):return self.base.bias

def count(mod):
    return sum(t.numel() for t in mod.parameters())

def sized(im,budget=1280):
    """Budget in merged tokens. All dimensions are integral groups of 2x2 patches."""
    w,h=im.size
    ratio=min(math.sqrt(budget*784/(w*h)),max(1.,math.sqrt(144*784/(w*h))))
    a,b=max(1,round(w*ratio/28)),max(1,round(h*ratio/28))
    if a*b>budget:
        a,b=max(1,math.floor(w*ratio/28)),max(1,math.floor(h*ratio/28))
    assert a*b<=budget
    return im.convert('RGB').resize((28*a,28*b),Image.Resampling.BICUBIC)

def pixels(im):
    # Row-major patch layout from PaddleOCRVLImageProcessor. One grid per view.
    x=torch.from_numpy(np.array(im,dtype=np.uint8,copy=True)).to('cuda',non_blocking=True)
    x=(x.float()*(2/255.)-1).to(torch.bfloat16)
    h,w=im.height//14,im.width//14
    x=x.view(h,14,w,14,3).permute(0,2,4,1,3).reshape(-1,3,14,14)
    return x,torch.tensor([[1,h,w]],device='cuda')

def chunk_ce(h,labels,head,chunk=192):
    """Exact token mean with the VLM head frozen, O(chunk*vocab) logits.
    The per-chunk dL/dh is attached to the single shared backbone backward pass.
    """
    n=h.shape[0]
    grads=[];vals=[];good=0
    for a,y in zip(h.split(chunk),labels.split(chunk)):
        b=a.detach().requires_grad_(True)
        logits=head(b).float()
        ce=F.cross_entropy(logits,y,reduction='sum')/n
        good=good+(logits.detach().argmax(-1)==y).sum()
        grads.append(torch.autograd.grad(ce,b,retain_graph=False)[0])
        vals.append(ce.detach())
        del logits,b,ce
    z=(h.float()*torch.cat(grads,0).float()).sum()
    return torch.stack(vals).sum()+(z-z.detach()),good.float()/n

class CircuitRead(nn.Module):
    def __init__(self,path,checkpointing=False):
        super().__init__()
        self.pro=AutoProcessor.from_pretrained(path,local_files_only=True)
        self.tok=self.pro.tokenizer
        self.base,info=AutoModelForImageTextToText.from_pretrained(
            path,local_files_only=True,device_map={'':'cuda:0'},dtype=torch.bfloat16,
            attn_implementation='sdpa',output_loading_info=True)
        if info.get('mismatched_keys') or info.get('missing_keys'):
            raise RuntimeError(str(info)[:400])
        self.base.requires_grad_(False).eval()
        original=count(self.base)
        self.topology=Topology().cuda()
        self.resampler=Resampler().cuda()
        self.lora=[]
        for layer in self.lm.layers:
            for block,names in [(layer.self_attn,['q_proj','k_proj','v_proj','o_proj']),
                                (layer.mlp,['gate_proj','up_proj','down_proj'])]:
                for name in names:
                    l=Adapter(getattr(block,name))
                    setattr(block,name,l)
                    self.lora.extend([l.A,l.B])
        n=sum(t.numel() for t in self.lora)
        assert n==6045696 and len(self.lora)==252
        self.counts={'paddle':original,'topology':count(self.topology),
                     'resampler':count(self.resampler),'lora':n,'total':count(self)}
        self.counts['joint_trainable']=self.counts['total']-original
        self.updated={k:v for k,v in self.named_parameters() if v.requires_grad}
        if checkpointing:
            self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.phase=None
        self.enter('local')
    @property
    def lm(self):return self.base.model.language_model
    def param_groups(self):
        return [list(self.topology.parameters()),list(self.resampler.parameters()),self.lora]
    def enter(self,phase):
        assert phase in ('local','align','joint','eval')
        self.phase=phase
        self.base.eval()
        self.topology.train(phase in ('local','joint'))
        self.resampler.train(phase in ('align','joint'))
        self.lm.train(phase in ('align','joint'))
        for group,active in zip(self.param_groups(),[self.topology.training,self.resampler.training,self.resampler.training]):
            for p in group:p.requires_grad_(active)
    def adapter_state(self):
        return {k:v.detach().cpu() for k,v in self.updated.items()}
    @torch.no_grad()
    def restore(self,state):
        if set(self.updated)!=set(state):raise RuntimeError('Incompatible adapter keys')
        for k,p in self.updated.items():
            assert p.shape==state[k].shape
            p.copy_(state[k])
    @torch.no_grad()
    def encode(self,im,need_project=True):
        pix,grid=pixels(im)
        h,w=im.height//14,im.width//14
        outer=self.base.model
        patches=outer.visual(pixel_values=pix.unsqueeze(0),grid_thw=grid).last_hidden_state.reshape(-1,1152)
        assert patches.shape==(h*w,1152)
        vis=outer.projector(patches,grid) if need_project else None
        return patches,vis,h,w
    def prompt_ids(self,prompt,n):
        line='<|begin_of_sentence|>User: <|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>'+prompt+'\nAssistant:\n'
        ids=self.tok.encode(line,add_special_tokens=False)
        at=ids.index(100295)
        assert ids[at+1]==101306
        return ids[:at]+[100295]*n+ids[at+1:],at
    def prefix(self,prompt,visual,topo,h,w,answer=None,visual_idx=None):
        ids,at=self.prompt_ids(prompt,len(visual))
        n=0 if topo is None else topo.size(1)
        end=at+len(visual)+1
        labels=[] if answer is None else self.tok.encode(answer,add_special_tokens=False)+[2]
        inputs=ids[:end]+[0]*n+ids[end:]+labels[:-1]
        device=visual.device
        if len(inputs)+1 > getattr(self, "context", 6144):
            raise OverflowError("expanded context exceeds stage budget")
        idx=torch.tensor(inputs,device=device,dtype=torch.long)[None]
        embedded=self.lm.embed_tokens(idx)
        slices=[embedded[:,:at],visual[None],embedded[:,end-1:end]]
        if n:slices.append(topo.to(embedded.dtype))
        slices.append(embedded[:,end+n:])
        x=torch.cat(slices,dim=1)
        assert x.size(1)==len(inputs)
        # Equivalent to PaddleOCRVLModel.get_rope_index for image + text.
        length=len(inputs)
        j=torch.arange(len(visual),device=device) if visual_idx is None else visual_idx
        p0=torch.arange(at,device=device).expand(3,-1)
        pv=torch.stack((j*0,j//(w//2),j%(w//2)),0)+at
        pt=torch.arange(length-at-len(j),device=device).expand(3,-1)+at+max(h,w)//2
        pos=torch.cat((p0,pv,pt),1)[:,None,:]
        return x,pos,torch.tensor(labels,dtype=torch.long,device=device)
    def step(self,item,cechunk=192):
        im=item['image']
        h,w=im.height//14,im.width//14
        local=self.phase=='local'
        patches,visual,_,_=self.encode(im,not local)
        tgt=target_maps(item['objects'],h,w) if item.get('objects') and self.phase!='align' else None
        graph=self.topology(patches,h,w,tgt,not local)
        metrics={k:graph[k].detach() for k in ('geo','edge','hyp') if k in graph}
        n=0
        if local:
            total=graph['loss']
            seq=h*w//4
        else:
            topo=self.resampler(graph['states'])
            x,pos,labels=self.prefix(item['prompt'],visual,topo,h,w,item['answer'])
            n=len(labels);seq=x.size(1)+1
            y=self.lm(inputs_embeds=x,position_ids=pos,use_cache=False).last_hidden_state[0,-n:]
            ce,acc=chunk_ce(y,labels,self.base.lm_head,cechunk)
            total=ce
            if 'loss' in graph:total=total+.35*graph['loss']
            metrics.update(ce=ce.detach(),acc=acc.detach())
        metrics.update(total=total.detach())
        return total,metrics,seq,n
    @torch.inference_mode()
    def view(self,im,budget=1280):
        im=sized(im,budget)
        patches,vis,h,w=self.encode(im)
        nodes=self.topology(patches,h,w)
        topo=self.resampler(nodes['states'])
        return dict(visual=vis,topo=topo,h=h,w=w),nodes
    @torch.inference_mode()
    def decode(self,encoded,prompt,limit=1024,stop_loop=True,*,temperature=0.,generator=None):
        x,pos,_=self.prefix(prompt,**encoded)
        n=x.size(1)
        limit=min(limit,getattr(self, "context", 6144)-n)
        cache=None;seq=[]
        flag='limit'
        for k in range(limit):
            r=self.lm(inputs_embeds=x,position_ids=pos,past_key_values=cache,use_cache=True)
            cache=r.past_key_values
            logits = self.base.lm_head(r.last_hidden_state[:, -1:])
            if temperature > 0:
                probs = (logits[:, 0].float()/temperature).softmax(-1)
                pred = torch.multinomial(probs, 1, generator=generator)
            else:
                pred = logits.argmax(-1)
            tok=int(pred.item())
            if tok==2:
                flag='end'
                break
            seq.append(tok)
            if stop_loop and len(seq)>=160 and len(seq)%32==0 and any(seq[-p*8:]==seq[-p:]*8 for p in range(1,25)):
                flag='loop'
                break
            x=self.lm.embed_tokens(pred)
            pos=pos[:,:,-1:]+1
        return dict(raw=self.tok.decode(seq,skip_special_tokens=True).strip(),tokens=len(seq),prefix=n,stopped=flag,limit=limit)

