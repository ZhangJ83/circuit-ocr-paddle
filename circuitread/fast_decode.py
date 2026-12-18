"""Static KV decoding for the Paddle language decoder only.

Prefill, image processing, DFHP and output vocabulary are unchanged. For a
single query position, the 8 query heads that share a KV head can be batched
as 8 query rows. All see the same prefix and causal mask. This avoids making
eight copies of the cache at each step. We only use this path for inference.
"""
from pathlib import Path
import sys,math,os,time,gc
import torch
import torch.nn.functional as F
from thermal import pause_if_hot

def precast_projections(model, dtype):
    """Cache frozen linear weights at the precision used by CUDA autocast."""
    projections = {}
    for name, layer in model.named_modules():
        if not name.startswith(("base.model.language_model.", "base.model.visual.", "base.lm_head")):
            continue
        if isinstance(layer, torch.nn.Linear):
            projections[name] = layer.to(dtype=dtype)
    return projections


def grouped(query,key,value,mask,scale):
    b,h,s,d=query.shape
    kv=key.shape[1]
    assert s==1 and h%kv==0 and key.shape==value.shape
    q=query.reshape(b,kv,h//kv,d)
    out=F.scaled_dot_product_attention(q,key,value,attn_mask=mask,dropout_p=0.,is_causal=False,scale=scale)
    return out.reshape(b,h,1,d)

class SingleToken:
    def __init__(self,model,dyn,token,positions,attention_mask,cap):
        from transformers.models.paddleocr_vl.modeling_paddleocr_vl import apply_multimodal_rotary_pos_emb
        self.rope=apply_multimodal_rotary_pos_emb
        self.net=model
        self.lm=model.lm
        b,n=attention_mask.shape
        self.b=b
        self.n=n
        self.max_len=min(getattr(model,"context",6144),n+cap)
        assert self.max_len>n and len(dyn.layers)==len(self.lm.layers)==18
        self.mask=torch.zeros((b,1,1,self.max_len),device=token.device,dtype=torch.bool)
        self.mask[:,0,0,:n]=attention_mask.bool()
        self.pointer=torch.full((1,),n,device=token.device,dtype=torch.long)
        self.pos=positions[:,:,-1:].contiguous().clone()+1
        self.token=token.contiguous().clone()
        self.kvs=[]
        for layer,hf in zip(self.lm.layers,dyn.layers):
            a=layer.self_attn
            assert a.sliding_window is None and not a.training
            q,v=hf.keys,hf.values
            assert q.shape==v.shape and q.shape[0]==b and q.size(2)==n and q.size(1)==a.num_key_value_heads
            shape=(b,q.size(1),self.max_len,q.size(3))
            k=q.new_zeros(shape);val=v.new_zeros(shape)
            k[:,:,:n].copy_(q);val[:,:,:n].copy_(v)
            self.kvs.append((k,val))
    def logits(self):
        x=self.lm.embed_tokens(self.token)
        c,s=self.lm.rotary_emb(x,position_ids=self.pos)
        self.mask.index_fill_(3,self.pointer,True)
        for i,block in enumerate(self.lm.layers):
            h=block.input_layernorm(x)
            a=block.self_attn
            q=a.q_proj(h).view(self.b,1,-1,a.head_dim).transpose(1,2)
            k=a.k_proj(h).view(self.b,1,-1,a.head_dim).transpose(1,2)
            v=a.v_proj(h).view(self.b,1,-1,a.head_dim).transpose(1,2)
            q,k=self.rope(q,k,c,s,a.config.rope_parameters['mrope_section'])
            keys,values=self.kvs[i]
            # A mixed-precision prefill can promote the entire dynamic cache
            # to the rotary key dtype. Preserve that dtype for each update.
            keys.index_copy_(2,self.pointer,k.to(keys.dtype))
            values.index_copy_(2,self.pointer,v.to(values.dtype))
            y=grouped(q,keys,values,self.mask,a.scaling)
            x=x+a.o_proj(y.transpose(1,2).reshape(self.b,1,-1))
            x=x+block.mlp(block.post_attention_layernorm(x))
        self.final_hidden = self.lm.norm(x)
        return self.net.base.lm_head(self.final_hidden)
    def capture(self, *, return_logits=False):
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for j in range(3):self.logits()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):
                logits=self.logits()
                if return_logits:
                    # S2 chooses one greedy and one sampled continuation per page.
                    # Keep sampling outside the captured graph, on its own RNG.
                    self.out=logits[:,0].float()
                else:
                    self.out=logits.argmax(-1)
                    self.token.copy_(self.out)
                self.pos.add_(1)
                self.pointer.add_(1)
        torch.cuda.current_stream().wait_stream(stream)
    def next(self):
        self.graph.replay()
        return self.out
def prefill(m,contexts,messages,*,return_logits=False,histories=None,initial_state=None):
    assert len(contexts)==len(messages)>0
    values=[m.prefix(s,**v)[:2] for v,s in zip(contexts,messages)]
    if histories is not None:
        if len(histories)!=len(values):
            raise ValueError("One history per visual context is required")
        for i,history in enumerate(histories):
            if not history:
                continue
            features,positions = values[i]
            tokens = torch.tensor(history,device=features.device,dtype=torch.long)[None]
            extra = m.lm.embed_tokens(tokens).to(features.dtype)
            next_pos = positions[:,:,-1:] + torch.arange(1,len(history)+1,device=features.device)
            values[i] = torch.cat((features,extra),1), torch.cat((positions,next_pos),2)
    b=len(values);lengths=[x.shape[1] for x,p in values];n=max(lengths)
    if n >= getattr(m,"context",6144):
        raise ValueError("No room for the next token after prefill")
    x=values[0][0].new_zeros((b,n,1024))
    pos=torch.zeros((3,b,n),device=x.device,dtype=torch.long)
    mask=torch.zeros((b,n),device=x.device,dtype=torch.long)
    for i,((f,p),w) in enumerate(zip(values,lengths)):
        x[i,-w:]=f[0];pos[:,i,-w:]=p[:,0];mask[i,-w:]=1
    result=m.lm(inputs_embeds=x,position_ids=pos,attention_mask=mask,use_cache=True)
    if initial_state is not None:
        initial_state.append(result.last_hidden_state[:,-1].clone())
    logits=m.base.lm_head(result.last_hidden_state[:,-1:])
    batch=logits[:,0].float() if return_logits else logits.argmax(-1)
    return batch,result.past_key_values,pos,mask,lengths
@torch.inference_mode()
def fast_batch(m,contexts,messages,cap,stop_loop=True,*,context_size=6144,trajectory=None):
    if torch.cuda.is_current_stream_capturing():raise RuntimeError('nested graph unsupported')
    if not 0<cap<=context_size<=getattr(m,"context",6144):raise ValueError('invalid max_tokens')
    pause_if_hot()
    initial = [] if trajectory is not None else None
    tokens,cache,pos,mask,lengths=prefill(m,contexts,messages,initial_state=initial)
    limits=[min(cap,context_size-n) for n in lengths]
    # With the pilot resolution and prompts, only the requested output cap is binding.
    if len(set(limits))!=1 or min(limits)<1:raise ValueError('Use eager decoding for uneven per-image generation ceilings.')
    b=len(lengths)
    seq=[[] for _ in lengths];flags=[None]*b
    decoder=None
    if trajectory is not None:
        if trajectory:
            raise ValueError("Expected an empty answer trajectory")
        states = initial[0].new_empty((b,limits[0],initial[0].shape[-1]))
        states[:,0].copy_(initial[0])
    for step in range(max(limits)):
        if step==1:
            decoder=SingleToken(m,cache,tokens,pos,mask,limits[0])
            del cache
            decoder.capture()
        if step:
            if step%64==0:pause_if_hot()
            tokens=decoder.next()
            if trajectory is not None:
                # CUDA graph outputs are overwritten by the next replay.
                states[:,step].copy_(decoder.final_hidden[:,0])
        for i,token in enumerate(tokens[:,0].tolist()):
            if flags[i] is not None:continue
            if token==2:flags[i]='end';continue
            ids=seq[i];ids.append(token)
            if stop_loop and len(ids)>=160 and len(ids)%32==0 and any(ids[-p*8:]==ids[-p:]*8 for p in range(1,25)):
                flags[i]='loop'
            elif len(ids)>=limits[i]:flags[i]='limit'
        if all(flags):break
    if trajectory is not None:
        trajectory.extend((ids,states[i,:len(ids)]) for i,ids in enumerate(seq))
    return [dict(raw=m.tok.decode(z,skip_special_tokens=True).strip(),tokens=len(z),prefix=lengths[i],
                 stopped=flags[i],limit=limits[i],backend='grouped_static_greedy') for i,z in enumerate(seq)]

