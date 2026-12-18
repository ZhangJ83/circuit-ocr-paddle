"""Inference for a new PNG/JPG using frozen Paddle, the DFHP weights and the decoder adapters.
No benchmark or answer files are imported by this module.
"""
from pathlib import Path
import os,sys,json,time,argparse,math,hashlib
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
from PIL import Image
import torch
from safetensors.torch import load_file
from model import CircuitRead,sized
from pipeline import PARTS,NETS,prompt,compact
from dfhp import MAPS
from thermal import pause_if_hot
ROOT=Path(__file__).resolve().parents[1]

def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(p)

def find_weights(path=None):
    if path:
        p=Path(path)
        return p/'adapter.safetensors' if p.is_dir() else p
    for p in [ROOT/'runs/pilot/release/adapter.safetensors',ROOT/'runs/pilot/presentation/adapter.safetensors']:
        if p.is_file():return p
    raise FileNotFoundError('Supply --weights <directory or safetensors file>')

def load(path=None,base=None):
    weights=find_weights(path)
    meta=weights.parent/'checkpoint.json'
    if meta.is_file() and digest(weights)!=json.loads(meta.read_bytes())['adapter_sha256']:
        raise IOError('The supplied weights do not match checkpoint.json')
    torch.set_num_threads(2)
    m=CircuitRead(base or ROOT/'models/PaddleOCR-VL-1.8')
    m.restore(load_file(str(weights),device='cpu'))
    m.enter('eval')
    m.eval()
    return m

def grid_for(im):
    return next((g for g in (1000,2048,4096,8192) if g>=max(im.size)),max(im.size))

def parse_raw(text):
    s=text.strip();fence=chr(96)*3
    if s.startswith(fence):s=s.removeprefix(fence+'json').removeprefix(fence).removesuffix(fence).strip()
    return json.loads(s)

def dual(structure,transcription):
    a=parse_raw(structure);b=parse_raw(transcription)
    if type(a)!=dict or set(a)!=set('cwjt') or type(b)!=dict or set(b)!={'t'}:raise ValueError('unexpected CR1 fields')
    if not all(type(v)==list for v in [a['c'],a['w'],a['j'],a['t'],b['t']]):raise ValueError('non-array fields')
    # The transcription contains the complete text inventory including the net labels.
    return dict(c=a['c'],w=a['w'],j=a['j'],t=b['t'])

def schema_check(o,q):
    if not isinstance(o,dict) or set(o)!=set('cwjt'):raise ValueError('CR1 root')
    def xy(*values):
        if not all(type(x)==int and 0<=x<=q for x in values):raise ValueError('coordinate bounds')
    if not all(isinstance(x,list) for x in o.values()):raise ValueError('CR1 arrays')
    refs=set();nets=set();pins=set()
    for r,k,v,x,y,ps in o['c']:
        if not all(isinstance(i,str) for i in [r,k,v]) or r in refs or not r or not ps:raise ValueError('component')
        refs.add(r);xy(x,y)
        for p,n,u,b in ps:
            if not p or not n or not isinstance(p,str) or not isinstance(n,str) or (r,p) in pins:raise ValueError('pin')
            pins.add((r,p));nets.add(n);xy(u,b)
    for n,x,y,a,b in o['w']:
        if n not in nets:raise ValueError('unknown net for wire')
        xy(x,y,a,b)
    for n,x,y in o['j']:
        if n not in nets:raise ValueError('unknown net for junction')
        xy(x,y)
    for t,(x,y,a,b),r,s in o['t']:
        if not all(isinstance(i,str) for i in [t,r,s]) or a<x or b<y:raise ValueError('text')
        xy(x,y,a,b)
    return o

def same_named(labels):
    """Map (local id, name, scope, type) to shared IDs only for unambiguous attached names."""
    from collections import defaultdict
    from dfhp import Union
    pool=defaultdict(list)
    bylocal=defaultdict(set)
    uf=Union()
    for group,name,scope,kind in labels:
        uf.find(group)
        if name and scope and kind:
            bylocal[group].add((name,scope,kind))
    for group,keys in bylocal.items():
        if len(keys)==1:pool[next(iter(keys))].append(group)
    for _,groups in pool.items():
        for g in groups[1:]:uf.join(g,groups[0])
    return {g:uf.find(g) for g,_,_,_ in labels}

def exported_graph(encoded,g,threshold=.50):
    """Predicted pre-merge graph. Coordinates on unit square; no target alignment."""
    size=g['p'].new_tensor([encoded['w'],encoded['h']])
    p=(g['p']/size).clamp(0,1).tolist()
    k=g['kind'].tolist();scores=g['confidence'].tolist();groups=g['groups'].tolist()
    kinds=list(MAPS)+['crossing_vertical']
    keep={i for i,z in enumerate(scores) if z>=threshold}
    nodes=[dict(i=i,kind=kinds[k[i]],x=round(p[i][0],6),y=round(p[i][1],6),
                confidence=round(scores[i],5),group=groups[i]) for i in sorted(keep)]
    edges={}
    e=g['edges'].float().sigmoid()
    a,b=torch.where(g['legal']&(e>.60))
    for i,j,z in zip(a.tolist(),g['near'][a,b].tolist(),e[a,b].tolist()):
        if i not in keep or j not in keep:continue
        key=tuple(sorted((i,j)))
        edges[key]=max(edges.get(key,0),round(z,5))
    return dict(nodes=nodes,edges=[[a,b,z] for (a,b),z in sorted(edges.items())],grid=[encoded['w'],encoded['h']],
                wire_probability=(g['prob'][4]*255).round().to(torch.uint8).tolist())

@torch.inference_mode()
def many(m,contexts,questions,cap=4096,stop_loop=True):
    """Independent examples, left-padded prefixes. No tokens are shared between pages."""
    if len(contexts)!=len(questions) or not contexts:raise ValueError('empty or misaligned batch')
    if len(contexts)==1:return [m.decode(contexts[0],questions[0],cap,stop_loop)]
    pre=[m.prefix(p,**v)[:2] for v,p in zip(contexts,questions)]
    sizes=[v.shape[1] for v,_ in pre]
    n=max(sizes);b=len(pre)
    x=pre[0][0].new_zeros((b,n,1024))
    pos=torch.zeros(3,b,n,dtype=torch.long,device=x.device)
    mask=torch.zeros((b,n),device=x.device,dtype=torch.long)
    for i,(e,t) in enumerate(pre):
        x[i,-sizes[i]:]=e[0];pos[:,i,-sizes[i]:]=t[:,0];mask[i,-sizes[i]:]=1
    cache=None
    limits=[min(cap,6144-q) for q in sizes]
    seq=[[] for _ in range(b)];flags=[None]*b
    for step in range(max(limits)):
        if step%48==0:pause_if_hot()
        result=m.lm(inputs_embeds=x,position_ids=pos,attention_mask=mask,past_key_values=cache,use_cache=True)
        cache=result.past_key_values
        tokens=m.base.lm_head(result.last_hidden_state[:,-1:]).argmax(-1)
        for i,tok in enumerate(tokens[:,0].tolist()):
            if flags[i] is not None:continue
            if tok==2:flags[i]='end';continue
            z=seq[i];z.append(tok)
            if stop_loop and len(z)>=160 and len(z)%32==0 and any(z[-p*8:]==z[-p:]*8 for p in range(1,25)):
                flags[i]='loop'
            elif len(z)>=limits[i]:flags[i]='limit'
        if all(flags):break
        x=m.lm.embed_tokens(tokens)
        pos=pos[:,:,-1:]+1
        mask=torch.cat((mask,torch.ones_like(mask[:,:1])),dim=1)
    return [dict(raw=m.tok.decode(z,skip_special_tokens=True).strip(),tokens=len(z),prefix=sizes[i],
                 stopped=flags[i],limit=limits[i]) for i,z in enumerate(seq)]

@torch.inference_mode()
def predict(m,im,task='cr1',q=None,limit=4096,pairs=None,box=None,tiles=0):
    q=q or grid_for(im)
    context,g=m.view(im)
    rec=dict(task=task,size=list(im.size),grid=q)
    rec['local_graph']=exported_graph(context,g)
    if tiles:
        from multiscale import enrich
        context,selected,graph=enrich(m,im,context,g,tiles)
        rec.update(tiles=selected,multiscale=graph)
    if task=='geometry':return rec
    try:
        if task=='cr1':
            a=m.decode(context,prompt('structure',q),limit)
            b=m.decode(context,prompt('text',q),limit)
            rec['outputs']={'structure':a,'text':b}
            rec['answer']=schema_check(dual(a['raw'],b['raw']),q)
            from multiscale import symbolic_evidence
            rec['symbolic']=symbolic_evidence(parse_raw(a['raw']),q,rec.get('multiscale') or rec['local_graph'])
        else:
            if task=='nets':
                if not pairs or len(pairs)!=4:raise ValueError('nets needs exactly four pin pairs')
                msg=NETS+json.dumps(pairs)
            elif task=='component':
                if not box:raise ValueError('component needs a reference box')
                msg='Read the reference and exact value in this schematic crop at '+compact(box)+' on grid '+str(q)+'. Return ref,value JSON.'
            elif task=='ocr':msg='OCR:'
            elif task=='parts':msg=PARTS
            else:msg=prompt(task,q)
            raw=m.decode(context,msg,limit)
            rec['outputs']={task:raw}
            rec['answer']=raw['raw'] if task=='ocr' else parse_raw(raw['raw'])
    except (ValueError,TypeError,IndexError,KeyError) as exc:
        rec['error']=str(exc)
    return rec

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('input')
    ap.add_argument('--weights',default=None)
    ap.add_argument('--base',default=None)
    ap.add_argument('--out',default='runs/pilot/prediction.json')
    ap.add_argument('--task',choices=['cr1','structure','text','parts','nets','component','geometry','ocr'],default='cr1')
    ap.add_argument('--grid',type=int,default=None)
    ap.add_argument('--limit',type=int,default=4096)
    ap.add_argument('--pairs',type=json.loads)
    ap.add_argument('--box',nargs=4,type=int)
    ap.add_argument('--tiles',type=int,default=0,help='Optional additional 672 px detail views')
    a=ap.parse_args()
    model=load(a.weights,a.base)
    image=Image.open(a.input).convert('RGB')
    start=time.monotonic()
    result=predict(model,image,a.task,a.grid,a.limit,a.pairs,a.box,a.tiles)
    result.update(seconds=time.monotonic()-start,adapter=digest(find_weights(a.weights)))
    save(a.out,result)
    print('Output',a.out,'elapsed',round(result['seconds'],2),'s')
    if 'error' in result:print('Invalid output:',result['error'])

