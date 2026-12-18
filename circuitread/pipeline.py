"""CircuitRead subset reader. Training IDs are index entries, never content in the prefix."""
import io,sys,os,random,math,json,collections,hashlib,zlib,copy
from pathlib import Path
from PIL import Image
from model import sized
from cut import cut_pair
if sys.platform=='win32':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data_engine/.deps/phase1'))

STRUCT='Trace the wires and identify components, pins, and junctions. Read each net label and attach it to a local subnet. Preserve its type and scope.'
TRANS='Transcribe all visible text. For each string, report the bounding box, the text role, and the component reference when applicable.'
PARTS='Read all actual physical components on this circuit schematic. Return only a JSON array of [reference designator, exact displayed value or model] string pairs. Exclude power symbols and sheet metadata.'
NETS='For each pair of reference.pin endpoints decide whether they are on the same electrical net. Reply only with a JSON array of four integers (1=yes,0=no), in order. Pairs: '
def prompt(task,q):
    return (STRUCT if task=='structure' else TRANS)+' Return compact CR1 '+('c,w,j,t (net labels only)' if task=='structure' else 't')+' JSON. Grid '+str(q)+'.'
def compact(o):return json.dumps(o,ensure_ascii=False,separators=(',',':'))
def coords(i,n,q):return (2*n*i+q)//(2*q)
def val(x,n,q):return (2*x*q+n)//(2*n)
def raster(svg):
    import resvg_py
    if os.name=='nt':
        kw=dict(skip_system_fonts=True,font_files=['C:/Windows/Fonts/arial.ttf'],font_family='Arial')
    else:
        fonts=list(Path('/usr/share/fonts/truetype').glob('liberation*/LiberationSans-Regular.ttf'))
        kw=dict(skip_system_fonts=True,font_files=[str(fonts[0])],font_family='Liberation Sans') if fonts else dict(font_family='DejaVu Sans')
    return Image.open(io.BytesIO(resvg_py.svg_to_bytes(svg_string=svg.decode(),**kw))).convert('RGB')

def objects(a,w,h,q,native=False):
    def pt(x,y):
        return [x/w,y/h] if native else [coords(x,w,q)/w,coords(y,h,q)/h]
    pins=[pt(p[-2],p[-1]) for *_,ps in a['c'] for p in ps]
    lines=[[None,*pt(x,y),*pt(u,v)] for x,y,u,v in a['w']] if native else [[n,*pt(x,y),*pt(u,v)] for n,x,y,u,v in a['w']]
    jun=[] if native else [[n,*pt(x,y)] for n,x,y in a['j']]
    anchors=[]
    if not native:
        for name,box,owner,role in a['t']:
            if role!='net':continue
            x,y=pt(round((box[0]+box[2])/2),round((box[1]+box[3])/2))
            possibles=[]
            for n,l,t,r,b in lines:
                if n==name:possibles.append((min(max(l,r),max(min(l,r),x)), min(max(t,b),max(min(t,b),y))))
            if possibles:
                closest=min(possibles,key=lambda v:(v[0]-x)**2+(v[1]-y)**2)
                if math.hypot((closest[0]-x)*w,(closest[1]-y)*h)<54:anchors.append(closest)
    return dict(pins=pins,w=lines,j=jun,anchors=anchors,native=native)

def window(obj,im,rect):
    w,h=im.size
    l,t,r,b=rect
    def f(x,y):return [(x*w-l)/(r-l),(y*h-t)/(b-t)]
    lines=[]
    for n,x,y,u,v in obj['w']:
        x,y=f(x,y);u,v=f(u,v)
        if min(x,u)<1 and min(y,v)<1 and max(x,u)>=0 and max(y,v)>=0:
            lines.append([n,x,y,u,v])
    return dict(w=lines,pins=[f(*p) for p in obj['pins']],j=[[n,*f(x,y)] for n,x,y in obj['j']],
                anchors=[f(*p) for p in obj['anchors']],native=obj['native']),im.crop(rect)

def local_view(obj,im,rng):
    if not obj['pins']:return obj,im
    x,y=rng.choice(obj['pins'])
    span=rng.choice([336,448,560,672,840])
    w,h=im.size
    span=min(w,h,span)
    l=max(0,min(w-span,int(x*w-span*rng.uniform(.15,.85))))
    t=max(0,min(h-span,int(y*h-span*rng.uniform(.15,.85))))
    return window(obj,im,(l,t,l+span,t+span))

def net_question(comp,rng,native):
    byname=collections.defaultdict(list)
    for r,k,v,x,y,ps in comp:
        for p in ps:
            name=p[-3]
            if not name or str(name).startswith('unconnected-'):continue
            byname[name].append((r,str(p[0])))
    pos=[vs for vs in byname.values() if len(set(x[0] for x in vs))>=2]
    if not pos or len(byname)<2:return None
    pairs=[];seen=set()
    for _ in range(64):
        truth=int(len(pairs)<2)
        if truth:a,b=rng.sample(rng.choice(pos),2)
        else:
            vs,ws=rng.sample(list(byname.values()),2)
            a,b=rng.choice(vs),rng.choice(ws)
        k=tuple(sorted([a,b]))
        if a[0]==b[0] or k in seen:continue
        seen.add(k);pairs.append((['.'.join(a),'.'.join(b)],truth))
        if len(pairs)==4:break
    if len(pairs)!=4:return None
    rng.shuffle(pairs)
    return NETS+json.dumps([p for p,v in pairs]),compact([v for p,v in pairs])

def visible_pairs(comp,text,native):
    words={t[0] for t in text}
    pairs=[]
    for ref,kind,v,x,y,ps in sorted(comp,key=lambda c:(c[4],c[3])):
        if not ref or not v or ref.startswith('#') or ref not in words or v not in words:return None
        pairs.append([str(ref),str(v)])
    return pairs or None

def choose_aux(row,obj,im,rng):
    task,rect,p,a,sid=rng.choice(row['aux'])
    o,i=window(obj,im,rect)
    if task=='component_value':
        pr='Read the reference and exact value in this schematic crop at '+compact(p['query'])+' on grid '+str(p['grid'])+'. Return ref,value JSON.'
    elif task=='component_pin_points':
        pr='Read the component at '+compact(p['query'])+' on grid '+str(p['grid'])+'. Return ref,terminals,value,library,pin_names JSON.'
    elif task=='field_ocr':
        pr='Read the text inside '+compact(p['query'])+' on grid '+str(p['grid'])+'.'
    else:pr=compact(p)
    return task,o,i,pr,compact(a)

def crop_fields(row,obj,im,rng):
    valid=[a for a in row['aux'] if a[0]=='region_fields' and len(a[3])>=2]
    if not valid:return None
    task,rect,p,a,sid=rng.choice(valid)
    obj,im=window(obj,im,rect)
    return 'region_fields',obj,im,TRANS+' Return a JSON array of [text,box]. Grid '+str(p['grid'])+'.',compact(a)

class Dataset:
    def __init__(self,folder,mini=False):
        self.files={};self.sets=collections.defaultdict(list);self.identity={}
        for name in (['mini','native'] if mini else ['graphs0','graphs1','graphs2','graphs3','native']):
            path=Path(folder)/(name+'.crd')
            if not path.is_file():continue
            meta=json.loads(path.with_suffix('.json').read_bytes())
            with path.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=meta['sha256']:raise ValueError('checksum: '+name)
            self.identity[name]=meta['sha256']
            self.files[name]=path.open('rb')
            for kind,sid,d,off,size,extra in meta['index']:
                item=(name,sid,d,off,size)
                self.sets[kind].append(item)
                if kind=='graph' and extra<=3400:self.sets['short'].append(item)
                if kind=='native' and extra<=24:self.sets['small_real'].append(item)
        assert self.sets['graph'] and self.sets['short'] and self.sets['native']
        print('sources', {k:len(v) for k,v in self.sets.items()},flush=True)
    def read(self,pick):
        name,sid,d,off,n=pick
        f=self.files[name];f.seek(off)
        header,buffer=zlib.decompress(f.read(n)).split(b'\n',1)
        return json.loads(header),buffer
    def get(self,phase,serial,seed,force=None,budget=1280):
        rng=random.Random(seed+serial*1000003)
        # Sampling streams do not depend on timing, I/O, device or worker count.
        stage=force if force else ('geometry' if phase=='local' else 'short' if phase=='align' else
            ('structure' if serial%20<15 else 'aux' if serial%20<18 else 'text'))
        if stage=='geometry':
            # Procedural full sheets plus crops with known wire visibility.
            kind='graph'
        elif stage=='aux':kind='native'
        elif stage=='text':kind='native' if rng.random()<.3 else 'graph'
        elif stage=='short':kind='short'
        elif stage=='structure':kind='graph'
        else:kind='native' if stage.startswith('real') else 'graph'
        # Short structure tasks also cover native part inventories and pin-pair decisions.
        query=stage in ('short','structure') and rng.random()<(.82 if stage=='short' else .32)
        if query and rng.random()<.72:kind='small_real'
        if kind=='small_real' and not self.sets[kind]:kind='native'
        for trial in range(30):
            pick=rng.choice(self.sets[kind]);row,buffer=self.read(pick)
            native=pick[0]=='native'
            w,h=row['size']
            augmentation='original'
            if not native and phase!='local' and (seed+serial)%5==0:
                variants=cut_pair(row,buffer,seed+serial)
                if variants:
                    choice=rng.randrange(2)
                    row,buffer=variants[choice]
                    augmentation=('same_label','different_label')[choice]
            if native:
                a=row;grid=None
            else:
                a=row['cr1'];grid=row['grid']
            extra={}
            if query:
                use_nets=rng.random()<.39
                if use_nets:
                    qa=net_question(a['c'],rng,native)
                    if qa:task='nets';pr,ans=qa
                    else:continue
                else:
                    p=visible_pairs(a['c'],a['t'],native)
                    if p is None:continue
                    task='parts';pr,ans=PARTS,compact(p)
            elif stage in ('structure','short'):
                task='structure'
                pr=prompt(task,grid)
                ans=compact(dict(c=a['c'],w=a['w'],j=a['j'],t=[t for t in a['t'] if t[-1]=='net']))
            elif stage=='text' and not native:
                task='text'
                pr=prompt(task,grid)
                ans=compact(dict(t=a['t']))
            else:task=stage;pr='';ans=''
            obj=objects(a,w,h,grid,native)
            im=Image.open(io.BytesIO(buffer)).convert('RGB') if native else raster(buffer)
            assert im.size==(w,h)
            if stage=='geometry':
                if rng.random()<.68:
                    obj,im=local_view(obj,im,rng);budget=min(budget,400)
                else:budget=min(budget,768)
            elif stage=='aux':
                task,obj,im,pr,ans=choose_aux(row,obj,im,rng)
            elif stage=='text' and native:
                pack=crop_fields(row,obj,im,rng)
                if not pack:continue
                task,obj,im,pr,ans=pack
            if phase=='align':budget=min(budget,768)
            im=sized(im,budget)
            return dict(image=im,objects=obj,prompt=pr,answer=ans,task=task,stage=stage,
                        id=pick[1],domain=pick[2],native=native,augmentation=augmentation,**extra)
        raise ValueError('Could not sample an annotated '+stage+' record for '+kind)

