"""Dual paired bridge cuts. Only isolated straight gaps with an exact SVG path are eligible."""
import re,copy,html,random
from dfhp import Union

def cut_pair(row,svg,seed):
    rng=random.Random(seed)
    g=row['cr1'];W,H=row['size'];q=row['grid']
    def px(x,y):return (round(x*W/q),round(y*H/q))
    def norm(x,y):return [round(x*q/W),round(y*q/H)]
    wires=[(n,px(x,y),px(a,b)) for n,x,y,a,b in g['w']]
    def draw(ws):return ''.join(f'M{x} {y}L{u} {v}' for _,(x,y),(u,v) in ws)
    src=svg.decode()
    path=re.search(r'<path d="([^"]*)"',src)
    if not path or draw(wires)!=path[1]:return
    texts=[(s,px(l,t),px(r,b),role) for s,(l,t,r,b),_,role in g['t']]
    seen={s for s,_,_,_ in texts}
    labels=[('X'+str(i),'Y'+str(i)) for i in range(10) if 'X'+str(i) not in seen and 'Y'+str(i) not in seen]
    if not labels:return
    alt=rng.choice(labels)
    cands=[i for i,(n,(x,y),(u,v)) in enumerate(wires) if y==v and abs(x-u)>=128 and n not in ['VDD','VCC','GND','5V','3V3']]
    rng.shuffle(cands)
    for idx in cands:
        old,A,B=wires[idx];x,y=A;u,v=B
        ts=[(i,a,b) for i,(s,a,b,r) in enumerate(texts) if s==old and r=='net']
        if len(ts)!=1:continue
        label,l,t=ts[0]
        z=[m for m in re.finditer(r'<text x="(\d+)" y="(\d+)" [^>]*>([^<]*)</text>',src)
           if html.unescape(m[3])==old and l[0]<=int(m[1])<=t[0] and l[1]<=int(m[2])<=t[1]]
        if len(z)!=1:continue
        pins=[px(i,j) for *_,ps in g['c'] for _,n,i,j in ps if n==old]
        points=set(pins+[px(i,j) for n,i,j in g['j'] if n==old]+[p for n,p1,p2 in wires if n==old for p in (p1,p2)])
        cuts=sorted(a for a,b in points if b==y and min(x,u)<=a<=max(x,u))
        for lft,rgt in sorted(zip(cuts,cuts[1:]),key=lambda r:r[0]-r[1]):
            if rgt-lft<108:continue
            m=(lft+rgt)//2;lo=m-26;hi=m+26
            def touch(a,b):
                return max(a[0],b[0])>lo-17 and min(a[0],b[0])<hi+17 and max(a[1],b[1])>y-22 and min(a[1],b[1])<y+4
            if any(touch(a,b) for k,(_,a,b) in enumerate(wires) if k!=idx):continue
            if any(touch(a,b) for k,(_,a,b,_) in enumerate(texts) if k!=label):continue
            if any(touch(px(a,b),px(a,b)) for _,_,_,a,b,_ in g['c']):continue
            p1,p2=((lo,y),(hi,y)) if x<u else ((hi,y),(lo,y))
            pieces=wires[:idx]+[(old,A,p1),(old,p2,B)]+wires[idx+1:]
            uf=Union()
            for n,a,b in pieces:
                if n!=old:continue
                uf.join(a,b)
                for k in points:
                    if min(a[0],b[0])<=k[0]<=max(a[0],b[0]) and min(a[1],b[1])<=k[1]<=max(a[1],b[1]):uf.join(a,k)
            roots={uf.find(p) for p in pins}
            if len(roots)!=2 or roots!={uf.find(p1),uf.find(p2)}:continue
            if {uf.find(p) for p in points}!=roots:continue
            original=src[:z[0].start()]+src[z[0].end():]
            new=original.replace(path[0],'<path d="'+draw(pieces)+'"',1)
            pair=[]
            for same in (True,False):
                a=copy.deepcopy(g)
                names={uf.find(p1):alt[0],uf.find(p2):alt[0] if same else alt[1]}
                def rename(n,p):return names[uf.find(p)] if n==old else n
                for *_,ps in a['c']:
                    for p in ps:p[1]=rename(p[1],px(*p[-2:]))
                a['w']=[[rename(n,r),*norm(*r),*norm(*s)] for n,r,s in pieces]
                a['j']=[[rename(n,px(i,j)),i,j] for n,i,j in g['j']]
                del a['t'][label]
                lab=''
                for i,j in [p1,p2]:
                    s=names[uf.find((i,j))]
                    lab+=f'<text x="{i}" y="{j-5}" font-family="Arial" font-size="13" text-anchor="middle" fill="#123c50" stroke="none">{s}</text>'
                    a['t'].append([s,[*norm(i-10,j-18),*norm(i+10,j-2)],'','net'])
                # Every affected physical fragment has a pin and exactly one label.
                pin_names=[p[1] for *_,ps in a['c'] for p in ps if p[1] in alt]
                assert len(pin_names)==len(pins) and len(set(pin_names))==(1 if same else 2)
                assert all(n!=old for n,*_ in a['w']+a['j'])
                pair.append((dict(row,cr1=a),new.replace('</svg>',lab+'</svg>').encode()))
            return pair

