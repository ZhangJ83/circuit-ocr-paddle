"""Free local generation for CircuitRead. Only the image supplies tile locations."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import math
import sys
import time

from PIL import Image
import numpy as np
import torch

import pointer_decode
from joint_view import origins
from predict import save
from read_trained import digest, load
from thermal import pause_if_hot


def read(path):
    return json.loads(path.read_bytes())


PROMPTS = {
    "component":"Read visible components in this crop as JSON [[ref,kind,value,[x,y],[[pin,[x,y]],...]],...]. Use grid 1000.",
    "attachment":"Read unambiguous visible power symbols and connected net labels as JSON [[role,text,[x,y]],...]. Use grid 1000.",
}


def grid_boxes(image):
    return [[x,y,x+1024,y+1024] for y in origins(image.height) for x in origins(image.width)]


def settings(release,images):
    meta=read(release/"release.json")
    protocol=dict(checkpoint=meta["checkpoint_sha256"],images={k:digest(p) for k,p in images.items()},
                prompts=PROMPTS,code=digest(Path(__file__)),grid=1000,budget=1280,
                decoder=digest(Path(__file__).with_name("fast_decode.py")),limit=1152,
                reader=digest(Path(pointer_decode.__file__)),connector=digest(Path(__file__).with_name("wire_plane.py")),
                detector_threshold=.5,effort="all regular overlapping windows")
    if meta["spec"].get("fine_geometry",{}).get("pointer"):
        protocol["pointer"]=digest(Path(pointer_decode.__file__))
    return protocol


def proposals(graph,inputs,box):
    nodes=[]
    selected=(graph["confidence"]>=.5)&(graph["kind"]!=4)
    data=torch.cat((graph["p"],graph["confidence"][:,None],graph["kind"][:,None],
                    graph["groups"][:,None]),dim=1)[selected]
    for x,y,confidence,kind,group in data.float().tolist():
        nodes.append([box[0]+x*1024/inputs["w"],box[1]+y*1024/inputs["h"],confidence,int(kind),int(group)])
    return nodes


def development_images(external):
    from validate_joint import cases, forbid_references
    sys.addaudithook(forbid_references)
    return cases(external)


def predict(release,external,output,batch):
    predict_images(release,development_images(external),output,batch)


@torch.inference_mode()
def predict_images(release,images,output,batch):
    if batch<1:
        raise ValueError("A positive inference batch size is required")
    protocol=settings(release,images)
    output.mkdir(exist_ok=True,parents=True)
    manifest=output/"runtime.json"
    if manifest.exists() and read(manifest)!=protocol:
        raise ValueError("Frozen tile reader changed")
    if not manifest.exists() and any(output.iterdir()):
        raise ValueError("Use a separate output directory for each image set")
    save(manifest,protocol)
    model,meta=load(release,"cuda")
    if meta["checkpoint_sha256"]!=protocol["checkpoint"]:
        raise ValueError("Different weights")
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for sid,file in images.items():
            page=output/sid
            page.mkdir(exist_ok=True)
            start=time.monotonic()
            with Image.open(file) as original:
                image=original.convert("RGB")
            boxes=grid_boxes(image)
            pending=[(k,box) for k,box in enumerate(boxes)
                     if not (page/f"{k:03d}.json").exists() or not (page/f"{k:03d}.npz").exists()]
            for offset in range(0,len(pending),batch):
                pause_if_hot()
                part=pending[offset:offset+batch]
                inputs, records, grids=[], [], []
                for k,box in part:
                    tile=image.crop(box)
                    if box[2]>image.width or box[3]>image.height:
                        # Keep original pixel coordinates on small sheets.
                        tile=Image.new("RGB",(1024,1024),image.getpixel((0,0)))
                        tile.paste(image,(-box[0],-box[1]))
                    features,graph,grid=pointer_decode.local_view(model,tile)
                    grids.append(grid)
                    inputs.append(features)
                    nodes=proposals(graph,features,box)
                    wire=graph["prob"][[0,1,2,3,4,5]].float().cpu().numpy()
                    maps = dict(prob=wire.astype(np.float16))
                    if hasattr(model.topology,"fine"):
                        from model import sized
                        head=model.topology.fine
                        logits=head(sized(tile,1280),graph["geometry_features"],graph["prob"])
                        maps["fine"]=logits[:6].sigmoid().cpu().numpy().astype(np.float16)
                        maps["centers"]=logits[6].sigmoid().cpu().numpy().astype(np.float16)
                    np.savez_compressed(page/f"{k:03d}.npz",**maps)
                    records.append(dict(id=sid,index=k,box=box,nodes=nodes,size=image.size,weights=protocol["checkpoint"]))
                for task,prompt in PROMPTS.items():
                    predictions=pointer_decode.predict(model,inputs,[prompt]*len(part),[task]*len(part),
                                                       grids,protocol["limit"])
                    for item,answer in zip(records,predictions,strict=True):
                        item[task]=answer
                for item in records:
                    save(page/f"{item['index']:03d}.json",item)
                print(sid,offset+len(part),len(pending),round(time.monotonic()-start,1),
                      [(r["component"]["tokens"],r["attachment"]["tokens"]) for r in records],flush=True)


def position(point,box):
    if len(point)!=2 or not all(type(u) is int and 0<=u<=1000 for u in point):
        raise ValueError("Bad coordinates")
    return [box[i]+point[i]*1.024 for i in range(2)]


def extract(row,task):
    answer=row[task]
    if answer["stopped"]!="end":
        raise ValueError("Incomplete tile")
    raw=json.loads(answer["raw"])
    if not isinstance(raw,list):
        raise ValueError("Expected array")
    box=row["box"]
    result=[]
    for item in raw:
        if task=="component":
            ref,kind,value,point,pins=item
            if not all(isinstance(s,str) and s for s in (ref,kind,value)) or not pins:
                raise ValueError("Invalid component")
            location=position(point,box)
            terminals=[[pin,position(pt,box)] for pin,pt in pins]
            if len({n for n,_ in terminals})!=len(terminals) or not all(isinstance(n,str) and n for n,_ in terminals):
                raise ValueError("Duplicate terminal")
            result.append([ref,kind,value,location,terminals])
        else:
            role,text,point=item
            if role not in {"net_label","power"} or not isinstance(text,str) or not text:
                raise ValueError("Invalid attachment")
            result.append([role,text,position(point,box)])
    return result


def collect(tiles):
    predictions=defaultdict(list)
    labels=[]
    counts=Counter()
    for row in tiles:
        for task in PROMPTS:
            counts[task+"_"+row[task]["stopped"]]+=1
            try:
                candidates=extract(row,task)
            except (TypeError,IndexError,ValueError,RecursionError):
                counts[task+"_invalid"]+=1
                continue
            counts[task+"_valid"]+=1
            if task=="attachment":
                for role,name,point in candidates:
                    if not any(r==role and n==name and math.dist(p,point)<=12 for r,n,p in labels):
                        labels.append([role,name,point])
                continue
            seen=set()
            for candidate in candidates:
                ref,kind,value,point,pins=candidate
                if ref in seen:
                    counts["duplicate_ref_in_tile"]+=1
                    continue
                seen.add(ref)
                distance=math.dist(point,[row["box"][0]+512,row["box"][1]+512])
                identity=(kind,value,tuple(sorted(n for n,_ in pins)))
                predictions[ref].append((identity,distance,candidate))
    parts=[]
    conflicts=[]
    for ref,choices in predictions.items():
        support=Counter(kind for kind,_,_ in choices)
        if len(support)>1:
            conflicts.append(ref)
        best=min(choices,key=lambda item:(-support[item[0]],item[1]))
        parts.append(best[-1])
    return dict(parts=parts,labels=labels,counts=counts,conflicts=conflicts)


def connect_discrete(result,tiles):
    """Union only learned DFHP proposals, joining overlapping observations at common locations."""
    from dfhp import Union
    from scipy.spatial import cKDTree
    uf=Union()
    nodes=[]
    groups=[]
    for k,row in enumerate(tiles):
        for x,y,prob,kind,ident in row["nodes"]:
            if kind in (0,1,2,5):
                nodes.append([x,y])
                groups.append((k,ident))
    tree=cKDTree(np.asarray(nodes).reshape(-1,2))
    for i,j in tree.query_pairs(6.):
        if groups[i][0]!=groups[j][0]:
            uf.join(groups[i],groups[j])
    def associate(point,key):
        d,i=tree.query(point)
        if d<=14:
            uf.join(key,groups[i])
    for ref,_,_,_,pins in result["parts"]:
        for pin,point in pins:
            associate(point,("pin",ref,pin))
    for role,name,point in result["labels"]:
        associate(point,("named",name))
    names=defaultdict(set)
    for role,name,_ in result["labels"]:
        names[uf.find(("named",name))].add(name)
    result["name_conflicts"]=[sorted(group) for group in names.values() if len(group)>1]
    assigned={}
    netlist=[]
    for ref,kind,value,_,pins in result["parts"]:
        terms=[]
        for pin,point in pins:
            group=uf.find(("pin",ref,pin))
            if group not in assigned:
                assigned[group]=next(iter(names[group])) if len(names[group])==1 else f"#{len(assigned)+1}"
            terms.append([pin,assigned[group]])
        netlist.append([ref,kind,value,terms])
    result["netlist"]=netlist


def assemble(release,external,output):
    assemble_images(release,development_images(external),output)


def assemble_images(release,files,output):
    protocol=read(output/"runtime.json")
    if settings(release,files)!=protocol:
        raise ValueError("Incorrect tile metadata")
    for key,path in files.items():
        with Image.open(path) as image:
            boxes=grid_boxes(image)
        rows=[]
        for i,box in enumerate(boxes):
            tile=read(output/key/f"{i:03d}.json")
            if tile["box"]!=box or tile["id"]!=key or tile["weights"]!=protocol["checkpoint"]:
                raise ValueError("Inconsistent tile")
            rows.append(tile)
        parts=collect(rows)
        # Preserve the original point-only assembly as an ablation, using the
        # exact same tile predictions as the seam-aware map assembly.
        from wire_plane import connect, assemble as trace
        discrete=dict(parts)
        connect_discrete(discrete,rows)
        save(output/key/"points.json",discrete)
        connect(parts,rows,output/key)
        save(output/key/"assembly.json",parts)
        if "fine_geometry" in read(release/"release.json")["spec"]:
            fine=collect(rows)
            probability,support=connect(fine,rows,output/key,refined=True)
            save(output/key/"assembly4.json",fine)
            if "pointer" in protocol:
                localized = [dict(r,**{k:pointer_decode.decoded(r[k]) for k in PROMPTS}) for r in rows]
                combined = collect(localized)
                trace(combined,probability,support)
                combined["pointer_status"] = Counter(r[k]["pointer"]["status"] for r in rows for k in PROMPTS)
                save(output/key/"assembly4-pointer.json",combined)


def read_page(release,image,output,batch):
    """Run the same image-only tile pipeline on a user-supplied raster."""
    files={"page":image}
    predict_images(release,files,output,batch)
    assemble_images(release,files,output)
    protocol=read(output/"runtime.json")
    refinement=read(release/"release.json")["spec"].get("fine_geometry",{})
    variant="assembly4" if refinement else "assembly"
    if "pointer" in protocol:
        variant="assembly4-pointer"
    result=read(output/"page"/(variant+".json"))
    report=dict(checkpoint=protocol["checkpoint"],image=protocol["images"]["page"],
                method=variant,manual_review_required=True,**result)
    save(output/"review.json",report)
    print(output/"review.json","parts",len(result["parts"]),"conflicts",len(result["conflicts"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("predict","assemble","read"))
    parser.add_argument("release",type=Path)
    parser.add_argument("external",type=Path,help="Input image in read mode, frozen external set otherwise")
    parser.add_argument("output",type=Path)
    parser.add_argument("--batch",type=int,default=10)
    args=parser.parse_args()
    if args.mode=="read":
        read_page(args.release,args.external,args.output,args.batch)
    elif args.mode=="predict":
        predict(args.release,args.external,args.output,args.batch)
    else:
        assemble(args.release,args.external,args.output)
