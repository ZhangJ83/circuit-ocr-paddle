"""Stitch predicted topology maps in image coordinates before tracing physical paths."""
from collections import defaultdict
from pathlib import Path
import math

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from dfhp import Union


# Landscape and portrait pages share one origin. This grid interpolates the
# existing evidence and does not claim a four-pixel detector resolution.
STEP = 4
RAMP = 128
THRESHOLD = .5


def fuse(tiles,folder,*,refined=False):
    width,height=tiles[0]["size"]
    dims=math.ceil(height/STEP),math.ceil(width/STEP)
    total=np.zeros((6,*dims),np.float32)
    denominator=np.zeros(dims,np.float32)
    support=np.zeros(dims,np.uint8)
    def positions(length,actual,low,high,n):
        midpoints=np.minimum((np.arange(length,dtype=np.float32)+.5)*STEP,actual-.5)
        valid=np.flatnonzero((midpoints>=low)&(midpoints<high))
        values=midpoints[valid]
        weights=np.clip(np.minimum(values-low,high-values)/RAMP,.04,1)
        return slice(valid[0],valid[-1]+1), (values-low)*n/(high-low)-.5, weights
    for tile in tiles:
        if tile["size"]!=tiles[0]["size"]:
            raise ValueError("Mismatched map size")
        path=folder/f"{tile['index']:03d}.npz"
        with np.load(path,allow_pickle=False) as source:
            prob=source["fine" if refined else "prob"].astype(np.float32)
        if (prob.shape[0]!=6 or not np.isfinite(prob).all() or prob.min()<0 or prob.max()>1):
            raise ValueError("Invalid topology map")
        x,y,r,b=tile["box"]
        ys,py,wy=positions(dims[0],height,y,b,prob.shape[1])
        xs,px,wx=positions(dims[1],width,x,r,prob.shape[2])
        coordinates=np.meshgrid(py,px,indexing="ij")
        weights=wy[:,None]*wx[None,:]
        for channel in range(6):
            values=ndimage.map_coordinates(prob[channel],coordinates,order=1,mode="nearest",prefilter=False)
            total[channel,ys,xs]+=values*weights
        denominator[ys,xs]+=weights
        support[ys,xs]+=1
    if (denominator<=0).any():
        raise ValueError("An image strip has no map coverage")
    total/=denominator[None]
    return total,support


def thin(binary):
    """Zhang-Suen thinning of the learned wire mask. Do not fill open circuits."""
    img=np.pad(binary.astype(np.uint8),1)
    center=img[1:-1,1:-1]
    neighbors=(img[:-2,1:-1],img[:-2,2:],img[1:-1,2:],img[2:,2:],
               img[2:,1:-1],img[2:,:-2],img[1:-1,:-2],img[:-2,:-2])
    n,_,e,_,s,_,w,_=neighbors
    while True:
        changed=0
        for phase in (0,1):
            count=sum(neighbors)
            turns=sum((1-a)*b for a,b in zip(neighbors,neighbors[1:]+neighbors[:1]))
            if phase==0:
                guard=(n*e*s==0)&(e*s*w==0)
            else:
                guard=(n*e*w==0)&(n*s*w==0)
            erase=(center>0)&(count>=2)&(count<=6)&(turns==1)&guard
            changed+=int(erase.sum())
            center[erase]=0
        if not changed:
            return center.astype(bool)


def crossing_centers(skeleton,prob):
    # A point with four distinct arms is a crossover unless there is stronger
    # evidence for a solid junction. The crossing and junction maps are separate.
    padded=np.pad(skeleton.astype(np.uint8),1)
    ns=(padded[:-2,1:-1],padded[:-2,2:],padded[1:-1,2:],padded[2:,2:],
        padded[2:,1:-1],padded[2:,:-2],padded[1:-1,:-2],padded[:-2,:-2])
    arms=sum((1-a)*b for a,b in zip(ns,ns[1:]+ns[:1]))
    mapped=ndimage.maximum_filter(prob[3],size=5)
    junction=ndimage.maximum_filter(prob[2],size=5)
    candidates=skeleton & ((arms>=4)|((arms>=3)&(mapped>=THRESHOLD)))
    candidates &= (junction<THRESHOLD)|(mapped>junction)
    result=[]
    for y,x in np.argwhere(candidates):
        if x<3 or y<3 or x>=skeleton.shape[1]-3 or y>=skeleton.shape[0]-3:
            continue
        crop=skeleton[y-3:y+4,x-3:x+4]
        if not all(group.any() for group in (crop[0,1:-1],crop[-1,1:-1],crop[1:-1,0],crop[1:-1,-1])):
            continue
        if all(max(abs(y-a),abs(x-b))>4 for a,b in result):
            result.append((int(y),int(x)))
    return result


def paths(prob):
    skeleton=thin(prob[4]>=THRESHOLD)
    cross=crossing_centers(skeleton,prob)
    for y,x in cross:
        skeleton[y-1:y+2,x-1:x+2]=False
    segments,count=ndimage.label(skeleton,structure=np.ones((3,3),np.uint8))
    uf=Union()
    for y,x in cross:
        # Reconnect only opposite directions across a non-junction crossing.
        for dy,dx in ((1,0),(0,1)):
            sides=[]
            for sign in (-1,1):
                choices=[segments[y+dy*2*sign+dx*k,x+dx*2*sign+dy*k] for k in (0,-1,1)]
                sides.append(next((int(value) for value in choices if value),None))
            if all(sides):
                uf.join(*sides)
    roots=np.array([uf.find(i) for i in range(count+1)],dtype=np.int32)
    return roots[segments],cross


def assemble(result,prob,support):
    components,cross=paths(prob)
    yy,xx=np.nonzero(components)
    points=np.stack((xx,yy),axis=1)
    centers=(points+.5)*STEP
    tree=cKDTree(centers)
    group=Union()
    matched=0
    def attach(xy,key):
        nonlocal matched
        distance,idx=tree.query(xy)
        if distance<=14:
            line=int(components[yy[idx],xx[idx]])
            group.join(key,("path",line))
            matched+=1
    for ref,_,_,_,pins in result["parts"]:
        for number,xy in pins:
            attach(xy,("pin",ref,number))
    for role,text,xy in result["labels"]:
        attach(xy,("label",text))
    by_path=defaultdict(set)
    for role,text,_ in result["labels"]:
        by_path[group.find(("label",text))].add(text)
    names={}
    reserved={name for _,name,_ in result["labels"]}
    current=1
    netlist=[]
    for ref,kind,value,_,pins in result["parts"]:
        terminals=[]
        for number,point in pins:
            identity=group.find(("pin",ref,number))
            if identity not in names:
                if len(by_path[identity])==1:
                    names[identity]=next(iter(by_path[identity]))
                else:
                    while f"#{current}" in reserved:
                        current+=1
                    names[identity]=f"#{current}"
                    current+=1
            terminals.append([number,names[identity]])
        netlist.append([ref,kind,value,terminals])
    result.update(netlist=netlist,name_conflicts=[sorted(v) for v in by_path.values() if len(v)>1],
                  diagnostics=dict(step=STEP,wire_mask_cells=int((prob[4]>=THRESHOLD).sum()),
                      path_cells=len(points),overlap_path_cells=int((support[yy,xx]>1).sum()),
                      predicted_crossings=len(cross),attached=matched,
                      proposed=sum(len(row[-1]) for row in result["parts"])+len(result["labels"])))
    return components


def connect(result,tiles,folder,*,refined=False):
    prob,support=fuse(tiles,folder,refined=refined)
    paths_map=assemble(result,prob,support)
    path=folder/("plane4.npz" if refined else "plane.npz")
    np.savez_compressed(path,prob=prob.astype(np.float16),support=support,paths=paths_map)
    return prob,support

