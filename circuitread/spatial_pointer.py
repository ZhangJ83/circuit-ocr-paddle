"""Ground a generated pin or label in a visual patch before its coordinate digits."""
import math
import torch
from torch import nn
from torch.nn import functional as F


POINTER_WEIGHT = .12


def positional_features(height,width,device):
    x = (torch.arange(width,device=device,dtype=torch.float32)+.5)/width
    y = (torch.arange(height,device=device,dtype=torch.float32)+.5)/height
    yy,xx = torch.meshgrid(y,x,indexing="ij")
    freq = torch.arange(1,9,device=device,dtype=torch.float32)*math.pi
    phase = torch.stack((xx,yy),-1).reshape(-1,2,1)*freq
    return torch.cat((phase.sin(),phase.cos()),-1).reshape(-1,32)


class SpatialPointer(nn.Module):
    """Use a visual key at every patch and an autoregressive query at each location."""
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024,128,bias=False))
        self.role = nn.Embedding(3,128)
        self.visual = nn.Sequential(nn.LayerNorm(1152),nn.Linear(1152,128,bias=False))
        self.geometry = nn.Linear(256,128,bias=False)
        self.position = nn.Linear(32,128,bias=False)
        self.norm = nn.LayerNorm(128)
        self.offset = nn.Sequential(nn.Linear(256,64),nn.SiLU(),nn.Linear(64,2))

    def key_grid(self,patches,features):
        h,w = features.shape[:2]
        if patches.shape!=(h*w,1152):
            raise ValueError("Incompatible visual grid")
        visual = self.visual(patches)
        geometry = self.geometry(features.reshape(-1,256))
        location = self.position(positional_features(h,w,patches.device))
        return self.norm(visual+geometry+location).reshape(h,w,-1)

    def match(self,hidden,indices,roles,grid):
        if not indices or len(indices)!=len(roles):
            raise ValueError("Missing coordinate queries")
        types = {0:0,5:1,6:2}
        labels = torch.tensor([types[r] for r in roles],device=hidden.device)
        times = torch.as_tensor(indices,device=hidden.device,dtype=torch.long)
        q = self.query(hidden.index_select(0,times))+self.role(labels)
        keys = grid.flatten(0,1)
        scores = (q@keys.T).float()/math.sqrt(keys.shape[-1])
        return scores,q,keys

    def forward(self,hidden,indices,roles,patches,features):
        return self.match(hidden,indices,roles,self.key_grid(patches,features))

    def shifts(self,q,keys,cells):
        chosen=keys.index_select(0,cells)
        return .5*self.offset(torch.cat((chosen,q),dim=-1)).float().tanh()

    def loss(self,hidden,queries,patches,features):
        if not queries["indices"]:
            return hidden.new_zeros((),dtype=torch.float32)
        h,w = features.shape[:2]
        scores,q,keys = self(hidden,queries["indices"],queries["roles"],patches,features)
        points=scores.new_tensor(queries["points"])/1000.
        pos=points.clamp(0,1-1.e-6)*scores.new_tensor((w,h))
        xy=pos.long()
        ids=xy[:,1]*w+xy[:,0]
        classification=F.cross_entropy(scores,ids)
        delta=pos-xy.float()-.5
        regression=F.smooth_l1_loss(self.shifts(q,keys,ids),delta,beta=.15)
        return classification+2*regression

    @torch.no_grad()
    def predict(self,hidden,indices,roles,patches,features):
        return self.locate(hidden,indices,roles,self.key_grid(patches,features))

    @torch.no_grad()
    def locate(self,hidden,indices,roles,grid):
        h,w=grid.shape[:2]
        scores,q,keys=self.match(hidden,indices,roles,grid)
        confidence,ids=scores.softmax(-1).max(-1)
        xy=torch.stack((ids%w,ids//w),-1).float()+.5
        points=(xy+self.shifts(q,keys,ids))*scores.new_tensor((1000/w,1000/h))
        return points.round().long().tolist(),confidence.tolist()


def replace_coordinates(task,records,locations):
    """Update only coordinate arrays. Never change or synthesize electrical identities."""
    points=iter(locations)
    if task=="component":
        parts=[]
        for ref,kind,value,_,pins in records:
            center=next(points)
            terms=[[name,next(points)] for name,_ in pins]
            parts.append([ref,kind,value,center,terms])
    elif task=="attachment":
        parts=[[role,name,next(points)] for role,name,_ in records]
    elif task=="device":
        ref,kind,value,pins=records
        parts=[ref,kind,value,[[name,*next(points)] for name,_,_ in pins]]
    else:
        raise ValueError("Unknown pointer task")
    if next(points,None) is not None:
        raise ValueError("Mismatched number of coordinates")
    return parts
