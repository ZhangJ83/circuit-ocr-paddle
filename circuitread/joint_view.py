"""Independent high-resolution visual tokens. Legacy views are kept for controls."""
import torch

from model import sized


def feedback(model, graph, strength=.1):
    """Pass predicted relations back to the decoder. No labels enter this path."""
    idx = (graph["kind"]==0).nonzero().flatten()
    if len(idx)>128:
        idx = idx[graph["confidence"][idx].topk(128).indices]
    all_pins = (graph["kind"]==0).nonzero().flatten()
    features = model.pair.features(graph)[torch.searchsorted(all_pins,idx)]
    count = len(idx)
    i,j = torch.triu_indices(count,count,1,device=idx.device)
    logits = torch.cat([model.pair(features[a],features[b])
                        for a,b in zip(i.split(1536),j.split(1536),strict=True)])
    with torch.autocast(device_type=idx.device.type,enabled=False):
        upper = logits.float().new_zeros((count,count)).index_put((i,j),logits.float().sigmoid())
        weights = graph["confidence"][idx].float()
        pair = (upper+upper.T)*weights[None,:]
        message = pair @ graph["nodes"][idx].float()/(1+pair.sum(1,keepdim=True))
        delta = strength*weights[:,None]*message
        return graph["states"].index_add(0,idx,delta.to(graph["states"].dtype))


def tile_indices(loc, box, image_size, grid):
    left,top,right,bottom = box
    width,height = grid
    x = (2*(loc%35)+1)*(right-left)+70*left
    y = (2*(loc//35)+1)*(bottom-top)+70*top
    return (y*height//(70*image_size[1]))*width + x*width//(70*image_size[0])


def blend(inputs, views, size):
    """Fuse projected features by their global spatial position before decoding."""
    visual = inputs["visual"]
    w,h = inputs["w"]//2,inputs["h"]//2
    indices = inputs.get("visual_idx")
    if indices is None:
        indices = torch.arange(len(visual),device=visual.device)
    total = visual.new_zeros((w*h, visual.size(-1)),dtype=torch.float32)
    count = total.new_zeros(w*h)
    for local,loc,box in views:
        if loc is None:
            loc = torch.arange(len(local),device=visual.device)
        ids = tile_indices(loc,box,size,(w,h))
        total = total.index_add(0,ids,local.float())
        count.index_add_(0,ids,count.new_ones(len(ids)))
    full = total.new_zeros(total.shape).index_copy(0,indices,visual.float())
    present = torch.zeros_like(count,dtype=torch.bool)
    present[indices] = True
    positions = (present | (count>0)).nonzero().flatten()
    alpha = torch.where(present,(count>0).float()*.25,1.)[:,None]
    combined = (1-alpha)*full + alpha*(total/count.clamp_min(1)[:,None])
    inputs.update(visual=combined[positions].to(visual.dtype),visual_idx=positions)


def origins(length):
    return sorted(set(range(0,length-1024+1,768)) | {max(length-1024,0)})


def legacy_view(model, image, *, pin_feedback=False):
    inputs,graph = model.streams(sized(image,1280))
    if pin_feedback:
        inputs["topo"] = model.resampler(feedback(model,graph))
    if min(image.size) < 1024:
        return inputs
    def subviews():
        for left in origins(image.width):
            for top in origins(image.height):
                box = [left,top,left+1024,top+1024]
                tile = sized(image.crop(box),1280)
                _,local,h,w,indices = model._encode_page(tile,True,None)
                if (h,w)!=(70,70):
                    raise ValueError("Tile resolution changed")
                yield local,indices,box
    blend(inputs,subviews(),image.size)
    return inputs


def detail_box(image):
    """Pick the densest regular block using pixels only, consistently in train and eval."""
    import numpy as np
    from PIL import Image

    if min(image.size)<1024:
        raise ValueError("The detail view needs a 1024-pixel square")
    gray = np.asarray(image.convert("L").resize((image.width//4,image.height//4),Image.Resampling.BOX))
    # Variance over small cells is insensitive to hue and flat page backgrounds.
    candidates = []
    for x in origins(image.width):
        for y in origins(image.height):
            block = gray[y//4:y//4+256,x//4:x//4+256]
            energy = block.reshape(32,8,32,8).std((1,3))
            candidates.append((float(np.log1p(energy).sum()),x,y))
    _,x,y = max(candidates)
    return [x,y,x+1024,y+1024]


def append_detail(inputs, local, indices, topo, box, size):
    """Assign distinct fine-grid positions without pooling local or global tokens."""
    device = local.device
    width,height = [(side*35+1023)//1024 for side in size]
    w,h = inputs["w"]//2,inputs["h"]//2
    page = inputs.get("visual_idx")
    if page is None:
        page = torch.arange(len(inputs["visual"]),device=device)
    xpos = ((page%w*2+1)*width)//(2*w)
    ypos = ((page//w*2+1)*height)//(2*h)
    if indices is None:
        indices = torch.arange(len(local),device=device)
    detail = tile_indices(indices,box,size,(width,height))
    inputs.update(visual=torch.cat((inputs["visual"],local),0),
                  visual_idx=torch.cat((ypos*width+xpos,detail),0),
                  h=height*2,w=width*2,topo=torch.cat((inputs["topo"],topo),1))


def joint_view(model, image):
    inputs,_ = model.streams(sized(image,1280))
    if min(image.size)>=1024:
        box = detail_box(image)
        detail,_ = model.streams(sized(image.crop(box),1280))
        if (detail["h"],detail["w"])!=(70,70):
            raise ValueError("Unexpected high-resolution grid")
        append_detail(inputs,detail["visual"],detail.get("visual_idx"),detail["topo"],box,image.size)
    return inputs
