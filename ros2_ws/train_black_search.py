"""Offline V2 training. Never use the gap or later frames to fit the weights."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from black_search import attributes, patches
from check_black_cv import DATA, HERE, dataset, load


def collect(r):
    if 'gt' in r:
        gt=np.array([q[1:] for q in r['gt'] if q[0]==2],np.float32).reshape(-1,4)
    else:
        gt=[]
        path=(DATA/r['path'].replace('images/','labels/')).with_suffix('.txt')
        for s in path.read_text(encoding='utf-8-sig').splitlines():
            k,x,y,w,h=map(float,s.split())
            if k==2:
                gt.append([(x-w/2)*640,(y-h/2)*480,(x+w/2)*640,(y+h/2)*480])
        gt=np.array(gt,np.float32).reshape(-1,4)
    boxes,crops=patches(load(r))
    labels=np.zeros((len(boxes),5),np.float32)
    if len(gt) and len(boxes):
        lo=boxes[:,:2]
        wh=boxes[:,2:]
        center=lo+wh*.5
        gsize=gt[:,2:]-gt[:,:2]
        gc=gt[:,:2]+gsize*.5
        common=(np.minimum((lo+wh)[:,None],gt[None,:,2:])-np.maximum(lo[:,None],gt[None,:,:2])).clip(0).prod(2)
        overlaps=common/(wh.prod(1)[:,None]+gsize.prod(1)[None]-common)
        ids=overlaps.argmax(1)
        labels[:,0]=overlaps.max(1)
        labels[:,1:3]=(gc[ids]-center)/wh
        labels[:,3:]=np.log(gsize[ids]/wh)
    return crops,labels


def prepare():
    cv2.setNumThreads(1)
    records=dataset()
    train=[dict(path=Path(name).as_posix()) for name in
           (DATA/'b3_train.txt').read_text(encoding='utf-8-sig').splitlines()
           if 'WIN_20261120' in name or int(Path(name).stem.split('_')[-1])%5==0]
    assert not {Path(r['path']).stem.split('_Pro_')[0] for r in train} & {r['clip'] for r in records}
    dev=[]
    for clip in sorted(set(r['clip'] for r in records)):
        rows=sorted([r for r in records if r['clip']==clip],key=lambda r:Path(r['path']).name)
        dev.extend(r for i,r in enumerate(rows) if i/len(rows)<.45)
    assert (len(train),len(dev))==(5110,1155)
    with ThreadPoolExecutor(6) as pool:
        return tuple(np.concatenate(v) for v in zip(*pool.map(collect,train+dev)))


def train(x,y):
    import torch
    from torch import nn
    # Ignore ambiguous proposals. One logit and four centre/size corrections.
    torch.manual_seed(50)
    torch.set_num_threads(3)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    keep=(y[:,0]<.12)|(y[:,0]>=.29)
    x=torch.from_numpy(attributes(x[keep])).to(device)
    y=torch.from_numpy(y[keep]).to(device)
    print(x.shape,(y[:,0]>=.29).sum(),device,flush=True)
    model=nn.Sequential(nn.Linear(576,80),nn.ReLU(),nn.Linear(80,32),nn.ReLU(),nn.Linear(32,5)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    for epoch in range(42):
        if epoch==33:opt.param_groups[0]['lr']=.0007
        for batch in torch.randperm(len(x),device=device).split(4096):
            xb=x[batch]
            yb=y[batch]
            if torch.rand(1).item()<.5:
                xb[:,:144]=xb[:,:144].view(-1,12,12).flip(2).flatten(1)
                xb[:,144:]=xb[:,144:].view(-1,12,12,3).flip(2).flatten(1)
                yb[:,1]*=-1
            xb[:,144:]+=.10*torch.randn(len(xb),1,device=device)
            xb[:,:144]*=(.72+.42*torch.rand(len(xb),1,device=device))
            xb+=.06*torch.randn_like(xb)
            out=model(xb)
            pos=(yb[:,0]>=.29).float()
            err=nn.functional.smooth_l1_loss(out[:,1:],yb[:,1:],reduction='none',beta=.12).sum(1)
            loss=nn.functional.binary_cross_entropy_with_logits(out[:,0],pos,weight=1+2*pos)+5*(err*pos).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch%5==4:print(epoch,loss.item(),flush=True)
    arrays={k:v.detach().cpu().numpy().T.copy() for k,v in model.named_parameters()}
    np.savez(HERE/'black_cv_v2.npz',**arrays)


if __name__=='__main__':
    train(*prepare())
