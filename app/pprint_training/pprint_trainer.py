"""V8.2 TopologyCNN technical smoke test. Not a scientific OOF trainer."""
import io, random
import numpy as np
import torch
from torch import nn

CHANNELS=('obs','norm','mask','depth','horizontal','vertical','compact','preserve','remove','ambiguous','edge')
SEED=42
class TopologyCNN(nn.Module):
    def __init__(self,nc=11):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(nc,24,3,padding=1),nn.ReLU(),nn.BatchNorm2d(24),nn.MaxPool2d(2),nn.Conv2d(24,48,3,padding=1),nn.ReLU(),nn.BatchNorm2d(48),nn.MaxPool2d(2),nn.Conv2d(48,64,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1))
        self.head=nn.Linear(64,2)
    def forward(self,x):return self.head(self.net(x).flatten(1))

def patches(arrays,ys,xs):
    """Exact Notebook 28 patch normalization; bounded batch only."""
    out=np.empty((len(ys),11,33,33),np.float32)
    for channel,k in enumerate(CHANNELS):
        a=np.asarray(arrays[k],dtype=np.float32)
        if k in ('obs','norm'):a/=np.float32(255)
        a=np.pad(a,16,mode='reflect')
        for j,(y,x) in enumerate(zip(ys,xs)):
            out[j,channel]=a[int(y):int(y)+33,int(x):int(x)+33]
    if not np.isfinite(out).all():raise ValueError('Non-finite patches')
    return out

def smoke(arrays,examples,steps=2,batch=16):
    """Small CPU/GPU fitting and checkpoint replay; NOT validation accuracy."""
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    if not 1<=steps<=3 or not 2<=batch<=32:raise ValueError('Smoke limits exceeded')
    labels=examples['label'].to_numpy(np.int64)
    if set(np.unique(labels))!={0,1}:raise ValueError('Both supervised classes required')
    x=torch.from_numpy(patches(arrays,examples.y.to_numpy(),examples.x.to_numpy())).to(device)
    y=torch.tensor(labels,device=device)
    model=TopologyCNN().to(device)
    counts=np.bincount(labels,minlength=2)
    weights=torch.tensor(counts.sum()/np.maximum(counts,1),dtype=torch.float32,device=device)
    loss_fn=nn.CrossEntropyLoss(weight=weights)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    history=[]
    for _ in range(steps):
        model.train();opt.zero_grad(set_to_none=True)
        loss=loss_fn(model(x),y);loss.backward();opt.step()
        history.append(float(loss.detach().cpu()))
    model.eval()
    with torch.no_grad():before=model(x).detach().cpu().numpy()
    stream=io.BytesIO();torch.save(model.state_dict(),stream);raw=stream.getvalue()
    clone=TopologyCNN().to(device)
    clone.load_state_dict(torch.load(io.BytesIO(raw),map_location=device,weights_only=True));clone.eval()
    with torch.no_grad():after=clone(x).detach().cpu().numpy()
    if not np.array_equal(before,after):raise RuntimeError('Checkpoint replay mismatch')
    return raw,{'device':device,'steps':steps,'batch_samples':len(labels),'loss_history':history,'checkpoint_replay_exact':True,'scientific_validation':False}
