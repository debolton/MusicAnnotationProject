"""V8.2-style 11-channel CNN and technical training utilities."""
import io,random
from contextlib import nullcontext
from .pprint_cpu_prefetch import prefetch_cpu_batches
from .pprint_persistent_cache import load_or_build
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
CHANNELS=('obs','norm','mask','depth','horizontal','vertical','compact','preserve','remove','ambiguous','edge')
class TopologyCNN(nn.Module):
 def __init__(self):
  super().__init__()
  self.net=nn.Sequential(nn.Conv2d(11,24,3,padding=1),nn.ReLU(),nn.BatchNorm2d(24),nn.MaxPool2d(2),nn.Conv2d(24,48,3,padding=1),nn.ReLU(),nn.BatchNorm2d(48),nn.MaxPool2d(2),nn.Conv2d(48,64,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1))
  self.head=nn.Linear(64,2)
 def forward(self,x):return self.head(self.net(x).flatten(1))
def padded(arrays):
 result={}
 for k in CHANNELS:
  a=np.asarray(arrays[k],np.float32)
  if k in ('obs','norm'):a=a/np.float32(255)
  result[k]=np.pad(a,16,mode='reflect')
 return result
def patches(arrays,ys,xs):
 ys=np.asarray(ys,dtype=np.intp);xs=np.asarray(xs,dtype=np.intp)
 out=np.empty((len(ys),11,33,33),np.float32)
 if len(ys)==0:return torch.from_numpy(out)
 for i,k in enumerate(CHANNELS):
  a=arrays[k]
  if np.any(ys<0) or np.any(xs<0) or np.any(ys+33>a.shape[0]) or np.any(xs+33>a.shape[1]):
   raise ValueError('Patch coordinate outside padded page')
  # Vectorised gather over the bounded batch; avoids Python's per-pixel-centre loop.
  out[:,i]=a[ys[:,None,None]+np.arange(33)[None,:,None],xs[:,None,None]+np.arange(33)[None,None,:]]
 if not np.isfinite(out).all():raise ValueError('Nonfinite patch')
 return torch.from_numpy(out)
def seed():
 random.seed(42);np.random.seed(42);torch.manual_seed(42)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
class IndexDataset(Dataset):
 def __init__(self,frame):
  self.frame=frame.reset_index(drop=True)
  self.ds=self.frame.dataset_id.to_numpy();self.pg=self.frame.page.to_numpy()
  self.ys=self.frame.y.to_numpy(np.int32);self.xs=self.frame.x.to_numpy(np.int32)
  self.labels=self.frame.label.to_numpy(np.int64)
 def __len__(self):return len(self.labels)
 def __getitem__(self,i):return int(i)

def batch_collator(dataset,provider,cache_enabled=False,cache_upload=False,cache_event=None):
 def collate(indices):
  indices=np.asarray(indices,dtype=np.intp)
  out=torch.empty((len(indices),11,33,33),dtype=torch.float32)
  grouped={}
  for j,i in enumerate(indices):grouped.setdefault((dataset.ds[i],dataset.pg[i]),[]).append((j,i))
  for (ds,page),items in grouped.items():
   pos=np.asarray([j for j,i in items],dtype=np.intp)
   src=np.asarray([i for j,i in items],dtype=np.intp)
   out[pos]=provider.get_patches(ds,page,dataset.ys[src],dataset.xs[src]) if hasattr(provider,'get_patches') else patches(provider(ds,page),dataset.ys[src],dataset.xs[src])
  return out,torch.from_numpy(dataset.labels[indices].copy())
 return collate

class PageBatchSampler:
 """One pass through each training row per epoch, grouped by page.

 Shuffling is seeded and reproducible. Page locality changes SGD ordering,
 so this is a new development training configuration, not a bitwise replay.
 """
 def __init__(self,dataset,batch_size,seed=42):
  if batch_size<=0:raise ValueError('batch_size must be positive')
  self.batch_size=int(batch_size);self.seed=int(seed);self.epoch=0
  groups={}
  for i,(ds,page) in enumerate(zip(dataset.ds,dataset.pg)):
   groups.setdefault((str(ds),str(page)),[]).append(i)
  self.groups=tuple(np.asarray(v,dtype=np.int64) for v in groups.values())
  self.length=sum((len(v)+self.batch_size-1)//self.batch_size for v in self.groups)
 def __len__(self):return self.length
 def __iter__(self):
  rng=np.random.default_rng(self.seed+self.epoch)
  self.epoch+=1
  for gi in rng.permutation(len(self.groups)):
   group=self.groups[int(gi)]
   order=rng.permutation(group)
   for start in range(0,len(order),self.batch_size):
    yield order[start:start+self.batch_size].tolist()

def train_fold(
    frame, provider, device, epochs, batch,
    on_epoch=None,
    on_batch=None,
    gpu_guard=None,
    cache_enabled=False,
    cache_upload=False,
    cache_event=None
):
 seed();dataset=IndexDataset(frame);counts=np.bincount(dataset.labels,minlength=2)
 if np.any(counts==0):raise ValueError('Training fold lacks class')
 model=TopologyCNN().to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
 weight=torch.tensor(counts.sum()/counts,dtype=torch.float32,device=device)
 loss_fn=nn.CrossEntropyLoss(weight=weight)
 sampler=PageBatchSampler(dataset,batch,seed=42)
 loader=DataLoader(dataset,batch_sampler=sampler,num_workers=0,
                   collate_fn=batch_collator(dataset,provider,cache_enabled,cache_upload,cache_event),pin_memory=False)
 history=[]
 for epoch in range(epochs):
  model.train();total=0.;done=0
  if on_batch:on_batch(epoch+1,0,len(loader),'preparing_batches')
  with prefetch_cpu_batches(loader,max_prefetch=1) as prepared:
   for step,(x,y) in enumerate(prepared,1):
    if on_batch and step==1:on_batch(epoch+1,0,len(loader),'gpu_training')
    with (gpu_guard() if gpu_guard else nullcontext()):
     x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
     opt.zero_grad(set_to_none=True);loss=loss_fn(model(x),y);loss.backward();opt.step()
    total+=float(loss.detach().cpu())*len(y);done+=len(y)
    if on_batch and (step==1 or step%10==0 or step==len(loader)):
     on_batch(epoch+1,step,len(loader),'gpu_training')
  history.append({'epoch':epoch+1,'mean_loss':total/done})
  if on_epoch:on_epoch(epoch+1,history[-1]['mean_loss'])
 return model,history

def predict(model,frame,provider,device,batch,on_batch=None,gpu_guard=None,cache_enabled=False,cache_upload=False,cache_event=None):
 model.eval();scores=[];frame=frame.reset_index(drop=True)
 with torch.no_grad():
  for start in range(0,len(frame),batch):
   q=frame.iloc[start:start+batch];result=np.empty(len(q),np.float64)
   for (ds,page),g in q.groupby(['dataset_id','page'],sort=False):
    x=provider.get_patches(ds,page,g.y.to_numpy(),g.x.to_numpy()) if hasattr(provider,'get_patches') else patches(provider(ds,page),g.y.to_numpy(),g.x.to_numpy())
    with (gpu_guard() if gpu_guard else nullcontext()):
     vals=torch.softmax(model(x.to(device)),1)[:,1].cpu().numpy()
    result[g.index.to_numpy()-start]=vals
   if not np.isfinite(result).all():raise RuntimeError('Non-finite model predictions')
   scores.extend(result.tolist())
   if on_batch:on_batch(min(start+len(q),len(frame)),len(frame))
 return np.asarray(scores)
def save_model(model):
 b=io.BytesIO();torch.save(model.cpu().state_dict(),b);return b.getvalue()
def smoke(arrays,frame):
 seed();a=padded(arrays);x=patches(a,frame.y.to_numpy(),frame.x.to_numpy());y=torch.tensor(frame.label.to_numpy(np.int64))
 model=TopologyCNN();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);losses=[]
 for _ in range(2):
  model.train();opt.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(model(x),y);loss.backward();opt.step();losses.append(float(loss.detach()))
 model.eval()
 with torch.no_grad():before=model(x).numpy()
 raw=save_model(model);clone=TopologyCNN();clone.load_state_dict(torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True));clone.eval()
 with torch.no_grad():after=clone(x).numpy()
 if not np.array_equal(before,after):raise RuntimeError('Checkpoint replay failed')
 return raw,{'device':'cpu','steps':2,'batch_samples':len(frame),'loss_history':losses,'checkpoint_replay_exact':True,'scientific_validation':False}
