"""Compact V8.2 CNN and bounded patch loader."""
import random, io
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
CHANNELS=('obs','norm','mask','depth','horizontal','vertical','compact','preserve','remove','ambiguous','edge')
SEED=42
class TopologyCNN(nn.Module):
 def __init__(self,nc=11):
  super().__init__();self.net=nn.Sequential(nn.Conv2d(nc,24,3,padding=1),nn.ReLU(),nn.BatchNorm2d(24),nn.MaxPool2d(2),nn.Conv2d(24,48,3,padding=1),nn.ReLU(),nn.BatchNorm2d(48),nn.MaxPool2d(2),nn.Conv2d(48,64,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1));self.head=nn.Linear(64,2)
 def forward(self,x):return self.head(self.net(x).flatten(1))
def padded(arrays):
 result={}
 for key in CHANNELS:
  a=np.asarray(arrays[key],np.float32)
  if key in ('obs','norm'):a=a/255.
  result[key]=np.pad(a,16,mode='reflect')
 return result
def batch_patches(arrays,ys,xs):
 out=np.empty((len(ys),11,33,33),np.float32)
 for c,k in enumerate(CHANNELS):
  a=arrays[k]
  for j,(y,x) in enumerate(zip(ys,xs)):out[j,c]=a[int(y):int(y)+33,int(x):int(x)+33]
 if not np.isfinite(out).all():raise ValueError('Nonfinite patch')
 return torch.from_numpy(out)
class PatchDataset(Dataset):
 def __init__(self,frame,provider):self.frame=frame.reset_index(drop=True);self.provider=provider
 def __len__(self):return len(self.frame)
 def __getitem__(self,i):
  r=self.frame.iloc[i];a=self.provider(r.dataset_id,r.page)
  return batch_patches(a,[r.y],[r.x])[0],int(r.label)
def seed_all(seed=SEED):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False

def train_fold(frame,provider,device,epochs=12,batch=512):
 seed_all();model=TopologyCNN().to(device);labels=frame.label.to_numpy(np.int64);counts=np.bincount(labels,minlength=2)
 if np.any(counts==0):raise ValueError('Both classes required in every training fold')
 weights=torch.tensor(counts.sum()/counts,dtype=torch.float32,device=device);criterion=nn.CrossEntropyLoss(weight=weights)
 opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
 ds=PatchDataset(frame,provider);generator=torch.Generator().manual_seed(SEED)
 loader=DataLoader(ds,batch_size=batch,shuffle=True,num_workers=0,generator=generator)
 hist=[]
 for epoch in range(epochs):
  model.train();loss_sum=0.
  for x,y in loader:
   x=x.to(device);y=y.to(device);opt.zero_grad(set_to_none=True);loss=criterion(model(x),y);loss.backward();opt.step();loss_sum+=float(loss.detach().cpu())*len(y)
  hist.append({'epoch':epoch+1,'mean_loss':loss_sum/len(ds)})
 return model,hist

def predict(model,frame,provider,device,batch=512):
 model.eval();scores=[]
 with torch.no_grad():
  for start in range(0,len(frame),batch):
   q=frame.iloc[start:start+batch].copy();q.index=np.arange(start,start+len(q));x=[]
   for (dataset,page),g in q.groupby(['dataset_id','page'],sort=False):
    a=provider(dataset,page);x.append((g.index.to_numpy(),batch_patches(a,g.y.to_numpy(),g.x.to_numpy())))
   result=np.empty(len(q),np.float64)
   for indices,patch in x:
    vals=torch.softmax(model(patch.to(device)),1)[:,1].cpu().numpy()
    result[indices-start]=vals
   scores.extend(result.tolist())
 return np.asarray(scores,np.float64)

def save_model(model):
 b=io.BytesIO();torch.save(model.cpu().state_dict(),b);return b.getvalue()
