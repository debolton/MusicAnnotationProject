"""V8.2-style 11-channel CNN and technical training utilities."""
import io,random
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
 out=np.empty((len(ys),11,33,33),np.float32)
 for i,k in enumerate(CHANNELS):
  a=arrays[k]
  for j,(y,x) in enumerate(zip(ys,xs)):out[j,i]=a[int(y):int(y)+33,int(x):int(x)+33]
 if not np.isfinite(out).all():raise ValueError('Nonfinite patch')
 return torch.from_numpy(out)
def seed():
 random.seed(42);np.random.seed(42);torch.manual_seed(42)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
class PatchDataset(Dataset):
 def __init__(self,frame,provider):self.frame=frame.reset_index(drop=True);self.provider=provider
 def __len__(self):return len(self.frame)
 def __getitem__(self,i):
  r=self.frame.iloc[i];a=self.provider(r.dataset_id,r.page)
  return patches(a,[r.y],[r.x])[0],int(r.label)
def train_fold(frame,provider,device,epochs,batch,on_epoch=None):
 seed();labels=frame.label.to_numpy(np.int64);counts=np.bincount(labels,minlength=2)
 if min(counts)==0:raise ValueError('Both classes required')
 model=TopologyCNN().to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
 weight=torch.tensor(counts.sum()/counts,dtype=torch.float32,device=device);loss_fn=nn.CrossEntropyLoss(weight=weight)
 loader=DataLoader(PatchDataset(frame,provider),batch_size=batch,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(42));history=[]
 for epoch in range(epochs):
  model.train();total=0.
  for x,y in loader:
   x=x.to(device);y=y.to(device);opt.zero_grad(set_to_none=True);loss=loss_fn(model(x),y);loss.backward();opt.step();total+=float(loss.detach().cpu())*len(y)
  history.append({'epoch':epoch+1,'mean_loss':total/len(frame)})
  if on_epoch:on_epoch(epoch+1,history[-1]['mean_loss'])
 return model,history
def predict(model,frame,provider,device,batch):
 model.eval();scores=[]
 with torch.no_grad():
  for start in range(0,len(frame),batch):
   q=frame.iloc[start:start+batch].reset_index(drop=True);result=np.empty(len(q),np.float64)
   for (ds,page),g in q.groupby(['dataset_id','page'],sort=False):
    a=provider(ds,page);x=patches(a,g.y.to_numpy(),g.x.to_numpy()).to(device)
    vals=torch.softmax(model(x),1)[:,1].cpu().numpy();result[g.index.to_numpy()]=vals
   if not np.isfinite(result).all():raise RuntimeError('Non-finite model predictions')
   scores.extend(result.tolist())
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
