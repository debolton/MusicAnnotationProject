"""V8.2-style 11-channel CNN and technical training utilities."""
import io,random
import os,time,threading
from contextlib import contextmanager, nullcontext
from .pprint_cpu_prefetch import prefetch_cpu_batches
from .pprint_persistent_cache import load_or_build
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from app.training_timing import CudaBatchProfile, CudaLossAccumulator
CHANNELS=('obs','norm','mask','depth','horizontal','vertical','compact','preserve','remove','ambiguous','edge')
@contextmanager
def guarded_gpu(device, gpu_guard, on_sync=None):
 with (gpu_guard() if gpu_guard else nullcontext()):
  try:
   yield
  finally:
   if gpu_guard and str(device).startswith('cuda'):
    started=time.perf_counter();torch.cuda.synchronize(device)
    if on_sync:on_sync(time.perf_counter()-started)

class TopologyCNN(nn.Module):
 def __init__(self):
  super().__init__()
  self.net=nn.Sequential(nn.Conv2d(11,24,3,padding=1),nn.ReLU(),nn.BatchNorm2d(24),nn.MaxPool2d(2),nn.Conv2d(24,48,3,padding=1),nn.ReLU(),nn.BatchNorm2d(48),nn.MaxPool2d(2),nn.Conv2d(48,64,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1))
  self.head=nn.Linear(64,2)
 def forward(self,x):return self.head(self.net(x).flatten(1))
PAD=16
SCALED=('obs','norm')
def padded(arrays):
 result={}
 for k in CHANNELS:
  a=np.asarray(arrays[k],np.float32)
  if k in SCALED:a=a/np.float32(255)
  result[k]=np.pad(a,PAD,mode='reflect')
 return result
def patches(arrays,ys,xs):
 ys=np.asarray(ys,dtype=np.intp);xs=np.asarray(xs,dtype=np.intp)
 out=np.empty((len(ys),11,33,33),np.float32)
 if len(ys)==0:return torch.from_numpy(out)
 for i,k in enumerate(CHANNELS):
  a=arrays[k]
  if np.any(ys<0) or np.any(xs<0) or np.any(ys+33>a.shape[0]) or np.any(xs+33>a.shape[1]):
   raise ValueError('Patch coordinate outside padded page')
  windows=np.lib.stride_tricks.sliding_window_view(a,(33,33))
  out[:,i]=windows[ys,xs]
 if not np.isfinite(out).all():raise ValueError('Nonfinite patch')
 return torch.from_numpy(out)
def gpu_patches(stack,ys,xs):
 """Gather 33x33 windows from a page held on the GPU; values are exact copies of the CPU path."""
 ys=np.asarray(ys,dtype=np.intp);xs=np.asarray(xs,dtype=np.intp)
 if len(ys)==0:return torch.empty((0,11,33,33),dtype=torch.float32,device=stack.device)
 if ys.min()<0 or xs.min()<0 or ys.max()+33>stack.shape[1] or xs.max()+33>stack.shape[2]:
  raise ValueError('Patch coordinate outside padded page')
 offsets=torch.arange(33,device=stack.device)
 y=torch.from_numpy(ys).to(stack.device,non_blocking=True);x=torch.from_numpy(xs).to(stack.device,non_blocking=True)
 rows=(y[:,None]+offsets)[:,:,None];cols=(x[:,None]+offsets)[:,None,:]
 return stack[:,rows,cols].permute(1,0,2,3).contiguous()
class PatchRequest:
 """Batch of patch coordinates; .to(cuda) extracts them on the GPU from cached pages.

 The CPU thread only loads and pads pages. With prepare(), the page upload and window
 gather run on a side CUDA stream in the producer thread, so the training thread only
 waits on an event instead of uploading pages and gathering windows itself."""
 def __init__(self,provider,parts,count):
  self.provider=provider;self.parts=parts;self.count=count;self.ready=None
 def __len__(self):return self.count
 def pin_memory(self):return self
 def _gather(self,device):
  started=time.perf_counter()
  out=None
  for pos,key,arrays,ys,xs in self.parts:
   part=gpu_patches(self.provider.gpu_stack(key,arrays,device,CHANNELS),ys,xs)
   if pos is None:out=part
   else:
    if out is None:out=torch.empty((self.count,11,33,33),dtype=torch.float32,device=part.device)
    out[torch.from_numpy(pos).to(part.device)]=part
  self.provider.add_extract_seconds(time.perf_counter()-started)
  return out
 def prepare(self,device,stream):
  with torch.cuda.stream(stream):
   out=self._gather(device)
   event=torch.cuda.Event();event.record(stream)
  self.ready=(out,event)
 def to(self,device,non_blocking=False):
  if self.ready is None:return self._gather(device)
  out,event=self.ready;self.ready=None
  current=torch.cuda.current_stream(out.device)
  current.wait_event(event)  # device-side wait; the host does not block
  out.record_stream(current)
  return out
def use_gpu_patches(provider,device):
 return str(device).startswith('cuda') and hasattr(provider,'gpu_stack') and os.getenv('PPRINT_GPU_PATCHES','1')!='0'
def fetch_patches(provider,ds,page,ys,xs,device):
 if use_gpu_patches(provider,device):
  return gpu_patches(provider.gpu_stack((str(ds),str(page)),provider(ds,page),device,CHANNELS),ys,xs)
 x=provider.get_patches(ds,page,ys,xs) if hasattr(provider,'get_patches') else patches(provider(ds,page),ys,xs)
 return x.to(device)
def make_optimizer(model,device):
 # Fused AdamW runs the whole update in a few CUDA kernels; PPRINT_FUSED_ADAMW=0 restores the default.
 fused=str(device).startswith('cuda') and os.getenv('PPRINT_FUSED_ADAMW','1')!='0'
 return torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,**({'fused':True} if fused else {}))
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

def batch_collator(dataset,provider,cache_enabled=False,cache_upload=False,cache_event=None,diagnostics=None,device=None):
 gpu=use_gpu_patches(provider,device)
 side=[None]
 overlap=gpu and os.getenv('PPRINT_GPU_PATCH_STREAM','1')!='0'
 def collate(indices):
  started=time.perf_counter()
  indices=np.asarray(indices,dtype=np.intp)
  grouped={}
  for j,i in enumerate(indices):grouped.setdefault((dataset.ds[i],dataset.pg[i]),[]).append((j,i))
  if gpu:
   parts=[]
   for (ds,page),items in grouped.items():
    src=np.asarray([i for j,i in items],dtype=np.intp)
    pos=None if len(grouped)==1 else np.asarray([j for j,i in items],dtype=np.intp)
    parts.append((pos,(str(ds),str(page)),provider(ds,page),dataset.ys[src],dataset.xs[src]))
   out=PatchRequest(provider,parts,len(indices))
   if overlap:
    if side[0] is None:side[0]=torch.cuda.Stream(device=device)
    out.prepare(device,side[0])
  elif len(grouped)==1:
   ds,page=next(iter(grouped))
   out=provider.get_patches(ds,page,dataset.ys[indices],dataset.xs[indices]) if hasattr(provider,'get_patches') else patches(provider(ds,page),dataset.ys[indices],dataset.xs[indices])
  else:
   out=torch.empty((len(indices),11,33,33),dtype=torch.float32)
   for (ds,page),items in grouped.items():
    pos=np.asarray([j for j,i in items],dtype=np.intp)
    src=np.asarray([i for j,i in items],dtype=np.intp)
    out[pos]=provider.get_patches(ds,page,dataset.ys[src],dataset.xs[src]) if hasattr(provider,'get_patches') else patches(provider(ds,page),dataset.ys[src],dataset.xs[src])
  result=(out,torch.from_numpy(dataset.labels[indices].copy()))
  if diagnostics is not None:
   elapsed=time.perf_counter()-started
   with diagnostics['lock']:
    diagnostics['collate_seconds']+=elapsed
    diagnostics['collate_calls']+=1
  return result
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
  self.keys=tuple(groups);self.on_order=None
  self.length=sum((len(v)+self.batch_size-1)//self.batch_size for v in self.groups)
 def __len__(self):return self.length
 def __iter__(self):
  rng=np.random.default_rng(self.seed+self.epoch)
  self.epoch+=1
  pages=rng.permutation(len(self.groups))
  if self.on_order:self.on_order([self.keys[int(g)] for g in pages])
  for gi in pages:
   group=self.groups[int(gi)]
   order=rng.permutation(group)
   for start in range(0,len(order),self.batch_size):
    yield order[start:start+self.batch_size].tolist()


def choose_fold_batch(frame,provider,device,maximum=512,gpu_guard=None,report=None):
 """Disposable warm-up: fixed batch per fold, chosen by measured samples/second.
 Does not touch the real training model or optimiser. OOM candidates are rejected.
 """
 import time
 dataset=IndexDataset(frame)
 candidates=[n for n in (32,64,128,256,512) if n<=maximum]
 if maximum not in candidates and maximum>=16:candidates.insert(0,maximum)
 candidates=sorted(set(candidates))
 if not candidates:raise ValueError('No admissible batch size')
 results=[]
 for size in candidates:
  model=None;opt=None;loss_fn=None
  try:
   sampler=PageBatchSampler(dataset,size,seed=42)
   loader=DataLoader(dataset,batch_sampler=sampler,num_workers=0,collate_fn=batch_collator(dataset,provider,device=device))
   with guarded_gpu(device,gpu_guard):
    model=TopologyCNN().to(device);model.train()
    opt=make_optimizer(model,device)
    counts=np.bincount(dataset.labels,minlength=2)
    loss_fn=nn.CrossEntropyLoss(weight=torch.tensor(counts.sum()/counts,dtype=torch.float32,device=device))
   torch.cuda.reset_peak_memory_stats(device)
   start=time.perf_counter();seen=0
   # At most 8 real batches per candidate; timing includes patch preparation.
   for step,(x,y) in enumerate(loader):
    if step>=8:break
    with guarded_gpu(device,gpu_guard):
     x=x.to(device);y=y.to(device)
     opt.zero_grad(set_to_none=True);loss=loss_fn(model(x),y);loss.backward();opt.step()
     if not gpu_guard:torch.cuda.synchronize(device)
    seen+=len(y)
   seconds=time.perf_counter()-start
   peak=torch.cuda.max_memory_allocated(device)
   capacity=torch.cuda.get_device_properties(device).total_memory
   if peak>capacity*.70:raise RuntimeError('GPU memory safety threshold exceeded')
   results.append({'batch':size,'samples_per_second':round(seen/max(seconds,1e-6),2),'peak_vram_bytes':int(peak),'tested_samples':int(seen)})
  except (torch.cuda.OutOfMemoryError,RuntimeError) as exc:
   if isinstance(exc,RuntimeError) and 'out of memory' not in str(exc).lower() and 'memory safety threshold' not in str(exc).lower():raise
   results.append({'batch':size,'rejected':str(exc)[:160]})
  finally:
   del model,opt,loss_fn
   torch.cuda.empty_cache()
 viable=[r for r in results if 'samples_per_second' in r]
 if not viable:raise RuntimeError('All benchmark batch sizes failed')
 winner=max(viable,key=lambda r:r['samples_per_second'])['batch']
 if report:report(selected_batch_size=int(winner),batch_benchmark=results)
 return int(winner),results

def train_fold(
    frame, provider, device, epochs, batch,
    on_epoch=None,
    on_batch=None,
    gpu_guard=None,
    cache_enabled=False,
    cache_upload=False,
    cache_event=None,
    on_diagnostics=None
):
 seed();dataset=IndexDataset(frame);counts=np.bincount(dataset.labels,minlength=2)
 if len(dataset)==0:raise ValueError('Empty training fold')
 if np.any(counts==0):raise ValueError('Training fold lacks class')
 with guarded_gpu(device,gpu_guard):
  model=TopologyCNN().to(device);opt=make_optimizer(model,device)
  weight=torch.tensor(counts.sum()/counts,dtype=torch.float32,device=device)
  loss_fn=nn.CrossEntropyLoss(weight=weight)
 sampler=PageBatchSampler(dataset,batch,seed=42)
 if hasattr(provider,'start_prefetch'):sampler.on_order=provider.start_prefetch
 diag={"lock":threading.Lock(),"collate_seconds":0.,"collate_calls":0} if os.getenv("PPRINT_PROFILE_BATCHES","1")!="0" else None
 bytes_required=int(len(dataset))*11*33*33*4
 if on_diagnostics:on_diagnostics({"phase":"memory_assessment","samples":len(dataset),"tensor_bytes_float32":bytes_required,"tensor_gib_float32":round(bytes_required/1073741824,3),"cache_implemented":False})
 loader=DataLoader(dataset,batch_sampler=sampler,num_workers=0,
                   collate_fn=batch_collator(dataset,provider,cache_enabled,cache_upload,cache_event,diag,device=device),
                   pin_memory=str(device).startswith('cuda'))
 import time
 history=[]
 is_cuda=str(device).startswith('cuda')
 for epoch in range(epochs):
   epoch_started=time.perf_counter()
   model.train();total=0.;done=0;step=0
   wait_seconds=guard_seconds=transfer_seconds=compute_seconds=loss_seconds=callback_seconds=0.
   forward_seconds=backward_seconds=optimizer_seconds=sync_seconds=readback_seconds=0.
   def record_sync(seconds):
    nonlocal sync_seconds
    sync_seconds+=seconds
   cuda_profile=CudaBatchProfile(torch.cuda) if diag and is_cuda else None
   batch_losses=CudaLossAccumulator(torch) if is_cuda else None
   before_collate=diag['collate_seconds'] if diag else 0.
   before_calls=diag['collate_calls'] if diag else 0
   before_cache=provider.cache_stats() if diag and hasattr(provider,'cache_stats') else None
   before=time.perf_counter()
   if on_batch:on_batch(epoch+1,0,len(loader),'preparing_batches')
   callback_seconds+=time.perf_counter()-before
   tick=time.perf_counter()
   with guarded_gpu(device,gpu_guard,record_sync):
    guard_seconds+=time.perf_counter()-tick
    if is_cuda and gpu_guard:
     tick=time.perf_counter();torch.cuda.synchronize(device);sync_seconds+=time.perf_counter()-tick
    previous=time.perf_counter()
    with prefetch_cpu_batches(loader,max_prefetch=1) as prepared:
     for step,(x,y) in enumerate(prepared,1):
      now=time.perf_counter();wait_seconds+=now-previous
      if on_batch and step==1:
       tick=time.perf_counter();on_batch(epoch+1,0,len(loader),'gpu_training');callback_seconds+=time.perf_counter()-tick
      transfer_start=time.perf_counter()
      if cuda_profile:cuda_profile.start(step)
      x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
      if cuda_profile:cuda_profile.transfer_complete()
      transfer_end=time.perf_counter()
      if cuda_profile:cuda_profile.mark(2)
      tick=time.perf_counter()
      opt.zero_grad(set_to_none=True);loss=loss_fn(model(x),y)
      forward_seconds+=time.perf_counter()-tick
      if cuda_profile:cuda_profile.mark(3)
      tick=time.perf_counter();loss.backward();backward_seconds+=time.perf_counter()-tick
      if cuda_profile:cuda_profile.mark(4)
      tick=time.perf_counter();opt.step();optimizer_seconds+=time.perf_counter()-tick
      if cuda_profile:cuda_profile.mark(5)
      compute_end=time.perf_counter()
      transfer_seconds+=transfer_end-transfer_start
      compute_seconds+=compute_end-transfer_end
      if cuda_profile:cuda_profile.finish()
      tick=time.perf_counter()
      if batch_losses is not None:batch_losses.add(loss,len(y))
      else:total+=float(loss.detach())*len(y)
      done+=len(y)
      loss_seconds+=time.perf_counter()-tick
      if on_batch and (step==1 or step%10==0 or step==len(loader)):
       tick=time.perf_counter();on_batch(epoch+1,step,len(loader),'gpu_training');callback_seconds+=time.perf_counter()-tick
      previous=time.perf_counter()
    if batch_losses is not None:
     tick=time.perf_counter();mean_loss=batch_losses.mean();elapsed=time.perf_counter()-tick
     loss_seconds+=elapsed;readback_seconds+=elapsed
    else:mean_loss=total/done
   wall=time.perf_counter()-epoch_started
   collate_seconds=diag['collate_seconds']-before_collate if diag else 0.
   # Collation runs in the prefetch thread, concurrently with GPU operations.
   # It is not added to the serial wall-time reconciliation.
   accounted=wait_seconds+guard_seconds+transfer_seconds+compute_seconds+sync_seconds+loss_seconds+callback_seconds
   if diag and on_diagnostics:
    fields={'phase':'epoch_profile','epoch':epoch+1,
      'wall_seconds':round(wall,3),'batch_wait_seconds':round(wait_seconds,3),
      'collate_cpu_seconds':round(collate_seconds,3),
      'collate_calls':diag['collate_calls']-before_calls,
      'gpu_guard_wait_seconds':round(guard_seconds,3),
      'transfer_seconds':round(transfer_seconds,3),
      'cuda_compute_host_seconds':round(compute_seconds,3),
      'cuda_host_forward_seconds':round(forward_seconds,3),
      'cuda_host_backward_seconds':round(backward_seconds,3),
      'cuda_host_optimizer_seconds':round(optimizer_seconds,3),
      'cuda_host_guard_sync_wait_seconds':round(sync_seconds,3),
      'cuda_loss_readback_seconds':round(readback_seconds,3),
      'loss_reporting_seconds':round(loss_seconds,3),
      'progress_callback_seconds':round(callback_seconds,3),
      'other_serial_seconds':round(wall-accounted,3),
      'serial_accounted_seconds':round(accounted,3),
      'timings_overlap':True,'collate_overlaps_gpu':True}
    if cuda_profile:fields.update(cuda_profile.fields())
    if before_cache is not None:
     after_cache=provider.cache_stats()
     fields.update({key:round(value-before_cache[key],3) if isinstance(value,float) else value-before_cache[key]
                    for key,value in after_cache.items()})
    on_diagnostics(fields)
   history.append({'epoch':epoch+1,'mean_loss':mean_loss,'batch_size':int(batch),'optimizer_steps':int(step),'samples_seen':int(done),'epoch_seconds':round(time.perf_counter()-epoch_started,3)})
   if on_epoch:on_epoch(epoch+1,history[-1]['mean_loss'])
 return model,history

def predict(model,frame,provider,device,batch,on_batch=None,gpu_guard=None,cache_enabled=False,cache_upload=False,cache_event=None):
 model.eval();scores=[];frame=frame.reset_index(drop=True)
 with torch.no_grad():
  for start in range(0,len(frame),batch):
   q=frame.iloc[start:start+batch];result=np.empty(len(q),np.float64)
   for (ds,page),g in q.groupby(['dataset_id','page'],sort=False):
    with guarded_gpu(device,gpu_guard):
     x=fetch_patches(provider,ds,page,g.y.to_numpy(),g.x.to_numpy(),device)
     vals=torch.softmax(model(x),1)[:,1].cpu().numpy()
    result[g.index.to_numpy()-start]=vals
   if not np.isfinite(result).all():raise RuntimeError('Non-finite model predictions')
   scores.extend(result.tolist())
   if on_batch:on_batch(min(start+len(q),len(frame)),len(frame))
 return np.asarray(scores)
def save_model(model):
 b=io.BytesIO();torch.save(model.cpu().state_dict(),b);return b.getvalue()
def replay_model(model,checkpoint,frame,provider,device,batch,gpu_guard=None):
 with guarded_gpu(device,gpu_guard):
  model.to(device)
  clone=TopologyCNN().to(device)
  clone.load_state_dict(torch.load(io.BytesIO(checkpoint),map_location=device,weights_only=True),strict=True)
 before=predict(model,frame,provider,device,batch,gpu_guard=gpu_guard)
 after=predict(clone,frame,provider,device,batch,gpu_guard=gpu_guard)
 if not np.array_equal(before,after):raise RuntimeError('Final checkpoint prediction replay failed')
 return before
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
