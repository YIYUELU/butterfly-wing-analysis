# Part of the shared butterfly pipeline; launched by main.py.

import timm
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms as T
from contextlib import nullcontext
from PIL import Image
from tqdm.auto import tqdm
import torch.nn as nn
import torch.nn.functional as F
import gc,traceback

DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
seed_everything(CFG['seed'])

class ExperimentDataset(Dataset):
    def __init__(self,indices,size,mean,std,train=False):
        self.indices=np.asarray(indices,dtype=np.int64)
        self.size=int(size)
        aug=([T.RandomHorizontalFlip(p=0.5),T.RandomVerticalFlip(p=0.5),
              T.RandomApply([T.RandomRotation(20)],p=0.4),
              T.ColorJitter(brightness=CFG['brightness'],contrast=CFG['contrast'],
                            saturation=CFG['saturation'],hue=CFG['hue'])] if train else [])
        self.transform=T.Compose([T.Resize((self.size,self.size),interpolation=T.InterpolationMode.BICUBIC),
                                 ShapePreprocess(CFG),*aug,T.ToTensor(),T.Normalize(mean,std)])
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):
        j=int(self.indices[i]);im=Image.fromarray(np.array(PIXELS[j],copy=True))
        return self.transform(im),int(manifest.iloc[j]['label'])


import os, json, math, random, gc, time, traceback, shutil, types
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from contextlib import nullcontext

PATCH_VERSION = '1024-4090-v1'

def atomic_save(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as stream:
        torch.save(obj, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)

def atomic_json(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)

def cpu_tree(obj):
    if torch.is_tensor(obj): return obj.detach().cpu().clone()
    if isinstance(obj, dict): return {k: cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, list): return [cpu_tree(v) for v in obj]
    if isinstance(obj, tuple): return tuple(cpu_tree(v) for v in obj)
    return obj

def rng_state():
    n = np.random.get_state()
    return dict(python=random.getstate(), numpy=[n[0], n[1].tolist(), n[2], n[3], n[4]],
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])

def restore_rng(s):
    random.setstate(s['python'])
    n = s['numpy']
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(s['torch'])
    if s['cuda']: torch.cuda.set_rng_state_all(s['cuda'])

def amp_context():
    if DEVICE.type != 'cuda' or not CFG['amp']: return nullcontext()
    return torch.autocast('cuda', dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)


def resize_mixer_tokens(model, size=1024):
    # Preserve the pretrained channel MLP; interpolate token matrices on their 2D grid.
    old_h, old_w = model.stem.grid_size
    patch_h, patch_w = model.stem.patch_size
    new_h, new_w = size//patch_h, size//patch_w
    old_n, new_n = old_h*old_w, new_h*new_w
    for block in model.blocks:
        old_a, old_b = block.mlp_tokens.fc1, block.mlp_tokens.fc2
        a = nn.Linear(new_n, old_a.out_features, bias=old_a.bias is not None)
        b = nn.Linear(old_b.in_features, new_n, bias=old_b.bias is not None)
        with torch.no_grad():
            w = F.interpolate(old_a.weight.reshape(1, -1, old_h, old_w),
                              size=(new_h, new_w), mode='bicubic', align_corners=False)
            a.weight.copy_(w.reshape(old_a.out_features, new_n)*(old_n/new_n))
            if a.bias is not None: a.bias.copy_(old_a.bias)
            w = F.interpolate(old_b.weight.T.reshape(1, -1, old_h, old_w),
                              size=(new_h, new_w), mode='bicubic', align_corners=False)
            b.weight.copy_(w.reshape(old_b.in_features, new_n).T)
            if b.bias is not None:
                b.bias.copy_(F.interpolate(old_b.bias.reshape(1,1,old_h,old_w),
                             size=(new_h,new_w), mode='bicubic', align_corners=False).flatten())
        block.mlp_tokens.fc1, block.mlp_tokens.fc2 = a, b
    model.stem.set_input_size(img_size=(size, size))

def prepare_model(key, pretrained):
    import timm
    name = MODEL_REGISTRY[key][1]
    if key == 'MambaVisionTiny':
        # Import/ABI problems must be visible; never substitute another architecture.
        from mambavision import create_model
        model = create_model(name, pretrained=False, resolution=1024)
        if pretrained:
            data = torch.load(require_local_pretrained(key), map_location='cpu', weights_only=True)
            state = data.get('state_dict', data.get('model', data))
            state = {k.removeprefix('module.'): v for k,v in state.items()}
            model.load_state_dict(state, strict=True)
        model.head = nn.Linear(model.head.in_features, len(CLASSES))
        dim = model.head.in_features
        mean, std = (.485,.456,.406), (.229,.224,.225)
        # Checkpoint only LayerNorm-based transformer/Mamba blocks, not BatchNorm ConvBlocks.
        for module in model.modules():
            if module.__class__.__name__ == 'Block':
                old_forward = module.forward
                def wrapped(x, _forward=old_forward, _module=module):
                    if _module.training and torch.is_grad_enabled():
                        return activation_checkpoint(_forward, x, use_reentrant=False)
                    return _forward(x)
                module.forward = wrapped
        feature_fn = lambda net,x: net.forward_features(x)
    else:
        options = {}
        if key == 'ViTSmall':
            options.update(dynamic_img_size=True, dynamic_img_pad=True)
        if key == 'DenseNet121': options['memory_efficient'] = True
        model = timm.create_model(name, pretrained=False, num_classes=len(CLASSES), **options)
        if pretrained: load_local_timm_pretrain(model, key)
        tag = PRETRAINED_SPECS[key]['timm_tag']
        config = timm.models.get_pretrained_cfg(tag)
        if config is not None: model.pretrained_cfg = config.to_dict()
        data_cfg = timm.data.resolve_model_data_config(model)
        mean, std = tuple(data_cfg['mean']), tuple(data_cfg['std'])
        if key == 'SwinTiny': model.set_input_size(img_size=(1024,1024), window_size=(7,7))
        if key == 'MLPMixerB16': resize_mixer_tokens(model)
        if key in ('ConvNeXtTiny','ConvNeXtSmall','ConvNeXtBase','ViTSmall','SwinTiny','MLPMixerB16'):
            model.set_grad_checkpointing(True)
        dim = int(model.num_features)
        feature_fn = lambda net,x: net.forward_head(net.forward_features(x), pre_logits=True)
    model = model.to(DEVICE)
    return model, feature_fn, 1024, int(MODEL_BATCH_SIZE[key]), mean, std, dim

def feature_and_logits(model, x, key):
    raw = model.forward_features(x)
    if key == 'MambaVisionTiny': return raw, model.head(raw)
    return model.forward_head(raw, pre_logits=True), model.forward_head(raw)

def evaluate_metrics(model, indices, size, batch, mean, std):
    model.eval(); preds=[]; truth=[]; loss_total=0.; n=0
    with torch.inference_mode():
        for x,y in make_experiment_loader(indices,size,mean,std,False,batch):
            x,y=x.to(DEVICE),y.to(DEVICE)
            with amp_context(): z=model(x)
            loss_total += F.cross_entropy(z.float(),y,reduction='sum').item()
            truth.extend(y.cpu().tolist()); preds.extend(z.argmax(1).cpu().tolist()); n+=len(y)
    return dict(loss=loss_total/max(1,n), accuracy=accuracy_score(truth,preds),
                macro_f1=f1_score(truth,preds,labels=list(range(len(CLASSES))),average='macro',zero_division=0))

def check_resume(s,key,mean,std,allow_legacy=False):
    expected=dict(model_name=key,classes=list(CLASSES),data_signature=DATA_SIGNATURE,
                  input_size=1024,mean=tuple(mean),std=tuple(std))
    ignored={'batch_size','num_workers','accumulation_steps','checkpoint_every_updates'}
    actual_cfg={k:v for k,v in s.get('cfg',{}).items() if k not in ignored}
    desired_cfg={k:v for k,v in CFG.items() if k not in ignored}
    if actual_cfg!=desired_cfg: raise ValueError('断点的训练/预处理配置不一致，请恢复原配置或使用新实验名')
    if s.get('patch_version',PATCH_VERSION)!=PATCH_VERSION: raise ValueError('模型适配版本不一致')
    for k,v in expected.items():
        if s.get(k)!=v: raise ValueError(f'断点不匹配: {k}')

def run_train(key, model, size, batch, mean, std, folder, checkpoint):
    global TRAIN_DATA_EPOCH
    folder=Path(folder); last=folder/'last_checkpoint.pt'
    settings=dict(MODEL_EXECUTION_SETTINGS[key]); batch=int(settings['batch_size'])
    accumulation=int(settings['accumulation_steps'])
    opt=torch.optim.AdamW(model.parameters(),lr=CFG['learning_rate'],weight_decay=CFG['weight_decay'],foreach=False)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=CFG['epochs'])
    scaler=torch.amp.GradScaler('cuda',enabled=(DEVICE.type=='cuda' and CFG['amp'] and not torch.cuda.is_bf16_supported()))
    ix_train=np.flatnonzero(manifest.experiment_split.eq('train').to_numpy())
    ix_test=np.flatnonzero(manifest.experiment_split.eq('test').to_numpy())
    ep=1; offset=0; best=-1.; stale=0; history=[]; best_payload=None
    totals=dict(loss=0.,correct=0,n=0); updates=0
    meta=dict(patch_version=PATCH_VERSION,model_name=key,arch=MODEL_REGISTRY[key][1],
              classes=list(CLASSES),data_signature=DATA_SIGNATURE,cfg=dict(CFG),
              input_size=size,mean=tuple(mean),std=tuple(std),execution_settings=settings)
    if last.exists():
        saved=torch.load(last,map_location='cpu',weights_only=True)
        check_resume(saved,key,mean,std)
        model.load_state_dict(saved['state_dict'],strict=True)
        opt.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']); scaler.load_state_dict(saved['scaler'])
        ep=saved['next_epoch']; offset=saved['offset']; totals=saved['totals']; updates=saved['updates']
        best=saved['best']; stale=saved['stale']; history=saved['history']; best_payload=saved['best_payload']
        restore_rng(saved['rng'])
        if saved.get('execution_settings')!=settings:
            print('恢复模型/优化器/进度，但批次或数据加载策略已改变，不承诺逐位复现旧训练轨迹。',flush=True)
        # Reconcile best with the authoritative last transaction after a crash.
        if best_payload is not None: atomic_save(best_payload,checkpoint)
        del saved; gc.collect()
        print(f'{key}: 恢复 epoch={ep}, 已提交样本={offset}',flush=True)

    def save_progress():
        # CPU copies cost RAM, but avoid serializing GPU optimizer tensors into extra GPU buffers.
        state={**meta, 'state_dict':cpu_tree(model.state_dict()),'optimizer':cpu_tree(opt.state_dict()),
               'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),
               'next_epoch':ep,'offset':offset,'totals':dict(totals),'updates':updates,
               'best':best,'stale':stale,'history':history,'best_payload':best_payload,'rng':rng_state()}
        atomic_save(state,last)
        del state

    if not last.exists(): save_progress()  # epoch-1 start is recoverable too
    while ep<=CFG['epochs']:
        if CFG['patience']>0 and stale>=CFG['patience']: break
        # Stable per-epoch order; cursor is saved only after an optimizer step.
        order=np.random.default_rng(CFG['seed']+ep).permutation(ix_train)
        model.train(); opt.zero_grad(set_to_none=True)
        TRAIN_DATA_EPOCH=ep
        loader=make_experiment_loader(order[offset:],size,mean,std,True,batch,shuffle=False)
        group_seen=0; group_target=min(batch*accumulation,len(order)-offset)
        for x,y in tqdm(loader,desc=f'{key} E{ep}/{CFG["epochs"]} 1024',leave=False):
            x,y=x.to(DEVICE),y.to(DEVICE)
            with amp_context():
                out=model(x); raw_loss=F.cross_entropy(out.float(),y)
            if not torch.isfinite(raw_loss): raise ValueError('训练损失为NaN/Inf，保留上一个完整断点')
            scaler.scale(raw_loss*(len(y)/group_target)).backward()
            totals['loss']+=raw_loss.item()*len(y); totals['correct']+=int((out.argmax(1)==y).sum().item()); totals['n']+=len(y)
            offset+=len(y); group_seen+=len(y)
            if group_seen==group_target:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),CFG['grad_clip'],error_if_nonfinite=True)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                updates+=1; group_seen=0
                group_target=min(batch*accumulation,len(order)-offset)
                if updates % CFG['checkpoint_every_updates']==0: save_progress()
            del x,y,out,raw_loss
        v=evaluate_metrics(model,ix_test,size,batch,mean,std)
        history.append(dict(epoch=ep,train_loss=totals['loss']/totals['n'],train_accuracy=totals['correct']/totals['n'],
                            test_loss=v['loss'],test_accuracy=v['accuracy'],test_macro_f1=v['macro_f1'],lr=opt.param_groups[0]['lr']))
        if v['macro_f1']>best+1e-10:
            best=v['macro_f1']; stale=0
            best_payload={**meta,'state_dict':cpu_tree(model.state_dict()),'best_epoch':ep,'test_macro_f1':float(best)}
            atomic_save(best_payload,checkpoint)
        else: stale+=1
        print(f'{key} E{ep:02d}: train_acc={totals["correct"]/totals["n"]:.3f}, test_acc={v["accuracy"]:.3f}, F1={best:.3f}',flush=True)
        scheduler.step(); ep+=1; offset=0; totals=dict(loss=0.,correct=0,n=0)
        save_progress()
        pd.DataFrame(history).to_csv(folder/'训练历史.csv',index=False,encoding='utf-8-sig')
    return pd.DataFrame(history)

def export_all_features(model, feature_fn, key, size, batch, mean, std, folder):
    folder=Path(folder); N=len(manifest); stamp=folder/'features_finished.json'
    weight=folder/'best_model.pt'
    import hashlib
    h=hashlib.sha256()
    with open(weight,'rb') as stream:
        for part in iter(lambda:stream.read(8*1024**2),b''): h.update(part)
    signature=dict(data_signature=DATA_SIGNATURE,weight_sha256=h.hexdigest(),patch_version=PATCH_VERSION)
    if stamp.exists() and json.loads(stamp.read_text())==signature:
        f=np.load(folder/'图块特征.npy',mmap_mode='r'); p=np.load(folder/'图块类别概率.npy',mmap_mode='r')
        if f.shape[0]==N and p.shape==(N,len(CLASSES)):
            print('复用已完整导出的特征'); return f,p
    stamp.unlink(missing_ok=True)
    ftmp=folder/'图块特征.partial.npy'; ptmp=folder/'图块类别概率.partial.npy'
    feats=None; probs=None; offset=0
    model.eval()
    try:
        probs=np.lib.format.open_memmap(ptmp,mode='w+',dtype='float32',shape=(N,len(CLASSES)))
        with torch.inference_mode():
            for x,y in tqdm(make_experiment_loader(np.arange(N),size,mean,std,False,batch),desc=key+' 特征导出'):
                with amp_context(): f,z=feature_and_logits(model,x.to(DEVICE),key)
                fv=f.float().cpu().numpy(); p=z.float().softmax(1).cpu().numpy()
                if fv.ndim!=2 or not np.isfinite(fv).all() or not np.isfinite(p).all(): raise ValueError('特征/概率异常')
                if feats is None: feats=np.lib.format.open_memmap(ftmp,mode='w+',dtype='float32',shape=(N,fv.shape[1]))
                feats[offset:offset+len(fv)]=fv; probs[offset:offset+len(p)]=p; offset+=len(fv)
        if offset!=N: raise ValueError('特征导出数量不完整')
        feats.flush(); probs.flush()
    finally:
        # Close before rename, including on Windows.
        for a in (feats,probs):
            if a is not None: a._mmap.close()
    os.replace(ftmp,folder/'图块特征.npy'); os.replace(ptmp,folder/'图块类别概率.npy')
    atomic_json(signature,stamp)
    return np.load(folder/'图块特征.npy',mmap_mode='r'),np.load(folder/'图块类别概率.npy',mmap_mode='r')

def plot_train_history(frame,dest,title):
    if frame.empty:return
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    ax[0].plot(frame.epoch,frame.train_loss,label='train loss');ax[0].plot(frame.epoch,frame.test_loss,label='test loss');ax[0].legend()
    ax[1].plot(frame.epoch,frame.train_accuracy,label='train acc');ax[1].plot(frame.epoch,frame.test_accuracy,label='test acc')
    ax[1].plot(frame.epoch,frame.test_macro_f1,label='test macro F1');ax[1].legend()
    fig.suptitle(title);fig.tight_layout();fig.savefig(dest,dpi=150);plt.close(fig)


MODEL_EXECUTION_SETTINGS = {}
ACTIVE_LOADER_SETTINGS = {'batch_size':2,'num_workers':0}
TRAIN_DATA_EPOCH = 0

class ReproducibleDataset(ExperimentDataset):
    def __init__(self,*args,epoch=0,**kwargs):
        super().__init__(*args,**kwargs)
        self.epoch=int(epoch)
        self.base_seed=int(CFG['seed'])
    def __getitem__(self,i):
        seed=(self.base_seed+self.epoch*1000003+int(self.indices[i])*9176) % 2**32
        py_state=random.getstate(); np_state=np.random.get_state()
        try:
            # CPU-only RNG scope: workers never initialize CUDA.
            with torch.random.fork_rng(devices=[]):
                random.seed(seed); np.random.seed(seed)
                torch.random.default_generator.manual_seed(seed)
                return super().__getitem__(i)
        finally:
            random.setstate(py_state); np.random.set_state(np_state)

def make_experiment_loader(indices,size,mean,std,train=False,batch=None,workers=None,shuffle=None):
    batch=int(batch or ACTIVE_LOADER_SETTINGS['batch_size'])
    workers=int(ACTIVE_LOADER_SETTINGS['num_workers'] if workers is None else workers)
    options={}
    if workers:
        options.update(prefetch_factor=1,persistent_workers=False,timeout=90,multiprocessing_context='fork')
    return DataLoader(ReproducibleDataset(indices,size,mean,std,train,epoch=TRAIN_DATA_EPOCH if train else 0),
                      batch_size=batch,shuffle=train if shuffle is None else shuffle,num_workers=workers,
                      pin_memory=False,worker_init_fn=worker_seed,
                      generator=torch.Generator().manual_seed(CFG['seed']+TRAIN_DATA_EPOCH),**options)

def configure_model_runtime(key):
    global ACTIVE_LOADER_SETTINGS
    batch=MODEL_BATCH_SIZE[key]
    workers=MODEL_NUM_WORKERS[key]
    if isinstance(batch,bool) or not isinstance(batch,int) or batch<2:
        raise ValueError(f'{key}的手动batch_size必须为至少2的整数')
    if isinstance(workers,bool) or not isinstance(workers,int) or workers<0:
        raise ValueError(f'{key}的num_workers必须为非负整数')
    settings=dict(batch_size=batch,num_workers=workers,accumulation_steps=max(1,math.ceil(16/batch)))
    MODEL_EXECUTION_SETTINGS[key]=settings
    ACTIVE_LOADER_SETTINGS=dict(settings)
    print(f'{key} 手动配置：{settings}',flush=True)
    return settings
