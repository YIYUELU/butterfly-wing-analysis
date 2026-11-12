# Part of the shared butterfly pipeline; launched by main.py.

# ============================================================


# ============================================================
# MODEL_REGISTRY = {
#     'ResNet50':('CNN','resnet50'),
#     'DenseNet121':('CNN','densenet121'),
#     'EfficientNetB0':('CNN','efficientnet_b0'),
#     'MobileNetV3':('CNN','mobilenetv3_large_100'),
#     'ConvNeXtTiny':('ModernCNN','convnext_tiny'),
#     'ViTSmall':('Transformer','vit_small_patch16_224.augreg_in21k_ft_in1k'),
#     'SwinTiny':('Transformer','swin_tiny_patch4_window7_224.ms_in1k'),
#     'MLPMixerB16':('MLP','mixer_b16_224'),
#     'MambaVisionTiny':('HybridMambaTransformer','mamba_vision_T'),
# }
UNSEEN_MODEL = PIPELINE_UNSEEN_MODEL
UNSEEN_WEIGHT_PATH = str(RESULT_DIR / UNSEEN_MODEL / 'best_model.pt')  

UNSEEN_REFERENCE_SPLIT = 'all'             # 'train' / 'eval'(test) / 'all'
UNSEEN_AGG_METHOD = 'M20'                    
UNSEEN_TOP_FEATURES = 0                   
UNSEEN_UMAP_MAX_REFERENCE = 5000            
UNSEEN_BATCH_SIZE = 8           
UNSEEN_NUM_WORKERS = 4          
UNSEEN_DECODE_CACHE_MB = 1024   
UNSEEN_REUSE_FEATURES = True   
UNSEEN_SAVE_DPI = 240



_A6_SWITCH_DEFAULTS = globals().get('OUTPUT_SWITCHES', {})
UNSEEN_ENABLE_CAM = bool(_A6_SWITCH_DEFAULTS.get('unseen_cam', False))
UNSEEN_CAM_PER_INDIVIDUAL = int(_A6_SWITCH_DEFAULTS.get('unseen_cam_count_per_individual', 5))
UNSEEN_CAM_RANDOM_SEED = int(_A6_SWITCH_DEFAULTS.get('cam_random_seed', 42))
UNSEEN_CAM_TARGET = str(_A6_SWITCH_DEFAULTS.get('unseen_cam_target', 'predicted'))
UNSEEN_ENABLE_TREE = bool(_A6_SWITCH_DEFAULTS.get('unseen_tree', True))
UNSEEN_ENABLE_UMAP = bool(_A6_SWITCH_DEFAULTS.get('unseen_umap', True))
UNSEEN_ENABLE_PREDICTIONS = bool(_A6_SWITCH_DEFAULTS.get('unseen_predictions', True))
UNSEEN_SAVE_FEATURES = bool(_A6_SWITCH_DEFAULTS.get('unseen_save_features', True))


if UNSEEN_CAM_PER_INDIVIDUAL < 0:
    raise ValueError('UNSEEN_CAM_PER_INDIVIDUAL不能为负数')
if UNSEEN_CAM_TARGET not in ('predicted','true'):
    raise ValueError('UNSEEN_CAM_TARGET只能为predicted/true')





UNSEEN_SAMPLES = PIPELINE_UNSEEN_SAMPLES

# ============================================================


# ============================================================

import json, hashlib, importlib.util, subprocess, sys
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps, ImageFilter
from torchvision import transforms as T
from scipy.stats import trim_mean
from scipy.cluster.hierarchy import to_tree
import matplotlib.pyplot as plt

CKPT_TO_USE = Path(UNSEEN_WEIGHT_PATH).expanduser().resolve()
if not CKPT_TO_USE.is_file():
    raise FileNotFoundError(f'请在上一个Cell设置有效的UNSEEN_WEIGHT_PATH：{CKPT_TO_USE}')
BASE_CKPT = torch.load(CKPT_TO_USE, map_location='cpu', weights_only=True)
RESULT_DIR = CKPT_TO_USE.parent.parent
manifest_file = RESULT_DIR / '同一数据划分_manifest.csv'
if not manifest_file.is_file():
    raise FileNotFoundError(f'缺少训练时保存的manifest：{manifest_file}')
manifest = pd.read_csv(manifest_file, keep_default_na=False)
CLASSES = list(BASE_CKPT['classes'])
CFG = dict(BASE_CKPT['cfg'])
if BASE_CKPT['model_name'] != UNSEEN_MODEL:
    raise ValueError(f'模型配置{UNSEEN_MODEL}与权重文件的模型{BASE_CKPT["model_name"]}不一致')
for col in ('species','subject_id','image_id','chunk_id','experiment_split','label'):
    if col not in manifest:
        raise KeyError(f'manifest缺少字段: {col}')
s_cols=[x for x in ('species','image_id','subject_id','chunk_id','experiment_split','label') if x in manifest]
DATA_SIGNATURE=hashlib.sha256(manifest[s_cols].astype(str).to_csv(index=False).encode('utf-8')).hexdigest()
if DATA_SIGNATURE != BASE_CKPT['data_signature']:
    raise ValueError('保存的manifest与权重data_signature不一致；拒绝混用')

if not (CKPT_TO_USE.parent / '图块特征.npy').is_file():
    raise FileNotFoundError('没有找到模型对应的图块特征.npy，请先从该权重导出旧数据特征')
print(f'已加载训练记录：{len(manifest)} chunks / {len(CLASSES)} species；模型：{UNSEEN_MODEL}')

MODEL_REGISTRY = {'ResNet50': ('CNN', 'resnet50'),
 'DenseNet121': ('CNN', 'densenet121'),
 'EfficientNetB0': ('CNN', 'efficientnet_b0'),
 'MobileNetV3': ('CNN', 'mobilenetv3_large_100'),
 'ConvNeXtTiny': ('ModernCNN', 'convnext_tiny'),
 'ViTSmall': ('Transformer', 'vit_small_patch16_224.augreg_in21k_ft_in1k'),
 'SwinTiny': ('Transformer', 'swin_tiny_patch4_window7_224.ms_in1k'),
 'MLPMixerB16': ('MLP', 'mixer_b16_224'),
 'MambaVisionTiny': ('HybridMambaTransformer', 'mamba_vision_T'),
 'ConvNeXtSmall': ('ModernCNN', 'convnext_small'),
 'ConvNeXtBase': ('ModernCNN', 'convnext_base')}
MODEL_INPUT_SIZE = {k:1024 for k in MODEL_NAMES}
def window_boxes(width, height, size, overlap):
    if size < 1 or not 0 <= overlap < 1:
        raise ValueError('chunk_size必须为正整数；overlap必须在[0,1)内。')
    stride = max(1, round(size*(1-overlap)))
    def starts(length):
        return sorted(set(range(0, max(0,length-size)+1, stride)) | {max(0,length-size)})
    return [(x,y,min(x+size,width),min(y+size,height)) for y in starts(height) for x in starts(width)]

class ShapePreprocess:
    """Shapepreprocess."""
    def __init__(self, cfg):
        self.grayscale = bool(cfg.get('grayscale', False))
        self.enabled = bool(cfg.get('edge_enhance', False))
        self.strength = float(cfg.get('edge_strength', .30))
        self.radius = float(cfg.get('edge_radius', 1.2))
        self.threshold = int(cfg.get('edge_threshold', 3))
        if not 0 <= self.strength <= 1:
            raise ValueError('edge_strength必须在0~1之间')
        if self.radius <= 0 or self.threshold < 0:
            raise ValueError('edge_radius必须大于0且edge_threshold不得为负')
    def __call__(self, image):
        if self.grayscale:
            image = ImageOps.grayscale(image).convert('RGB')
        if self.enabled and self.strength > 0:
            
            sharpened = image.filter(ImageFilter.UnsharpMask(
                radius=self.radius, percent=150, threshold=self.threshold))
            image = Image.blend(image, sharpened, self.strength)
        return image

AGG_METHODS = [
    dict(id='M01', name='图块等权：全部图块均值→L2', level='chunk', pool='mean'),
    dict(id='M02', name='每图块先L2→全部图块均值→L2', level='chunk', chunk_norm=True, pool='mean'),
    dict(id='M03', name='图块各维中位数→L2', level='chunk', pool='median'),
    dict(id='M04', name='图块各维10%截尾均值→L2', level='chunk', pool='trim10'),
    dict(id='M05', name='图块各维最大池化→L2', level='chunk', pool='max'),
    dict(id='M06', name='图块各维均方根RMS→L2', level='chunk', pool='rms'),
    dict(id='M07', name='原图内图块均值→原图等权均值→L2', level='image', pool='mean'),
    dict(id='M08', name='原图内图块均值→原图L2→原图等权均值→L2', level='image', image_norm=True, pool='mean'),
    dict(id='M09', name='个体内图块均值→个体等权均值→L2', level='subject_chunk', pool='mean'),
    dict(id='M10', name='图块先L2→个体内均值→个体等权均值→L2', level='subject_chunk', chunk_norm=True, pool='mean'),
    dict(id='M11', name='原图均值→个体内原图均值→个体等权均值→L2', level='hier', pool='mean'),
    dict(id='M12', name='原图均值→个体内原图均值→个体L2→物种均值→L2【原基线】', level='hier', subject_norm=True, pool='mean'),
    dict(id='M13', name='原图均值→原图L2→个体均值→个体L2→物种均值→L2', level='hier', image_norm=True, subject_norm=True, pool='mean'),
    dict(id='M14', name='原图均值→个体内原图中位数→个体L2→物种均值→L2', level='hier', subject_pool='median', subject_norm=True, pool='mean'),
    dict(id='M15', name='原图均值→个体均值→个体L2→物种各维中位数→L2', level='hier', subject_norm=True, pool='median'),
    dict(id='M16', name='原图均值→个体均值→个体L2→物种20%截尾均值→L2', level='hier', subject_norm=True, pool='trim20'),
    dict(id='M17', name='原图均值→个体均值→个体L2→最具代表性个体Medoid→L2', level='hier', subject_norm=True, pool='medoid'),
    dict(id='M18', name='原图均值→个体均值→个体L2→几何中位数→L2', level='hier', subject_norm=True, pool='geomed'),
    dict(id='M19', name='图块先L2→原图均值→个体均值→个体L2→物种均值→L2', level='hier', chunk_norm=True, subject_norm=True, pool='mean'),
    dict(id='M20', name='原图均值→个体均值→个体L2→按个体共识度加权均值→L2', level='hier', subject_norm=True, pool='consensus'),
]

def agg_unit(v):
    v=np.asarray(v, dtype=np.float64)
    if v.ndim==1: v=v[None,:]
    norms=np.linalg.norm(v,axis=1,keepdims=True)
    if not np.isfinite(v).all() or np.any(norms<1e-12):
        raise ValueError('出现 NaN/Inf/零向量；请检查输入特征及聚合方法。')
    return v/norms

def agg_pool(a, how='mean'):
    a=np.asarray(a,dtype=np.float64)
    if len(a)==0: raise ValueError('不能聚合空集合。')
    if how=='mean': return a.mean(axis=0)
    if how=='median': return np.median(a,axis=0)
    if how=='trim10': return trim_mean(a,0.10,axis=0)
    if how=='trim20': return trim_mean(a,0.20,axis=0)
    if how=='max': return a.max(axis=0)
    if how=='rms': return np.sqrt(np.square(a).mean(axis=0))
    if how=='medoid':
        u=agg_unit(a)
        
        return a[np.argmin((1-u@u.T).sum(axis=1))]
    if how=='geomed':
        
        y=np.mean(a,axis=0)
        for _ in range(100):
            d=np.linalg.norm(a-y,axis=1)
            if np.min(d)<1e-10:
                return a[np.argmin(d)]
            w=1/np.maximum(d,1e-10)
            yn=np.average(a,axis=0,weights=w)
            if np.linalg.norm(yn-y)<1e-8:
                y=yn;break
            y=yn
        return y
    if how=='consensus':
        
        u=agg_unit(a)
        center=agg_unit(u.mean(axis=0))[0]
        sim=u@center
        temp=0.15
        w=np.exp((sim-sim.max())/temp)
        return np.average(a,axis=0,weights=w)
    raise ValueError(f'未知聚合方式：{how}')

def agg_group(values, metadata, keys, pool='mean', norm=False):
    values=np.asarray(values)
    records=[]
    vectors=[]
    
    grouped=metadata.reset_index(drop=True).groupby(keys,sort=True,dropna=False).indices
    for key,idx in grouped.items():
        if len(keys)==1: key=(key,)
        pooled=agg_pool(values[np.asarray(idx)],pool)
        if norm: pooled=agg_unit(pooled)[0]
        records.append(dict(zip(keys,key)))
        vectors.append(pooled)
    if not records: raise ValueError('筛选后没有可用图块。')
    return pd.DataFrame.from_records(records),np.vstack(vectors)

def agg_one(method, meta, features):
    f=agg_unit(features) if method.get('chunk_norm') else np.asarray(features,dtype=np.float64)
    level=method['level']
    if level=='chunk':
        sm,sv=agg_group(f,meta,['species'],pool=method['pool'])
    elif level=='image':
        im,iv=agg_group(f,meta,['species','subject_id','image_id'],norm=method.get('image_norm',False))
        sm,sv=agg_group(iv,im,['species'],pool=method['pool'])
    elif level=='subject_chunk':
        su,uv=agg_group(f,meta,['species','subject_id'],pool='mean')
        sm,sv=agg_group(uv,su,['species'],pool=method['pool'])
    elif level=='hier':
        im,iv=agg_group(f,meta,['species','subject_id','image_id'],pool='mean',norm=method.get('image_norm',False))
        su,uv=agg_group(iv,im,['species','subject_id'],pool=method.get('subject_pool','mean'),norm=method.get('subject_norm',False))
        sm,sv=agg_group(uv,su,['species'],pool=method['pool'])
    else:
        raise ValueError(f'未知层级：{level}')
    return sm['species'].astype(str).tolist(),agg_unit(sv)



def newick(Z,names):
    def walk(node,parent=None):
        h=float(node.dist)/2
        ext='' if parent is None else f':{max(parent-h,0):.9g}'
        if node.is_leaf():return "'"+str(names[node.id]).replace("'","''")+"'"+ext
        return '('+walk(node.left,h)+','+walk(node.right,h)+')'+ext
    return walk(to_tree(Z))+';'


# Use the same adapted model architecture as training.
if 'PATCH_VERSION' not in globals():
    raise RuntimeError('请先运行环境、实验配置、0B/0D和模型函数Cell；不要运行训练Cell即可执行A6。')

# ============================================================



# ============================================================

import json
from pathlib import Path
from collections import defaultdict
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram
from matplotlib.lines import Line2D

if UNSEEN_ENABLE_UMAP:
    try:
        import umap
    except ImportError as e:
        raise ImportError('已开启UNSEEN_ENABLE_UMAP，请安装umap-learn或关闭此开关') from e

need = ['manifest', 'CLASSES', 'CFG', 'DATA_SIGNATURE', 'MODEL_REGISTRY',
        'RESULT_DIR', 'prepare_model', 'ShapePreprocess', 'window_boxes',
        'AGG_METHODS', 'agg_one', 'agg_unit', 'FAMILY_COLORS', 'family_of', 'newick', 'MODEL_INPUT_SIZE']
missing = [k for k in need if k not in globals()]
if missing:
    raise RuntimeError('必须先完成原Notebook的数据、模型与A2配置：' + ', '.join(missing))

IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}

# ============================================================

# ============================================================
from matplotlib import cm as _cam_cm
import torch.nn.functional as _cam_F

def _cam_target_layer(model, model_name):
    if model_name == 'ResNet50':
        return model.layer4
    if model_name == 'DenseNet121':
        return model.features
    if model_name in ('EfficientNetB0', 'MobileNetV3'):
        return model.blocks[-1]
    if model_name in ('ConvNeXtTiny','ConvNeXtSmall','ConvNeXtBase'):
        return model.stages[-1]
    raise NotImplementedError(
        f'{model_name}没有配置经过核实的4D空间特征层；'
        '当前Grad-CAM仅支持ResNet50/DenseNet121/EfficientNetB0/MobileNetV3/ConvNeXtTiny/ConvNeXtSmall/ConvNeXtBase。'
        '其他Transformer/MLP模型不生成伪热图。'
    )

def _cam_single(model, model_name, norm_img, mean, std, true_index=None,
                target_mode='predicted'):
    layer = _cam_target_layer(model, model_name)
    saved = {}
    def hook(_module, _input, output):
        if not torch.is_tensor(output) or output.ndim != 4:
            raise RuntimeError('选中CAM层不是[B,C,H,W]四维空间特征')
        saved['activation'] = output
        output.register_hook(lambda grad: saved.__setitem__('grad', grad))
    h = layer.register_forward_hook(hook)
    try:
        model.eval()
        with torch.enable_grad():
            x=norm_img.unsqueeze(0).to(next(model.parameters()).device).detach()
            x.requires_grad_(True)
            model.zero_grad(set_to_none=True)
            logits=model(x)
            pred=int(logits.argmax(dim=1).item())
            idx = int(true_index) if target_mode=='true' and true_index is not None else pred
            if idx < 0 or idx >= logits.shape[1]:
                raise ValueError('CAM目标类别不在checkpoint分类头范围内')
            logits[0,idx].backward()
            a=saved.get('activation')
            g=saved.get('grad')
            if a is None or g is None:
                raise RuntimeError('没有收到Grad-CAM激活或梯度')
            weighted=(a.float()*g.float().mean(dim=(2,3),keepdim=True)).sum(1,keepdim=True)
            heat=_cam_F.relu(weighted)
            heat=_cam_F.interpolate(heat,size=x.shape[-2:],mode='bilinear',align_corners=False)[0,0]
            heat=heat.detach().cpu().numpy()
            heat=(heat-heat.min())/(heat.max()-heat.min()+1e-8)
            img=norm_img.detach().float().cpu().numpy().transpose(1,2,0)
            img=np.clip(img*np.asarray(std).reshape(1,1,3)+np.asarray(mean).reshape(1,1,3),0,1)
            overlay=0.55*img+0.45*_cam_cm.get_cmap('jet')(heat)[...,:3]
            return img,heat,np.clip(overlay,0,1),pred,idx
    finally:
        h.remove()
        model.zero_grad(set_to_none=True)

def _cam_save_figure(image,heat,overlay,dest,title):
    fig,axes=plt.subplots(1,3,figsize=(11,3.8))
    axes[0].imshow(image);axes[0].set_title('Input')
    axes[1].imshow(heat,cmap='jet',vmin=0,vmax=1);axes[1].set_title('Grad-CAM')
    axes[2].imshow(overlay);axes[2].set_title('Overlay')
    for ax in axes: ax.axis('off')
    fig.suptitle(title,fontsize=10)
    fig.tight_layout()
    fig.savefig(dest,dpi=220,bbox_inches='tight')
    plt.close(fig)

def _u_files(source, kind):
    source = Path(source).expanduser().resolve()
    if kind == 'raw':
        if not source.is_file() or source.suffix.lower() not in IMAGE_EXT:
            raise FileNotFoundError(f'raw需要一张存在的原图：{source}')
        return [source]
    if kind == 'chunks':
        if not source.is_dir():
            raise NotADirectoryError(f'chunks需要文件夹：{source}')
        files = sorted(p for p in source.rglob('*')
                       if p.is_file() and p.suffix.lower() in IMAGE_EXT)
        if not files:
            raise ValueError(f'文件夹中没有图片：{source}')
        return files
    raise ValueError('kind只能是raw/chunks')


def _u_old_source_paths(frame):
    known = set()
    base = Path(DATA_PATH).expanduser().resolve() if 'DATA_PATH' in globals() else None
    for col in ('source_path', 'input_path'):
        if col in frame.columns:
            for p in frame[col].dropna().astype(str).unique():
                if not p.startswith('array://'):
                    known.add(str(Path(p).expanduser().resolve()))
    if 'image_id' in frame.columns and base is not None:
        for s in frame['image_id'].dropna().astype(str).unique():
            p = base / s
            if p.exists():
                known.add(str(p.resolve()))
    return known


def _u_make_index(samples, c_cfg, old_manifest):
    if not isinstance(samples, dict) or not samples:
        raise ValueError('UNSEEN_SAMPLES尚未配置：请在A6配置cell填入原图或chunk文件夹')
    known_sources = _u_old_source_paths(old_manifest)
    rows = []
    for subject_name, info in samples.items():
        if not isinstance(info, dict) or not str(subject_name).strip():
            raise ValueError('UNSEEN_SAMPLES每项必须包含唯一名字和配置字典')
        species = str(info.get('species', '')).strip()
        if not species:
            raise ValueError(f'{subject_name}缺少species真实物种名')
        kind = info.get('kind', 'raw')
        paths = _u_files(info.get('path', ''), kind)
        
        if any(str(p) in known_sources for p in paths):
            raise ValueError(f'{subject_name}输入含原Notebook已有图片；不属于未见数据')
        if kind == 'chunks':
            
            for k, p in enumerate(paths):
                rows.append({'individual': str(subject_name), 'species': species,
                             'subject_id': str(subject_name), 'image_id': str(subject_name) + '/chunks',
                             'chunk_id': f'{subject_name}#{k:05d}', 'path': str(p), 'box': None,
                             'kind': kind})
        else:
            p = paths[0]
            with Image.open(p) as img:
                if getattr(img, 'n_frames', 1) != 1:
                    raise ValueError(f'不支持多帧图片：{p}')
                im = ImageOps.exif_transpose(img)
                width, height = im.size
            boxes = window_boxes(width, height,
                                 int(c_cfg['chunk_size']), float(c_cfg['overlap']))
            for k, box in enumerate(boxes):
                rows.append({'individual': str(subject_name), 'species': species,
                             'subject_id': str(subject_name), 'image_id': str(p),
                             'chunk_id': f'{subject_name}#{k:05d}', 'path': str(p),
                             'box': tuple(map(int, box)), 'kind': kind})
        print(f'新个体 {subject_name} / {species}：{len(paths)}张输入图，'
              f'{sum(r["subject_id"] == str(subject_name) for r in rows)}个chunk')
    return pd.DataFrame(rows)


from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from threading import RLock
import time, os, hashlib
from tqdm.auto import tqdm

class _UnseenImageDataset(Dataset):
    def __init__(self, rows, input_size, c_cfg, mean, std):
        self.rows=rows.reset_index(drop=True)
        self.input_size=int(input_size)
        self.transform=T.Compose([
            T.Resize((self.input_size,self.input_size),interpolation=T.InterpolationMode.BICUBIC),
            ShapePreprocess(c_cfg),T.ToTensor(),T.Normalize(mean,std)])
        self._decoded=OrderedDict();self._decoded_bytes=0
        self._budget=int(UNSEEN_DECODE_CACHE_MB)*1024**2
        self._lock=RLock()
    def __len__(self):return len(self.rows)
    def _read_source(self,path):
        # One shared cache for loading threads. The lock prevents duplicate decodes.
        with self._lock:
            if path in self._decoded:
                im,cost=self._decoded.pop(path);self._decoded[path]=(im,cost)
                return im
            with Image.open(path) as source:
                if getattr(source,'n_frames',1)!=1:raise ValueError('不支持多帧图片: '+path)
                im=ImageOps.exif_transpose(source).convert('RGB')
                im.load()
            cost=im.width*im.height*4  # PIL RGB storage may use four bytes per pixel.
            if cost<=self._budget:
                while self._decoded and self._decoded_bytes+cost>self._budget:
                    _,(_,old_cost)=self._decoded.popitem(last=False)
                    self._decoded_bytes-=old_cost
                self._decoded[path]=(im,cost);self._decoded_bytes+=cost
            # Do not close evicted images: another thread may still hold a reference.
            return im
    def __getitem__(self,k):
        row=self.rows.iloc[k]
        im=self._read_source(str(row['path']))
        if row['box'] is not None:im=im.crop(row['box'])
        im=im.resize((self.input_size,self.input_size),Image.Resampling.BILINEAR)
        return self.transform(im)

def _u_batches(dataset,batch,workers):
    # Bounded thread prefetch shares decoded originals and avoids /dev/shm / notebook fork issues.
    if workers==0:
        for start in range(0,len(dataset),batch):
            yield torch.stack([dataset[i] for i in range(start,min(start+batch,len(dataset)))])
        return
    pool=ThreadPoolExecutor(max_workers=workers)
    pending=deque();next_index=0;limit=max(batch,batch*2)
    try:
        while next_index<len(dataset) and len(pending)<limit:
            pending.append(pool.submit(dataset.__getitem__,next_index));next_index+=1
        while pending:
            images=[]
            for _ in range(min(batch,len(pending))):
                images.append(pending.popleft().result())
            while next_index<len(dataset) and len(pending)<limit:
                pending.append(pool.submit(dataset.__getitem__,next_index));next_index+=1
            yield torch.stack(images)
    finally:
        pool.shutdown(wait=True,cancel_futures=True)

def _u_extract(model, feature_fn, frame, size, mean, std, batch, device):
    dataset=_UnseenImageDataset(frame,size,ckpt_cfg,mean,std)
    workers=int(UNSEEN_NUM_WORKERS);batch=int(batch)
    if workers<0 or batch<2:raise ValueError('UNSEEN_NUM_WORKERS必须>=0，UNSEEN_BATCH_SIZE必须>=2')
    model.eval()
    while True:
        features=[];probs=[];iterator=None;progress=None
        x=None;embedding=None;logits=None;image_batch=None;oom=False
        try:
            print(f'Unseen推理：{len(frame)}图块，batch={batch}，共享原图的加载线程={workers}',flush=True)
            iterator=_u_batches(dataset,batch,workers)
            progress=tqdm(total=len(frame),desc='Unseen 特征与分类',unit='chunk')
            with torch.inference_mode():
                for image_batch in iterator:
                    x=image_batch.to(device)
                    context=(torch.autocast('cuda',enabled=bool(ckpt_cfg.get('amp',False)))
                             if device.type=='cuda' else nullcontext())
                    with context:
                        embedding,logits=feature_and_logits(model,x,str(UNSEEN_MODEL))
                    f=embedding.float().cpu().numpy();p=logits.float().softmax(1).cpu().numpy()
                    if f.ndim!=2 or not np.isfinite(f).all() or not np.isfinite(p).all():
                        raise ValueError('Unseen特征或概率不是有限数值')
                    features.append(f);probs.append(p);progress.update(len(f))
                    x=None;embedding=None;logits=None;image_batch=None
            return np.concatenate(features).astype('float32',copy=False),np.concatenate(probs).astype('float32',copy=False)
        except torch.cuda.OutOfMemoryError:
            if batch<=2:raise
            oom=True
        finally:
            if iterator is not None:iterator.close()
            if progress is not None:progress.close()
            x=None;embedding=None;logits=None;image_batch=None
        if oom:
            features.clear();probs.clear()
            import gc
            gc.collect();torch.cuda.empty_cache()
            batch=max(2,batch//2)
            print(f'推理显存不足，以batch={batch}重新提取；不会降为1。',flush=True)

def _u_file_digest(path):
    digest=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):digest.update(block)
    return digest.hexdigest()

def _u_cache_signature(frame,checkpoint,size,mean,std,cfg):
    # Content hashes invalidate even replacements with unchanged file size/timestamp.
    paths=sorted(set(str(Path(p).resolve()) for p in frame['path']))
    sources={p:_u_file_digest(p) for p in paths}
    records=[]
    for row in frame.to_dict('records'):
        records.append({k:(list(v) if isinstance(v,tuple) else v) for k,v in row.items()})
    meta=dict(version='unseen-fast-v1',checkpoint_sha256=_u_file_digest(checkpoint),
              sources=sources,records=records,input_size=int(size),mean=list(mean),std=list(std),
              cfg=cfg,classes=list(CLASSES),torch=str(torch.__version__))
    return hashlib.sha256(json.dumps(meta,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def _u_atomic_array(array,path):
    temp=path.with_name(path.name+'.tmp')
    with open(temp,'wb') as stream:
        np.save(stream,array,allow_pickle=False);stream.flush();os.fsync(stream.fileno())
    os.replace(temp,path)

def _u_extract_cached(model,feature_fn,frame,size,mean,std,batch,device,checkpoint):
    if not UNSEEN_REUSE_FEATURES:
        return _u_extract(model,feature_fn,frame,size,mean,std,batch,device)
    key=_u_cache_signature(frame,checkpoint,size,mean,std,ckpt_cfg)
    folder=Path(checkpoint).parent/'未见个体_UMAP_UPGMA'/'.feature_cache'/key
    done=folder/'complete.json'; fpath=folder/'features.npy'; ppath=folder/'probabilities.npy'
    if done.is_file():
        try:
            metadata=json.loads(done.read_text(encoding='utf-8'))
            f=np.load(fpath,allow_pickle=False);p=np.load(ppath,allow_pickle=False)
            if (metadata.get('key')==key and f.ndim==2 and f.shape[0]==len(frame)
                and p.shape==(len(frame),len(CLASSES)) and np.isfinite(f).all() and np.isfinite(p).all()):
                print('Unseen特征缓存命中：跳过图像解码与模型推理。',flush=True)
                return f,p
        except (OSError,ValueError):pass
    f,p=_u_extract(model,feature_fn,frame,size,mean,std,batch,device)
    folder.mkdir(parents=True,exist_ok=True);done.unlink(missing_ok=True)
    _u_atomic_array(f,fpath);_u_atomic_array(p,ppath)
    temp=done.with_name('complete.json.tmp')
    with open(temp,'w',encoding='utf-8') as stream:
        json.dump(dict(key=key,rows=len(frame)),stream);stream.flush();os.fsync(stream.fileno())
    os.replace(temp,done)
    return f,p


def _u_reference_mask(df, which):
    if 'experiment_split' not in df:
        raise KeyError('manifest缺少experiment_split；请先运行Train/Test划分检查cell')
    if which == 'train':
        mask = df['experiment_split'].astype(str).eq('train').to_numpy()
    elif which == 'eval':
        mask = df['experiment_split'].astype(str).isin(['val', 'test']).to_numpy()
    elif which == 'all':
        mask = np.ones(len(df), dtype=bool)
    else:
        raise ValueError('UNSEEN_REFERENCE_SPLIT只能为train/eval/all')
    return mask


def _u_stratified_umat(meta, maximum, seed):
    if maximum <= 0 or len(meta) <= maximum:
        return np.arange(len(meta))
    rng = np.random.default_rng(seed)
    by_species = meta.groupby('species', sort=True).indices
    
    per = max(1, int(np.ceil(maximum / len(by_species))))
    picked = []
    for key in sorted(by_species):
        ids = np.asarray(by_species[key])
        picked.extend(rng.choice(ids, size=min(len(ids), per), replace=False).tolist())
    if len(picked) > maximum:
        picked = rng.choice(picked, size=maximum, replace=False).tolist()
    return np.array(sorted(picked), dtype=int)


def _u_fixed_tree_data(checkpoint, method_id, reference_names, reference_vectors,
                       unseen_names, unseen_vectors):
    """Read the ORIGINAL linkage and leaf order. Never rebuild a tree with unseen data."""
    from scipy.cluster.hierarchy import is_valid_linkage
    tree_dir=Path(checkpoint).parent/'聚类_20方法'/method_id/'物种UPGMA'
    required=[tree_dir/'linkage.npy',tree_dir/'距离矩阵.csv',tree_dir/'UPGMA.nwk']
    for p in required:
        if not p.is_file():
            raise FileNotFoundError(f'固定参考树缺少文件：{p}。请先生成该模型、该M方法的原物种树；不会改为联合重建。')
    table=pd.read_csv(tree_dir/'距离矩阵.csv',index_col=0)
    labels=list(map(str,table.index)); columns=list(map(str,table.columns))
    if labels!=columns or len(labels)!=len(set(labels)):
        raise ValueError('原树距离矩阵的物种顺序或名称无效')
    reference_names=list(map(str,reference_names))
    if len(reference_names)!=len(set(reference_names)) or set(reference_names)!=set(labels):
        raise ValueError('当前参考物种与原树不同。请将Unseen参考split恢复为原树使用的设置。')
    positions={name:i for i,name in enumerate(reference_names)}
    ref=agg_unit(np.asarray(reference_vectors,dtype=np.float64)[[positions[n] for n in labels]])
    query=agg_unit(np.asarray(unseen_vectors,dtype=np.float64))
    expected=squareform(pdist(ref,metric='cosine'))
    expected=np.clip((expected+expected.T)/2,0,2);np.fill_diagonal(expected,0)
    if table.shape!=expected.shape or not np.allclose(table.to_numpy(dtype=float),expected,rtol=1e-6,atol=1e-8):
        raise ValueError('当前参考特征与原树距离矩阵不一致；请检查模型、M方法、参考split及特征文件。原树不会被替换。')
    # Check saved features belong to the selected checkpoint, when provenance is available.
    marker=Path(checkpoint).parent/'features_finished.json'
    if marker.is_file():
        provenance=json.loads(marker.read_text(encoding='utf-8'))
        expected_hash=provenance.get('weight_sha256')
        if expected_hash and expected_hash!=_u_file_digest(checkpoint):
            raise ValueError('参考特征对应的权重与当前checkpoint不同，不能标注到此参考树')
    Z=np.load(tree_dir/'linkage.npy',allow_pickle=False)
    is_valid_linkage(Z,throw=True)
    if Z.shape!=(len(labels)-1,4):raise ValueError('原树linkage与物种数量不一致')
    distances=np.clip(cdist(query,ref,metric='cosine'),0,2)
    rows=[]
    for i,name in enumerate(unseen_names):
        best=float(distances[i].min())
        tied=np.flatnonzero(np.isclose(distances[i],best,rtol=0,atol=1e-10))
        for j in tied:
            rows.append({'marker':f'U{i+1:02d}','unseen':str(name),
                         'reference_species':labels[int(j)],'cosine_distance':float(distances[i,j]),
                         'tie_count':len(tied),'feature_dim':int(ref.shape[1]),
                         'placement':'nearest_reference_annotation_only'})
    return Z,labels,distances,pd.DataFrame(rows),tree_dir



def _u_graft_fixed_reference(checkpoint,method_id,reference_names,reference_vectors,
                             unseen_names,unseen_vectors,out,model_name):
    from scipy.cluster.hierarchy import to_tree,dendrogram
    Z,labels,distances,placements,source=_u_fixed_tree_data(
        checkpoint,method_id,reference_names,reference_vectors,unseen_names,unseen_vectors)
    # Each unseen attaches at the closest reference tip. The original terminal edge
    # is retained; a zero-length original leaf and a new pendant edge start at its tip.
    attached={name:[] for name in labels}
    records=[]
    for i,name in enumerate(unseen_names):
        best=float(distances[i].min()); ties=np.flatnonzero(np.isclose(distances[i],best,atol=1e-10,rtol=0))
        j=int(ties[0]);ref=labels[j]
        attached[ref].append((str(name),best))
        records.append(dict(unseen=str(name),reference_species=ref,cosine_distance=best,
                            attachment='reference_tip',new_branch_length=best,
                            tied_references=' | '.join(labels[int(k)] for k in ties)))
    def quote(s):return "'"+str(s).replace("'","''")+"'"
    root_node=to_tree(Z)
    def write(node,parent_height=None):
        height=float(node.dist)/2
        # Original main-analysis Newick uses nine significant digits for branch lengths.
        suffix='' if parent_height is None else f':{max(0.,parent_height-height):.9g}'
        if node.is_leaf():
            ref=labels[node.id]; extras=attached[ref]
            if not extras:return quote(ref)+suffix
            children=[quote(ref)+':0']+[quote(n)+f':{d:.12g}' for n,d in extras]
            return '('+','.join(children)+')'+suffix
        return '('+write(node.left,height)+','+write(node.right,height)+')'+suffix
    out=Path(out);prefix=out/'固定参考树_插入Unseen'
    prefix.with_suffix('.nwk').write_text(write(root_node)+';',encoding='utf-8')
    pd.DataFrame(records).to_csv(prefix.with_suffix('.csv'),index=False,encoding='utf-8-sig')
    # Render the SAME original linkage, adding one tip split and a new branch per unseen.
    leaf_order=dendrogram(Z,no_plot=True)['leaves']; ymap={};extra_y={};counter=0
    for idx in leaf_order:
        ref=labels[idx];ymap[idx]=counter;counter+=1
        for name,distance in attached[ref]:extra_y[name]=counter;counter+=1
    fig,ax=plt.subplots(figsize=(18,max(7,counter*.24)))
    root_height=float(root_node.dist)/2
    branch_color=family_branch_color_func(Z,labels)
    def draw(node,parent=None):
        x=root_height-float(node.dist)/2
        if node.is_leaf():
            y=ymap[node.id];ref=labels[node.id]
            members=attached[ref]
            if members:
                ys=[y]+[extra_y[n] for n,_ in members]
                ax.plot([x,x],[min(ys),max(ys)],color=branch_color(node.id),lw=.8)
                for name,length in members:
                    ey=extra_y[name]
                    ax.plot([x,x+length],[ey,ey],color='#c23b22',lw=1.2)
                    ax.scatter([x+length],[ey],marker='*',s=45,color='#c23b22',zorder=4)
                    t=ax.annotate(name,(x+length,ey),xytext=(4,0),textcoords='offset points',
                                  va='center',fontsize=8,color=species_color(name))
                    if 'CN_FONT' in globals():t.set_fontproperties(CN_FONT)
            t=ax.annotate(ref,(x,y),xytext=(4,0),textcoords='offset points',
                          va='center',fontsize=7.5,color=species_color(ref))
            if 'CN_FONT' in globals():t.set_fontproperties(CN_FONT)
            return x,y
        lx,ly=draw(node.left,node);rx,ry=draw(node.right,node);y=(ly+ry)/2
        ax.plot([x,x],[ly,ry],color=branch_color(node.id),lw=.8)
        ax.plot([x,lx],[ly,ly],color=branch_color(node.id),lw=.8)
        ax.plot([x,rx],[ry,ry],color=branch_color(node.id),lw=.8)
        return x,y
    draw(root_node)
    ax.invert_yaxis();ax.set_yticks([]);ax.grid(axis='x',alpha=.12,linestyle='--')
    ax.set(title=f'{model_name} | {method_id} | reference-fixed tip grafts',
           xlabel='Original branch lengths; unseen pendant = cosine distance to closest reference')
    ax.spines['right'].set_visible(False);ax.spines['top'].set_visible(False)
    fig.tight_layout()
    try:
        for ext in ['png','svg','pdf']:fig.savefig(prefix.with_suffix('.'+ext),dpi=UNSEEN_SAVE_DPI,bbox_inches='tight')
        from IPython.display import display,Image as NotebookImage
        display(NotebookImage(filename=str(prefix.with_suffix('.png'))))
    finally:plt.close(fig)
    return pd.DataFrame(records)

def run_unseen_experiment():
    global ckpt_cfg
    _total_started=time.perf_counter()
    model_name = str(UNSEEN_MODEL)
    if model_name not in MODEL_REGISTRY:
        raise KeyError(f'未知模型：{model_name}')
    method = next((m for m in AGG_METHODS if m['id'] == UNSEEN_AGG_METHOD), None)
    if method is None:
        raise ValueError('未知AGG_METHOD：' + str(UNSEEN_AGG_METHOD))
    if int(UNSEEN_TOP_FEATURES) < 0:
        raise ValueError('UNSEEN_TOP_FEATURES 必须为0（全维）或正整数')
    feature_mode = 'Full' if int(UNSEEN_TOP_FEATURES) == 0 else f'Top{int(UNSEEN_TOP_FEATURES)}'
    joint_run_dir = f'{UNSEEN_AGG_METHOD}_{UNSEEN_REFERENCE_SPLIT}_{feature_mode}_Joint'
    ckpt_path = Path(UNSEEN_WEIGHT_PATH).expanduser().resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError('指定权重不存在：' + str(ckpt_path))
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    if ckpt.get('model_name') != model_name:
        raise ValueError('checkpoint的模型名称与UNSEEN_MODEL不一致')
    if list(ckpt.get('classes', [])) != list(CLASSES):
        raise ValueError('checkpoint类别顺序与当前manifest不一致；不能混用模型与参照特征')
    if ckpt.get('data_signature') != DATA_SIGNATURE:
        raise ValueError('checkpoint和当前数据划分签名不一致；必须使用同一次训练的参照数据')
    ckpt_cfg = ckpt.get('cfg')
    if not isinstance(ckpt_cfg, dict):
        raise ValueError('checkpoint缺少原训练cfg，无法保证预处理一致')
    expected = ('part', 'chunk_size', 'overlap', 'grayscale', 'edge_enhance',
                'edge_strength', 'edge_radius', 'edge_threshold')
    if any(ckpt_cfg.get(k) != CFG.get(k) for k in expected):
        raise ValueError('当前数据预处理与checkpoint训练配置不同，不能混用参照特征')

    ref_file = ckpt_path.parent / '图块特征.npy'
    if not ref_file.is_file() or not (ckpt_path.parent/'features_finished.json').exists():
        raise FileNotFoundError(f'找不到该权重对应的旧图块特征：{ref_file}；需先运行原特征导出cell')
    ref_all = np.load(ref_file, mmap_mode='r')
    if len(ref_all) != len(manifest):
        raise ValueError('旧图块特征与manifest行数不一致')
    ref_mask = _u_reference_mask(manifest, UNSEEN_REFERENCE_SPLIT)
    ref_idx = np.flatnonzero(ref_mask)
    print(f'Unseen联合分析：参考物种={manifest.iloc[ref_idx]["species"].nunique()}；'
          f'参照Chunk={len(ref_idx)}；独立Unseen输入={len(UNSEEN_SAMPLES)}个')
    if UNSEEN_ENABLE_UMAP and len(ref_idx) < 4:
        raise ValueError('所选参照集图块少于4个，无法计算UMAP')
    if (UNSEEN_ENABLE_TREE or UNSEEN_ENABLE_PREDICTIONS) and len(ref_idx) < 2:
        raise ValueError('参照集图块不足，无法计算最近邻或聚类树')
    meta_ref = manifest.iloc[ref_idx].reset_index(drop=True).copy()
    Xref = (np.asarray(ref_all[ref_idx], dtype=np.float32)
            if UNSEEN_ENABLE_TREE or UNSEEN_ENABLE_UMAP or UNSEEN_ENABLE_PREDICTIONS else None)
    if Xref is not None and not np.isfinite(Xref).all():
        raise ValueError('参照特征存在NaN/Inf')

    
    print('[Unseen] 构建模型、加载最佳权重…',flush=True)
    model, feature_fn, _, _, _, _, feature_dim = prepare_model(model_name, pretrained=False)
    if int(ckpt['input_size']) != int(MODEL_INPUT_SIZE.get(model_name, CFG['input_size'])):
        raise ValueError('checkpoint输入尺寸与模型配置不一致')
    model.load_state_dict(ckpt['state_dict'], strict=True)
    model.eval()
    device = next(model.parameters()).device
    print('[Unseen] 建立图块清单…',flush=True)
    new_meta = _u_make_index(UNSEEN_SAMPLES, ckpt_cfg, manifest)
    _extract_started=time.perf_counter()
    new_X, new_prob = _u_extract_cached(model, feature_fn, new_meta,
                                 int(ckpt['input_size']), tuple(ckpt['mean']), tuple(ckpt['std']),
                                 int(UNSEEN_BATCH_SIZE), device, ckpt_path)
    print(f'[Unseen] 特征阶段完成：{time.perf_counter()-_extract_started:.1f}秒',flush=True)
    if UNSEEN_ENABLE_CAM and UNSEEN_CAM_PER_INDIVIDUAL > 0:
        print('[Unseen] 生成CAM…',flush=True)
        try:
            _cam_target_layer(model, model_name)
            cam_dataset=_UnseenImageDataset(new_meta,int(ckpt['input_size']),ckpt_cfg,
                                             tuple(ckpt['mean']),tuple(ckpt['std']))
            cam_dir=(ckpt_path.parent/'未见个体_UMAP_UPGMA'/
                     joint_run_dir/'CAM')
            cam_dir.mkdir(parents=True, exist_ok=True)
            cam_rows=[]
            selections=_cam_pick_by_individual(new_meta,UNSEEN_CAM_PER_INDIVIDUAL,
                                               UNSEEN_CAM_RANDOM_SEED,ckpt_cfg['part'],'all')
            for subject, indexes in selections:
                for serial, ii in enumerate(indexes, start=1):
                    expected=str(new_meta.iloc[ii]['species'])
                    truth_idx=CLASSES.index(expected) if expected in CLASSES else None
                    img,heat,overlay,pred,idx=_cam_single(
                        model,model_name,cam_dataset[ii],tuple(ckpt['mean']),tuple(ckpt['std']),
                        truth_idx,UNSEEN_CAM_TARGET)
                    out_img=cam_dir/f'{_cam_subject_filename(subject)}_CAM_{serial:03d}.png'
                    _cam_save_figure(img,heat,overlay,out_img,
                                    f'{subject} | target={CLASSES[idx]} | predicted={CLASSES[pred]}')
                    cam_rows.append({'subject_id':subject,'chunk_id':new_meta.iloc[ii]['chunk_id'],
                        'target_species':CLASSES[idx],'predicted_species':CLASSES[pred],
                        'output_file':str(out_img),'image_id':str(new_meta.iloc[ii].get('image_id','')),
                        'random_seed':UNSEEN_CAM_RANDOM_SEED,'part':ckpt_cfg['part']})
            pd.DataFrame(cam_rows).to_csv(cam_dir/'CAM清单.csv',index=False,encoding='utf-8-sig')
            print(f'未见个体Grad-CAM已生成{len(cam_rows)}张：{cam_dir}')
        except NotImplementedError as e:
            print('CAM未执行（结构不支持）：',e)
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    if Xref is not None and new_X.shape[1] != Xref.shape[1]:
        raise ValueError('未见样本与参照样本特征维数不符')

    out = (ckpt_path.parent / '未见个体_UMAP_UPGMA' /
           joint_run_dir)
    out.mkdir(parents=True, exist_ok=True)
    new_meta.to_csv(out / '新个体chunk清单.csv', index=False, encoding='utf-8-sig')
    if UNSEEN_SAVE_FEATURES:
        np.save(out / '新个体chunk特征.npy', new_X)
        np.save(out / '新个体chunk类别概率.npy', new_prob)

    
    
    old_names = old500 = new_leaves = new500 = None
    selection = None
    n_keep = 0
    feature_tag = feature_mode
    if UNSEEN_ENABLE_TREE or UNSEEN_ENABLE_UMAP or UNSEEN_ENABLE_PREDICTIONS:
        old_names, old_agg = agg_one(method, meta_ref, Xref)
        new_leaves, new_agg = [], []
        for subject_name, group in new_meta.groupby('subject_id', sort=True):
            ix = group.index.to_numpy()
            temp = group.copy().reset_index(drop=True)
            temp['species'] = unseen_display_label(subject_name, group['species'].iloc[0])
            leaf_names, embeddings = agg_one(method, temp, new_X[ix])
            if len(leaf_names) != 1:
                raise AssertionError('每个输入字典项应生成一个独立叶节点')
            new_leaves.extend(leaf_names)
            new_agg.append(embeddings[0])

        names = list(old_names) + list(new_leaves)
        if len(names) != len(set(names)):
            raise ValueError('已知物种与Unseen标签重复，请检查输入字典的唯一名称')
        full_vectors = np.vstack([old_agg, np.vstack(new_agg)]).astype(np.float64)
        if not np.isfinite(full_vectors).all():
            raise ValueError('已知+Unseen的聚合特征中出现NaN/Inf')

        dim = full_vectors.shape[1]
        n_keep = dim if int(UNSEEN_TOP_FEATURES) == 0 else min(int(UNSEEN_TOP_FEATURES), dim)
        if n_keep < 2:
            raise ValueError('特征维度至少需要2')
        if n_keep == dim:
            selection = np.arange(dim)
            feature_tag = f'Full{dim}'
        else:
            
            variance = full_vectors.var(axis=0)
            selection = np.sort(np.argsort(variance)[-n_keep:])
            feature_tag = f'Top{n_keep}'
        variance_joint = full_vectors.var(axis=0)
        pd.DataFrame({'feature_index': selection,
                      'variance_on_all_species_and_unseen': variance_joint[selection]}).to_csv(
                          out / f'{feature_tag}_联合特征维度清单.csv', index=False, encoding='utf-8-sig')

        vectors = agg_unit(full_vectors[:, selection])
        if not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) < 1e-12):
            raise ValueError('联合归一化后有无效或零特征向量，无法计算Cosine距离')
        old500 = vectors[:len(old_names)]
        new500 = vectors[len(old_names):]
        print(f'联合计算：已知物种 {len(old_names)} + Unseen {len(new_leaves)} = {len(names)}；'
              f'UMAP联合拟合维度 {dim} -> {n_keep}；原树保持固定，接枝使用全维特征。')


    if UNSEEN_ENABLE_TREE:
        print('[Unseen] 读取原参考树，仅添加Unseen位置标注…',flush=True)
        _u_graft_fixed_reference(ckpt_path,UNSEEN_AGG_METHOD,old_names,old_agg,
                                 new_leaves,np.vstack(new_agg),out,model_name)

    if UNSEEN_ENABLE_UMAP:
        print('[Unseen] 计算UMAP并保存PNG/SVG/PDF；首次执行可能包含编译时间…',flush=True)
        
        
        from matplotlib.lines import Line2D
        um = umap.UMAP(n_neighbors=min(15,len(vectors)-1), min_dist=.12,
                       metric='cosine', random_state=int(ckpt_cfg.get('seed',42)),
                       n_components=2)
        plot_positions = um.fit_transform(vectors)
        display_names = names
        if len(plot_positions) != len(display_names):
            raise AssertionError('联合UMAP坐标数与已知+Unseen标签数不符')
        plot_fams = [family_of(x) for x in display_names]
        unknown = [name for name,f in zip(display_names,plot_fams) if f not in FAMILY_COLORS]
        if unknown: raise ValueError('A6 UMAP未匹配科：'+repr(unknown))
        pd.DataFrame({'name':display_names,'family':plot_fams,
                      'origin':['reference']*len(old_names)+['unseen']*len(new_leaves),
                      'umap_1':plot_positions[:,0], 'umap_2':plot_positions[:,1]}).to_csv(
                      out/f'{feature_tag}_全部物种加Unseen_联合UMAP.csv',index=False,encoding='utf-8-sig')
        fig,ax=plt.subplots(figsize=(18,12))
        for i,name in enumerate(display_names):
            fam=plot_fams[i]; unseen=i>=len(old_names)
            ax.scatter(plot_positions[i,0],plot_positions[i,1],
                       s=125 if unseen else 38, marker='*' if unseen else 'o',
                       c=[FAMILY_COLORS[fam]], edgecolors='black' if unseen else 'none',
                       linewidths=.8 if unseen else 0, zorder=5 if unseen else 3)
            t=ax.annotate(name,(plot_positions[i,0],plot_positions[i,1]),
                          xytext=(4,5), textcoords='offset points', fontsize=7.5 if not unseen else 9,
                          color=FAMILY_COLORS[fam],fontweight='bold' if unseen else 'normal')
            if 'CN_FONT' in globals():t.set_fontproperties(CN_FONT)
        handles=[Line2D([0],[0], marker='o',linestyle='',markersize=8,
                        color=FAMILY_COLORS[f],label=f) for f in FAMILY_COLORS if f in plot_fams]
        handles.append(Line2D([0],[0],marker='*',linestyle='',markersize=11,
                              markerfacecolor='white',markeredgecolor='black',label='Unseen'))
        lg=ax.legend(handles=handles,loc='upper left',bbox_to_anchor=(1.005,1),
                     frameon=False,title='科（固定颜色）')
        if 'CN_FONT' in globals():
            lg.get_title().set_fontproperties(CN_FONT)
            for t in lg.get_texts():t.set_fontproperties(CN_FONT)
        ax.set(title=f'{model_name} | {UNSEEN_AGG_METHOD} | 全部物种 + Unseen 联合UMAP',
               xlabel='UMAP 1',ylabel='UMAP 2')
        ax.grid(alpha=.12,linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        fig.tight_layout()
        for ext in ['png','svg','pdf']:
            fig.savefig(out/f'{feature_tag}_全部物种加Unseen_联合UMAP.{ext}',
                        dpi=UNSEEN_SAVE_DPI,bbox_inches='tight')
        from IPython.display import display, Image as NotebookImage
        display(NotebookImage(filename=str(out/f'{feature_tag}_全部物种加Unseen_联合UMAP.png')))
        plt.close(fig)

    report = None
    if UNSEEN_ENABLE_PREDICTIONS:
        predictions = []
        for subject_name, group in new_meta.groupby('subject_id'):
            ii = group.index.to_numpy()
            p = new_prob[ii].mean(axis=0)
            expected = str(group['species'].iloc[0])
            label = unseen_display_label(subject_name, expected)
            leaf_idx = new_leaves.index(label)
            near_distances = cdist(new500[leaf_idx:leaf_idx+1],
                                   old500, metric='cosine')[0]
            close_index = int(np.argmin(near_distances))
            predictions.append({'subject_id': subject_name, 'true_species': expected,
                                'n_chunks': len(ii), 'in_checkpoint_classes': expected in CLASSES,
                                'pred_species': CLASSES[int(p.argmax())],
                                'pred_prob': round(float(p.max()), 6),
                                'correct_if_known': bool(CLASSES[int(p.argmax())] == expected)
                                                    if expected in CLASSES else None,
                                'closest_reference_species': old_names[close_index],
                                'closest_reference_cosine': float(near_distances[close_index])})
        report = pd.DataFrame(predictions)
        report.to_csv(out / '未见个体评估汇总.csv', index=False, encoding='utf-8-sig')
    print(f'[Unseen] 总耗时：{time.perf_counter()-_total_started:.1f}秒',flush=True)
    print('\n✅ 未见个体实验完成，输出目录：',out.resolve())
    if report is not None:
        from IPython.display import display
        display(report)
    print('说明：Unseen在最近参考物种末端接枝；原参考物种之间的拓扑和枝长保持不变。接枝是相似性近似，不是重新计算的UPGMA。')
    return report


if UNSEEN_SAMPLES:
    UNSEEN_REPORT = run_unseen_experiment()
else:
    print('A6模块已就绪：请在上一个配置Cell填写UNSEEN_SAMPLES，再运行本Cell。')
