# Part of the shared butterfly pipeline; launched by main.py.

# ============================================================



# ============================================================
import os, json
from pathlib import Path

PRETRAINED_ROOT=Path(WORKSPACE)/'pretrained_models'
PRETRAINED_ROOT.mkdir(parents=True,exist_ok=True)


DOWNLOAD_MODEL_NAMES = ['ResNet50',
 'DenseNet121',
 'EfficientNetB0',
 'MobileNetV3',
 'ConvNeXtTiny',
 'ViTSmall',
 'SwinTiny',
 'MLPMixerB16',
 'MambaVisionTiny',
 'ConvNeXtSmall',
 'ConvNeXtBase']


ALLOW_HF_MIRROR_FALLBACK=True

STOP_AFTER_DOWNLOAD_FAILURE=False

PRETRAINED_SPECS = {'ResNet50': {'hub': 'timm/resnet50.a1_in1k', 'file': 'model.safetensors', 'timm_tag': 'resnet50.a1_in1k'},
 'DenseNet121': {'hub': 'timm/densenet121.tv_in1k',
                 'file': 'model.safetensors',
                 'timm_tag': 'densenet121.tv_in1k'},
 'EfficientNetB0': {'hub': 'timm/efficientnet_b0.ra_in1k',
                    'file': 'model.safetensors',
                    'timm_tag': 'efficientnet_b0.ra_in1k'},
 'MobileNetV3': {'hub': 'timm/mobilenetv3_large_100.ra_in1k',
                 'file': 'model.safetensors',
                 'timm_tag': 'mobilenetv3_large_100.ra_in1k'},
 'ConvNeXtTiny': {'hub': 'timm/convnext_tiny.fb_in22k_ft_in1k',
                  'file': 'model.safetensors',
                  'timm_tag': 'convnext_tiny.fb_in22k_ft_in1k'},
 'ViTSmall': {'hub': 'timm/vit_small_patch16_224.augreg_in21k_ft_in1k',
              'file': 'model.safetensors',
              'timm_tag': 'vit_small_patch16_224.augreg_in21k_ft_in1k'},
 'SwinTiny': {'hub': 'timm/swin_tiny_patch4_window7_224.ms_in1k',
              'file': 'model.safetensors',
              'timm_tag': 'swin_tiny_patch4_window7_224.ms_in1k'},
 'MLPMixerB16': {'hub': 'timm/mixer_b16_224.goog_in21k_ft_in1k',
                 'file': 'model.safetensors',
                 'timm_tag': 'mixer_b16_224.goog_in21k_ft_in1k'},
 'MambaVisionTiny': {'hub': 'nvidia/MambaVision-T-1K',
                     'file': 'mambavision_tiny_1k.pth.tar',
                     'timm_tag': None},
 'ConvNeXtSmall': {'hub': 'timm/convnext_small.fb_in22k_ft_in1k',
                   'file': 'model.safetensors',
                   'timm_tag': 'convnext_small.fb_in22k_ft_in1k'},
 'ConvNeXtBase': {'hub': 'timm/convnext_base.fb_in22k_ft_in1k',
                  'file': 'model.safetensors',
                  'timm_tag': 'convnext_base.fb_in22k_ft_in1k'}}

PRETRAINED_PATHS={
    k: PRETRAINED_ROOT / k / spec['file']
    for k,spec in PRETRAINED_SPECS.items()
}

assert set(DOWNLOAD_MODEL_NAMES) <= set(PRETRAINED_SPECS)
print('预训练模型数量:',len(DOWNLOAD_MODEL_NAMES))
for k in DOWNLOAD_MODEL_NAMES:
    print(f'  {k:<18} -> {PRETRAINED_PATHS[k]}')
print('模型仓库地址：')
for k in DOWNLOAD_MODEL_NAMES:
    print(' ', k, 'https://modelscope.cn/models/'+PRETRAINED_SPECS[k]['hub'])

# ============================================================


# ============================================================
from pathlib import Path
import traceback, os, json, time
from safetensors import safe_open
from modelscope.hub.snapshot_download import snapshot_download


os.environ['HF_ENDPOINT']='https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_XET']='1'  
os.environ['HF_HOME']=str(PRETRAINED_ROOT/'hf_cache')

for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
    os.environ.pop(key,None)

def check_downloaded_weight(model_key):
    f=PRETRAINED_PATHS[model_key]
    if not f.is_file() or f.stat().st_size < 1_000_000:
        return False
    if f.suffix=='.safetensors':
        try:
            with safe_open(str(f),framework='pt',device='cpu') as h:
                keys=list(h.keys())
            return len(keys)>10
        except Exception as e:
            print(f'  无效 safetensors: {e}')
            return False
    
    return f.stat().st_size > 50_000_000

def download_one_pretrained(model_key):
    spec=PRETRAINED_SPECS[model_key]
    dest=PRETRAINED_ROOT/model_key
    dest.mkdir(parents=True,exist_ok=True)
    f=PRETRAINED_PATHS[model_key]
    if check_downloaded_weight(model_key):
        return 'cached',str(f)
    if f.exists():
        print('  已有文件未通过校验，删除并重新下载：',f)
        f.unlink()
    errors=[]

    
    try:
        src=snapshot_download(model_id=spec['hub'],local_dir=str(dest),
                              allow_file_pattern=[spec['file']],max_workers=1)
        got=Path(src)/spec['file']
        if got.is_file() and got.resolve()!=f.resolve():
            import shutil
            shutil.copy2(got,f)
        if not check_downloaded_weight(model_key):
            raise RuntimeError('ModelScope 未返回完整有效的指定权重文件')
        return 'ModelScope',str(f)
    except Exception as e:
        errors.append('ModelScope: '+str(e)[:350])
        print('  ModelScope 失败:',str(e)[:200])

    
    if ALLOW_HF_MIRROR_FALLBACK:
        try:
            from huggingface_hub import hf_hub_download
            got=Path(hf_hub_download(repo_id=spec['hub'],filename=spec['file'],
                                     local_dir=str(dest),endpoint='https://hf-mirror.com'))
            if got.resolve()!=f.resolve():
                import shutil
                shutil.copy2(got,f)
            if not check_downloaded_weight(model_key):
                raise RuntimeError('HF-Mirror 返回的文件缺失或损坏')
            return 'HF-Mirror',str(f)
        except Exception as e:
            errors.append('HF-Mirror: '+str(e)[:350])
            print('  HF-Mirror 失败:',str(e)[:200])

    return 'FAILED',' | '.join(errors)


# ============================================================


# ============================================================
import torch
from safetensors.torch import load_file as load_safetensors

CLASSIFIER_PREFIXES=('fc.', 'classifier.', 'head.', 'head_dist.', 'last_linear.', 'pre_logits.fc.')

def _classifier_key(k):
    return any(k.startswith(x) for x in CLASSIFIER_PREFIXES)

def require_local_pretrained(model_key):
    if model_key not in PRETRAINED_PATHS:
        raise KeyError('未配置预训练模型：'+model_key)
    f=PRETRAINED_PATHS[model_key]
    if not check_downloaded_weight(model_key):
        raise FileNotFoundError(
            f'{model_key} 本地预训练缺失/无效：{f}\n'
            f'请运行前面 0C 下载 Cell，或手动下载 {PRETRAINED_SPECS[model_key]["hub"]} 的 '
            f'{PRETRAINED_SPECS[model_key]["file"]} 上传到该目录。'
        )
    return f

def load_local_timm_pretrain(model, model_key):
    path=require_local_pretrained(model_key)
    state=load_safetensors(str(path),device='cpu')
    if all(k.startswith('module.') for k in state):
        state={k[len('module.'):]:v for k,v in state.items()}
    model_state=model.state_dict()
    compatible={k:v for k,v in state.items()
                if k in model_state and tuple(v.shape)==tuple(model_state[k].shape)}
    core_keys=[k for k in model_state if not _classifier_key(k)]
    n_all=sum(model_state[k].numel() for k in core_keys)
    n_loaded=sum(model_state[k].numel() for k in core_keys if k in compatible)
    ratio=n_loaded/max(1,n_all)
    mismatch=[k for k,v in state.items() if k in model_state and v.shape!=model_state[k].shape and not _classifier_key(k)]
    if mismatch or ratio < 0.99:
        raise RuntimeError(
            f'{model_key} 预训练与现有模型架构不匹配：骨干参数覆盖率={ratio:.2%}，'
            f'非分类头维度冲突={mismatch[:8]}。禁止悄悄随机初始化。'
        )
    model.load_state_dict(compatible,strict=False)
    print(f'  [LOCAL] {model_key} 加载: {path.name}，骨干参数覆盖率={ratio:.2%}')
    return model

print('离线预训练加载工具已就绪，所有模型初始化将使用 pretrained=False + 本地加载。')
