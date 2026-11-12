# Part of the shared butterfly pipeline; launched by main.py.

# ============================================================



# ============================================================
OUTPUT_SWITCHES = {
    
    'cam': True,                    
    'cam_count_per_individual': 20,        
    'cam_split': 'all',              
    'cam_target': 'predicted',       # predicted / true
    'species_tree': False,           
    'family_tree': False,            
    'consensus_tree': False,         
    'species_umap': False,           
    'chunk_umap': False,             
    'heatmap': False,                

    
    'unseen_cam': False,            
    'unseen_cam_count_per_individual': 20, 
    'unseen_cam_target': 'predicted',
    'unseen_tree': True,            
    'unseen_umap': True,            
    'unseen_predictions': True,     
    'unseen_save_features': True,   
    'cam_random_seed': 42,  # Shared random seed for per-individual CAM.
}

assert all(isinstance(v, bool) for k, v in OUTPUT_SWITCHES.items()
           if k in {'cam','species_tree','family_tree','consensus_tree',
                    'species_umap','chunk_umap','heatmap','unseen_cam',
                    'unseen_tree','unseen_umap','unseen_predictions',
                    'unseen_save_features'})
for key in ('cam_count_per_individual','unseen_cam_count_per_individual','cam_random_seed'):
    if isinstance(OUTPUT_SWITCHES[key], bool) or not isinstance(OUTPUT_SWITCHES[key], int) or OUTPUT_SWITCHES[key] < 0:
        raise ValueError(f'{key}必须是非负整数')
if OUTPUT_SWITCHES['cam_split'] not in ('all','train','test'):
    raise ValueError('cam_split只能是all/train/test')
for key in ('cam_target','unseen_cam_target'):
    if OUTPUT_SWITCHES[key] not in ('predicted','true'):
        raise ValueError(f'{key}只能是predicted/true')
print('可视化开关：', {k:v for k,v in OUTPUT_SWITCHES.items() if isinstance(v,bool)})


import os,sys,json,shutil
from pathlib import Path
import torch,torchvision

from pathlib import Path
from datetime import datetime
import os, json, random
import numpy as np
import pandas as pd
import torch


WING_PARTS = '前翅中室'  
_PART_OPTIONS = {'前翅中室':['前翅中室'], '后翅中室':['后翅中室'],
                 '两者':['前翅中室','后翅中室']}
if WING_PARTS not in _PART_OPTIONS:
    raise ValueError("WING_PARTS只能填写：前翅中室、后翅中室、两者")
PARTS_TO_RUN = list(_PART_OPTIONS[WING_PARTS])

WORKSPACE = Path(PIPELINE_WORKSPACE)
WORKSPACE.mkdir(parents=True, exist_ok=True)
DATA_PATH = str(WORKSPACE / '成图20261024')  
INPUT_TYPE = 'raw'                           # raw / chunks
EXPERIMENT_NAME = 'parallel_train_08_raw_train_test_xxjs'        
OUTPUT_ROOT = str(WORKSPACE / 'butterfly_results')
WORK_ROOT = str(WORKSPACE / '.butterfly_work')
CACHE_ROOT = str(WORKSPACE / '.butterfly_array_cache')
FORCE_REBUILD = False
IO_WORKERS = 1
CHINESE_FONT_PATH = ''
MODE = 'train'        
REUSE_BEST = True     

CFG = {
    'part':PARTS_TO_RUN[0], 'chunk_size':1024, 'overlap':0.15,
    'input_size':1024, 'val_fraction':0.2, 'holdout_name':'test', 
    'seed':42, 'epochs':30, 'batch_size':2, 'learning_rate':1e-4,
    'weight_decay':1e-4, 'patience':8, 'num_workers':16, 
    'pretrained':True, 'amp':True,
    'brightness':0.20,'contrast':0.15,'saturation':0.5,'hue':0.08,
    'edge_enhance':True,'edge_strength':0.30,'edge_radius':1.2,
    'edge_threshold':3,'grayscale':False,
    'dust_probability':0.0,'dust_count':[12,40],
    'dust_small_radius':[1,3],'dust_large_radius':[4,9],
    'dust_opacity':[0.3,0.85], 'dpi':180,
}


MODEL_NAMES = ['ResNet50',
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

MODEL_BATCH_SIZE = {'ResNet50': 8,
 'DenseNet121': 4,
 'EfficientNetB0': 8,
 'MobileNetV3': 16,
 'ConvNeXtTiny': 4,
 'ViTSmall': 4,
 'SwinTiny': 8,
 'MLPMixerB16': 4,
 'MambaVisionTiny': 4,
 'ConvNeXtSmall': 4,
 'ConvNeXtBase': 2}
MODEL_NUM_WORKERS = {key: CFG['num_workers'] for key in MODEL_NAMES}
CFG.update(accumulation_steps=16, checkpoint_every_updates=50, grad_clip=1.0)


AGG_METHOD_IDS = 'all'                   
TREE_INPUT_SPLIT = 'all'                 # all / train / test
FAMILY_DISTANCE = ('allpairs','centroid')
PLOT_SPECIES_TREE_METHODS = {'M01','M12','M18','M20'}      
PLOT_FAMILY_TREE_METHODS = 'all'         
UMAP_MAX_CHUNKS = 5000                  
UMAP_METHOD_IDS = {'M01','M12','M18','M20'}               
UMAP_N_FEATURES = 500                   

ENABLE_CAM = OUTPUT_SWITCHES['cam']
CAM_IMAGES_PER_INDIVIDUAL = OUTPUT_SWITCHES['cam_count_per_individual']
CAM_RANDOM_SEED = OUTPUT_SWITCHES['cam_random_seed']
CAM_SPLIT = OUTPUT_SWITCHES['cam_split']
CAM_TARGET = OUTPUT_SWITCHES['cam_target']
ENABLE_SPECIES_TREE = OUTPUT_SWITCHES['species_tree']
ENABLE_FAMILY_TREE = OUTPUT_SWITCHES['family_tree']
ENABLE_CONSENSUS_TREE = OUTPUT_SWITCHES['consensus_tree']
ENABLE_UMAP = OUTPUT_SWITCHES['species_umap'] or OUTPUT_SWITCHES['chunk_umap']
ENABLE_SPECIES_UMAP = OUTPUT_SWITCHES['species_umap']
ENABLE_CHUNK_UMAP = OUTPUT_SWITCHES['chunk_umap']
ENABLE_HEATMAP = OUTPUT_SWITCHES['heatmap']
FAMILY_OVERRIDES = {}                   

# ============================================================


# ============================================================
import re
FAMILY_COLORS = {'凤蝶科': '#D55E00', '蛱蝶科': '#0072B2', '粉蝶科': '#E9A11B', '弄蝶科': '#009E73', '灰蝶科': '#B65CA1', '蚬蝶科': '#7655C5'}

FAMILY_SPECIES = {
    '凤蝶科': ['丝带凤蝶', '优越斑凤蝶', '多姿麝凤蝶', '客纹凤蝶', '宽带凤蝶', '巴黎翠凤蝶', '敏芷凤蝶', '斜纹绿凤蝶', '木兰青凤蝶', '柑橘凤蝶', '燕凤蝶', '玉带凤蝶', '玉斑凤蝶', '白斑麝凤蝶', '碎斑青凤蝶', '碧凤蝶', '红珠凤蝶', '红绶绿凤蝶', '绿凤蝶', '绿带翠凤蝶', '臀珠斑凤蝶', '蓝凤蝶', '达摩凤蝶', '青凤蝶'],
    '蛱蝶科': ['中华荨麻蛱蝶', '中环蛱蝶', '二尾蛱蝶', '亚力螯蛱蝶', '华西箭环蝶', '厄箭环蝶', '双星箭环蝶', '双色带蛱蝶', '喜马箭环蝶', '圆翅网蛱蝶', '夜迷蛱蝶', '大二尾蛱蝶', '大帛斑蝶', '大紫蛱蝶', '大蓝闪蝶', '娑环蛱蝶', '娜环蛱蝶', '孔雀蛱蝶', '孤斑带蛱蝶', '帖蛱蝶', '异形紫斑蝶', '弥环蛱蝶', '彩蛱蝶', '心斑箭环蝶', '忘忧尾蛱蝶', '拟斑脉蛱蝶', '散纹盛蛱蝶', '文蛱蝶', '断眉线蛱蝶', '斯巴达箭环蝶', '斯氏绢斑蝶', '新月带蛱蝶', '暮眼蝶', '枯叶蛱蝶', '柳闪紫蛱蝶', '梦幻闪蝶', '烟环蛱蝶', '白兜箭环蝶', '白带枯叶蛱蝶', '白带螯蛱蝶', '白带锯蛱蝶', '白斑迷蛱蝶', '白矩箭环蝶', '白袖箭环蝶', '白钩蛱蝶', '离斑带蛱蝶', '秀蛱蝶', '窄斑凤尾蛱蝶', '箭环蝶', '红老豹蛱蝶', '红锯蛱蝶', '细带闪蛱蝶', '绢斑蝶', '绿豹蛱蝶', '美眼蛱蝶', '芒蛱蝶', '荨麻蛱蝶', '蒺藜纹脉蛱蝶', '虎斑蝶', '蛇眼蛱蝶', '金斑蝶', '金蟠蛱蝶', '针尾蛱蝶', '钩翅眼蛱蝶', '青豹蛱蝶', '黄豹盛蛱蝶', '黎箭环蝶', '黑绢斑蝶', '黑脉蛱蝶'],
    '粉蝶科': ['东亚豆粉蝶', '东方菜粉蝶', '优越斑粉蝶', '兰姬尖粉蝶', '华东黑纹粉蝶', '华西黑纹粉蝶', '大展粉蝶', '奥古斑粉蝶', '宽边黄粉蝶', '报喜斑粉蝶', '橙粉蝶', '灵奇尖粉蝶', '白翅尖粉蝶', '红翅尖粉蝶', '艳妇斑粉蝶', '菜粉蝶', '迁粉蝶', '锯粉蝶', '青园粉蝶', '飞龙粉蝶', '鹤顶粉蝶', '黄尖襟粉蝶'],
    '弄蝶科': ['半黄绿弄蝶', '沾边裙弄蝶', '绿弄蝶', '角翅弄蝶', '越南星弄蝶', '隐纹谷弄蝶'],
    '灰蝶科': ['尖翅银灰蝶', '彩灰蝶', '珍贵妩灰蝶', '酢浆灰蝶', '钮灰蝶', '银线灰蝶'],
    '蚬蝶科': ['波蚬蝶'],
}
SPECIES_FAMILY_MAP = {species: fam for fam, species_list in FAMILY_SPECIES.items()
                      for species in species_list}
assert len(SPECIES_FAMILY_MAP) == 128, '物种配色映射数量应为128'

def unseen_display_label(subject_id, species):
    """Unseen display label."""
    subject_id = str(subject_id).strip()
    species = str(species).strip()
    suffix = subject_id[len(species):].lstrip('_- ') if subject_id.startswith(species) else subject_id
    if not suffix.lower().startswith('unseen'):
        suffix = 'unseen_' + suffix if suffix else 'unseen'
    return f'{species}（{suffix}）'

def family_of(name):
    """Family of."""
    s = str(name).strip().replace(' ', '').replace('　', '').replace('\u200b','')
    if s.startswith('★未见:'):
        s = s.split(':', 1)[1].strip()
    s = re.sub(r'[（(]\s*unseen[^）)]*[）)]\s*$', '', s, flags=re.IGNORECASE)
    s = re.sub(r'[_-]unseen(?:[_-]\d+)?$', '', s, flags=re.IGNORECASE)
    s = re.sub(r'\s*\(n=\d+\).*$', '', s).strip()
    if s in FAMILY_COLORS:
        return s
    if s in globals().get('FAMILY_OVERRIDES', {}):
        return FAMILY_OVERRIDES[s]
    if s in SPECIES_FAMILY_MAP:
        return SPECIES_FAMILY_MAP[s]
    
    if '蚬蝶' in s: return '蚬蝶科'
    if '凤蝶' in s: return '凤蝶科'
    if '粉蝶' in s: return '粉蝶科'
    if '弄蝶' in s: return '弄蝶科'
    if '灰蝶' in s: return '灰蝶科'
    if any(x in s for x in ('蛱蝶','环蝶','眼蝶','闪蝶','斑蝶')):
        return '蛱蝶科'
    return None

species_to_family = family_of

def species_color(name):
    return FAMILY_COLORS.get(family_of(name), '#888888')

def family_branch_color_func(Z, names):
    """Family branch color func."""
    from scipy.cluster.hierarchy import to_tree
    root = to_tree(Z)
    clade_family = {}
    def visit(node):
        if node.is_leaf():
            fam = family_of(names[node.id])
        else:
            left, right = visit(node.left), visit(node.right)
            fam = left if left is not None and left == right else None
        clade_family[node.id] = fam
        return fam
    visit(root)
    return lambda node_id: FAMILY_COLORS.get(clade_family.get(int(node_id)), '#8C929B')

print('统一科配色已加载：', {f: len(s) for f, s in FAMILY_SPECIES.items()})

FAIL_FAST = True                       

# Per-part output paths are initialized by the entry point.
