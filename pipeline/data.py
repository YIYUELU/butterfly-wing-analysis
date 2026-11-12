# Part of the shared butterfly pipeline; launched by main.py.

import json, hashlib, random, shutil, platform
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageFilter, ImageEnhance
from tqdm.auto import tqdm
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from torch import nn
from sklearn.metrics import confusion_matrix, f1_score, classification_report

def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def rgb_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert('RGB')

def parse_record(rel, chosen_part):
    allowed = {'前翅中室', '后翅中室', '顶区'}
    if len(rel.parts) >= 4 and rel.parts[2] in allowed:
        species, individual, part = rel.parts[:3]
        region = part
    elif len(rel.parts) in {2, 3} and '-' in rel.stem:
        species = rel.parts[0]
        individual, region = rel.stem.rsplit('-', 1)
        if len(rel.parts) == 3 and rel.parts[1] != individual:
            raise ValueError(f'个体目录与文件名前缀不一致：{rel}')
        
        aliases = {'右前翅中室': '前翅中室', '右后翅中室': '后翅中室', '顶区（左）': '顶区'}
        part = aliases.get(region, region)
    else:
        return None
    if part != chosen_part:
        return None
    return {'species': species, 'individual': individual, 'subject_id': species+'/'+individual,
            'part': part, 'original_region': region, 'image_id': rel.as_posix()}

def window_boxes(width, height, size, overlap):
    if size < 1 or not 0 <= overlap < 1:
        raise ValueError('chunk_size必须为正整数；overlap必须在[0,1)内。')
    stride = max(1, round(size*(1-overlap)))
    def starts(length):
        return sorted(set(range(0, max(0,length-size)+1, stride)) | {max(0,length-size)})
    return [(x,y,min(x+size,width),min(y+size,height)) for y in starts(height) for x in starts(width)]

class RandomWhiteDust:
    """Randomwhitedust."""
    def __init__(self, cfg):
        self.cfg = cfg
    def __call__(self, image):
        from PIL import ImageDraw, ImageFilter
        c = self.cfg
        if random.random() >= c.get('dust_probability', .5):
            return image
        width, height = image.size
        scale = min(width,height)/384
        layer = Image.new('RGBA',image.size,(255,255,255,0))
        draw = ImageDraw.Draw(layer)
        count = random.randint(*c.get('dust_count',[12,40]))
        for i in range(count):
            
            large = i==1 or (i>1 and random.random()<.25)
            limits = c.get('dust_large_radius',[4,9]) if large else c.get('dust_small_radius',[1,3])
            rx = random.uniform(*limits)*scale
            ry = rx*random.uniform(.65,1.35)
            x,y = random.uniform(0,width-1),random.uniform(0,height-1)
            alpha = round(255*random.uniform(*c.get('dust_opacity',[.3,.85])))
            draw.ellipse((x-rx,y-ry,x+rx,y+ry),fill=(255,255,255,alpha))
        layer = layer.filter(ImageFilter.GaussianBlur(random.uniform(.3,.9)*scale))
        return Image.alpha_composite(image.convert('RGBA'),layer).convert('RGB')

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

class Chunks(Dataset):
    def __init__(self, rows, training=False, cfg=None):
        self.rows = rows.reset_index(drop=True)
        cfg = cfg or {}
        augment = [T.RandomHorizontalFlip(.5), T.RandomVerticalFlip(.5),
                   T.RandomApply([T.RandomRotation(30, interpolation=T.InterpolationMode.BILINEAR)], p=.5),
                   T.ColorJitter(brightness=cfg.get('brightness',.25),
                                 contrast=cfg.get('contrast',.15),
                                 saturation=cfg.get('saturation',.15),
                                 hue=cfg.get('hue',.02)),
                   RandomWhiteDust(cfg)] if training else []
        self.transform = T.Compose([ShapePreprocess(cfg)]+augment+[T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        row = self.rows.iloc[i]
        return self.transform(rgb_image(row.cached_path)), int(row.label)

def worker_seed(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)

def make_loader(rows, cfg, training=False):
    return DataLoader(Chunks(rows,training,cfg), batch_size=cfg['batch_size'], shuffle=training,
                      num_workers=cfg['num_workers'], pin_memory=torch.cuda.is_available(),
                      worker_init_fn=worker_seed, generator=torch.Generator().manual_seed(cfg['seed']))
