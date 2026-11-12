# Part of the shared butterfly pipeline; launched by main.py.

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import re
import shutil
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def parse_record(relative_path, part):
    """Parse record."""
    relative_path = Path(relative_path)

    if len(relative_path.parts) < 3:
        return None

    species = relative_path.parts[0]
    individual_folder = relative_path.parts[1]

    
    individual = re.sub(
        r"\s*[（(]\s*\d+\s*[）)]\s*$",
        "",
        individual_folder,
    ).strip()

    if not individual:
        raise ValueError(f"无法识别个体编号：{relative_path}")

    
    stem = re.sub(
        r"\s*[（(]\s*\d+\s*[）)]\s*$",
        "",
        relative_path.stem,
    ).strip()

    _, separator, image_part = stem.rpartition("-")
    if not separator or image_part.strip() != str(part).strip():
        return None

    return {
        "species": species,
        "individual": individual,
        "subject_id": f"{species}/{individual}",
        "image_id": relative_path.as_posix(),
    }


def prepare_fast(root, mode, cfg, cache_root, workers=4, force=False):
    root = Path(root).resolve()

    if not root.is_dir():
        raise FileNotFoundError(root)

    if mode not in {"chunks", "raw"}:
        raise ValueError("INPUT_TYPE只能是chunks或raw")

    signature = {
        "version": 2,  
        "root": str(root),
        "mode": mode,
        "part": cfg["part"],
        "input_size": cfg["input_size"],
    }

    if mode == "chunks":
        
        if (
            not (root / "manifest.csv").exists()
            and (root / cfg["part"] / "manifest.csv").exists()
        ):
            root = root / cfg["part"]

        needed = ["manifest.csv", "classes.json", "chunk_export.json"]
        for name in needed:
            if not (root / name).exists():
                raise FileNotFoundError(
                    f"{root / name}；chunks模式需要本地切块脚本生成的清单。"
                )

        info = json.loads(
            (root / "chunk_export.json").read_text(encoding="utf-8")
        )
        if info["part"] != cfg["part"]:
            raise ValueError("数据部位与配置不一致")

        content = (root / "manifest.csv").read_bytes()
        signature["manifest_sha256"] = hashlib.sha256(content).hexdigest()

        frame = pd.read_csv(root / "manifest.csv", keep_default_na=False)
        classes = json.loads(
            (root / "classes.json").read_text(encoding="utf-8")
        )

        cfg["chunk_size"] = info["chunk_size"]
        cfg["overlap"] = info["overlap"]

        required = {
            "species", "individual", "subject_id",
            "image_id", "chunk_id", "relative_path", "split",
        }
        if not required.issubset(frame.columns):
            raise ValueError(f"清单缺少字段：{required - set(frame.columns)}")

        paths = []
        for rel in frame.relative_path:
            path = (root / rel).resolve()
            if root not in path.parents:
                raise ValueError("清单中有越界路径")
            paths.append(str(path))

        frame["input_path"] = paths

        holdouts = set(frame.split) - {"train"}
        if "train" not in set(frame.split) or len(holdouts) != 1:
            raise ValueError("需要train和一个留出集")

        cfg["holdout_name"] = holdouts.pop()
        if cfg["holdout_name"] not in {"test", "val"}:
            raise ValueError("留出集名必须是test或val")

        jobs = [(path, [(i, None)]) for i, path in enumerate(paths)]

    else:
        signature.update(
            chunk_size=cfg["chunk_size"],
            overlap=cfg["overlap"],
            parser="repeat_photo_same_individual_v2",
        )

        records = []
        jobs = []
        source_stats = []
        extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in extensions:
                continue

            rec = parse_record(path.relative_to(root), cfg["part"])
            if rec is None:
                continue

            with Image.open(path) as image:
                if getattr(image, "n_frames", 1) != 1:
                    raise ValueError(f"不支持多帧图像：{path}")

                
                w, h = image.size
                if image.getexif().get(274) in {5, 6, 7, 8}:
                    w, h = h, w

            stat = path.stat()
            source_stats.append([
                str(path), stat.st_size, stat.st_mtime_ns
            ])

            tasks = []
            for n, box in enumerate(
                window_boxes(w, h, cfg["chunk_size"], cfg["overlap"])
            ):
                tasks.append((len(records), box))
                records.append({
                    **rec,
                    "chunk_id": rec["image_id"] + "#" + str(n),
                    "input_path": str(path),
                    "source_path": str(path),
                    "x0": box[0],
                    "y0": box[1],
                    "x1": box[2],
                    "y1": box[3],
                })

            jobs.append((str(path), tasks))

        if not records:
            raise ValueError(
                "未识别到指定部位原图。"
                "DATA_PATH应指向含物种文件夹的目录，"
                "例如：数据总目录/橙粉蝶/橙粉蝶1（2）/"
                "橙粉蝶1-前翅中室.jpg；"
                "CFG['part']应与文件名中的部位一致。"
            )

        frame = pd.DataFrame(records)
        classes = sorted(frame.species.unique())
        signature["sources"] = source_stats

        print(
            f"识别到 {len(jobs)} 张原图，"
            f"{frame.subject_id.nunique()} 个独立个体，"
            f"{len(classes)} 个物种。"
        )

        cfg["holdout_name"] = "test"
        frame["split"] = "train"
        frame["split_method"] = ""

        for species, group in frame.groupby("species", sort=True):
            subjects = sorted(group.subject_id.unique())
            seed = (
                cfg["seed"]
                + int(hashlib.sha256(species.encode()).hexdigest()[:8], 16)
            ) % 2**32
            rng = np.random.default_rng(seed)

            if len(subjects) > 1:
                
                chosen = subjects[int(rng.integers(len(subjects)))]
                selected = group.index[group.subject_id == chosen]
                method = "held_out_individual"
            else:
                
                if len(group) < 2:
                    raise ValueError(
                        f"{species}只有一个chunk，请减小chunk_size"
                    )

                indices = group.index.to_numpy(copy=True)
                rng.shuffle(indices)
                n_holdout = min(
                    len(indices) - 1,
                    max(1, int(np.ceil(
                        len(indices) * cfg["val_fraction"]
                    ))),
                )
                selected = indices[:n_holdout]
                method = "single_individual_chunk_split"

                print(
                    f"注意：{species}只有一个独立个体，"
                    "沿用原逻辑按图块划分；"
                    "留出结果不能代表新个体上的泛化能力。"
                )

            frame.loc[selected, "split"] = "test"
            frame.loc[group.index, "split_method"] = method

    if len(set(classes)) != len(classes):
        raise ValueError("classes存在重复类别")

    frame["label"] = frame.species.map({
        s: i for i, s in enumerate(classes)
    })

    if frame.label.isna().any() or frame.chunk_id.duplicated().any():
        raise ValueError("类别缺失或chunk重复")

    counts = frame.groupby(["species", "split"]).size().unstack(fill_value=0)
    if (counts == 0).any().any():
        raise ValueError("每个物种必须同时含训练和留出图块")

    
    key = hashlib.sha256(
        json.dumps(signature, sort_keys=True).encode()
    ).hexdigest()[:24]

    folder = Path(cache_root) / key
    folder.mkdir(parents=True, exist_ok=True)
    array_path = folder / "images.npy"
    done = folder / "complete.json"
    shape = (len(frame), cfg["input_size"], cfg["input_size"], 3)

    reuse = False
    if not force and done.exists() and array_path.exists():
        try:
            cached = np.load(array_path, mmap_mode="r")
            reuse = cached.shape == shape and cached.dtype == np.uint8
            del cached
        except (ValueError, OSError):
            pass

    if not reuse:
        if done.exists():
            done.unlink()

        pending = folder / ("images_" + str(time.time_ns()) + ".npy")
        pixels = np.lib.format.open_memmap(
            pending, mode="w+", dtype=np.uint8, shape=shape
        )

        def load_job(job):
            path, tasks = job
            with Image.open(path) as raw:
                if getattr(raw, "n_frames", 1) != 1:
                    raise ValueError(f"不支持多帧图像：{path}")
                im = ImageOps.exif_transpose(raw).convert("RGB")

            for index, box in tasks:
                patch = im if box is None else im.crop(box)
                pixels[index] = np.asarray(
                    patch.resize(
                        (cfg["input_size"],) * 2,
                        Image.Resampling.BILINEAR,
                    )
                )
            return len(tasks)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in tqdm(
                pool.map(load_job, jobs),
                total=len(jobs),
                desc="并行读取→本地数组缓存",
            ):
                pass

        pixels.flush()
        del pixels
        pending.replace(array_path)
        done.write_text(
            json.dumps({"shape": shape, "signature": signature}),
            encoding="utf-8",
        )
    else:
        print("复用本地缓存，无需再次读取源图片。")

    frame["cached_path"] = [
        "array://" + str(i) for i in range(len(frame))
    ]
    print(
        f"缓存大小约 {np.prod(shape) / 1024**3:.2f} GiB；"
        f"共{len(frame)}个图块。"
    )
    return frame, classes, array_path





manifest, CLASSES, ARRAY_PATH = prepare_fast(
    DATA_PATH,
    INPUT_TYPE,
    CFG,
    CACHE_ROOT,
    IO_WORKERS,
    FORCE_REBUILD,
)

PIXELS = np.load(ARRAY_PATH, mmap_mode="r")


def rgb_image(path):
    if str(path).startswith("array://"):
        index = int(str(path).split("://")[1])
        return Image.fromarray(np.array(PIXELS[index], copy=True))

    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def make_loader(rows, cfg, training=False):
    options = {}
    if cfg["num_workers"] > 0:
        options.update(
            persistent_workers=True,
            prefetch_factor=2,
        )

    return DataLoader(
        Chunks(rows, training, cfg),
        batch_size=cfg["batch_size"],
        shuffle=training,
        num_workers=cfg["num_workers"],
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=worker_seed,
        generator=torch.Generator().manual_seed(cfg["seed"]),
        **options,
    )


train_rows = manifest[manifest.split == "train"].reset_index(drop=True)
val_rows = manifest[manifest.split != "train"].reset_index(drop=True)

manifest.to_csv(
    RUN_DIR / "manifest.csv",
    index=False,
    encoding="utf-8-sig",
)
save_json(RUN_DIR / "classes.json", CLASSES)
save_json(RUN_DIR / "config.json", CFG)
save_json(
    RUN_DIR / "run_options.json",
    {
        "input_type": INPUT_TYPE,
        "data_path": str(DATA_PATH),
        "mode": MODE,
        "experiment_name": EXPERIMENT_NAME,
        "reuse_best": REUSE_BEST,
        "models": MODEL_NAMES,
    },
)

print(
    manifest.groupby(["species", "split"])
    .size()
    .unstack(fill_value=0)
    .to_string()
)
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import hashlib





manifest = manifest.copy().reset_index(drop=True)
raw_splits = set(manifest['split'].astype(str).unique())
if not raw_splits.issubset({'train', 'test', 'val'}) or 'train' not in raw_splits:
    raise ValueError(f'原始split存在异常：{sorted(raw_splits)}')

manifest['experiment_split'] = np.where(manifest['split'].astype(str).eq('train'), 'train', 'test')
if set(manifest['experiment_split'].unique()) != {'train', 'test'}:
    raise ValueError('每个实验必须同时具有Train和Test')


checks=[]
for sp, group in manifest.groupby('species', sort=True):
    tr=group[group.experiment_split=='train']
    te=group[group.experiment_split=='test']
    subjects=group.subject_id.astype(str).unique()
    if tr.empty or te.empty:
        raise ValueError(f'{sp} 的 Train 或 Test 为空')
    tr_subjects=set(tr.subject_id.astype(str))
    te_subjects=set(te.subject_id.astype(str))
    if INPUT_TYPE=='raw':
        if len(subjects)>=2:
            if len(te_subjects)!=1 or (tr_subjects & te_subjects):
                raise AssertionError(f'{sp} 多个体划分异常：应只完整留1个个体作Test')
            if len(tr_subjects)!=len(subjects)-1:
                raise AssertionError(f'{sp} 的训练个体数不符合规则')
        else:
            expected_test=min(len(group)-1,max(1,int(np.ceil(len(group)*CFG['val_fraction']))))
            if len(te)!=expected_test:
                raise AssertionError(f'{sp} 单个体的Test数量应为{expected_test}，实际{len(te)}')
    checks.append({'species':sp,'n_individuals':len(subjects),'train_chunks':len(tr),
                   'test_chunks':len(te), 'train_individuals':len(tr_subjects),
                   'test_individuals':len(te_subjects),
                   'split_rule':'leave_one_individual_out' if len(subjects)>1 else 'chunk_80_20'})

train_fit_rows = manifest[manifest.experiment_split=='train'].reset_index(drop=True)
test_rows = manifest[manifest.experiment_split=='test'].reset_index(drop=True)
manifest.to_csv(RESULT_DIR/'同一数据划分_manifest.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(checks).to_csv(RESULT_DIR/'每物种TrainTest划分检查.csv',index=False,encoding='utf-8-sig')
print('数据只包含：', manifest.experiment_split.value_counts().to_dict())
print('物种划分方式：',pd.DataFrame(checks)['split_rule'].value_counts().to_dict())
print('检查结果写入：',RESULT_DIR/'每物种TrainTest划分检查.csv')


s_cols=[x for x in ('species','image_id','subject_id','chunk_id','experiment_split','label') if x in manifest]
DATA_SIGNATURE=hashlib.sha256(manifest[s_cols].astype(str).to_csv(index=False).encode('utf-8')).hexdigest()
print('数据签名：',DATA_SIGNATURE[:16])
