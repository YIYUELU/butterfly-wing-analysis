# Butterfly image classification and feature analysis

[简体中文](./README.md) · **English**

This project trains and compares 11 image models on 1024×1024 butterfly wing chunks. It supports front and rear wing regions, checkpoint-based continuation, per-individual CAM, feature analysis, UPGMA and UMAP, and inference on unseen individuals.

## Setup

The reference environment is Linux, Python 3.12, PyTorch 2.8.0, torchvision 0.23.0, CUDA 12.8 and timm 1.0.30. Install the PyTorch build matching your GPU first, then install the remaining packages:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

MambaVision additionally requires a compatible `mambavision` and `mamba-ssm` CUDA environment. Its official dependencies may require a different timm version; this combination has not been verified for the reference environment. Other models do not require it. Check compatibility before installing; the project does not silently replace an unavailable model.

## Data layout

```text
data_root/
  species_name/
    individual_name/
      individual_name-前翅中室.jpg
      individual_name-后翅中室.jpg
```

Point `--data-path` at `data_root`. The image parser recognizes the selected wing-region suffix. Use `--workspace` for pretrained weights, caches and intermediate files. Defaults follow the original AutoDL layout under `/root/autodl-tmp`.

## Running

```bash
python main.py --help
python main.py --data-path /root/autodl-tmp/成图20261024 --parts both --download-weights
python main.py --data-path /root/autodl-tmp/成图20261024 --parts front --models ResNet50,ConvNeXtSmall --mode train
python main.py --data-path /root/autodl-tmp/成图20261024 --parts front --mode analysis --outputs species-tree,species-umap,chunk-umap
python main.py --parts front --mode unseen --unseen-model ResNet50 --unseen-samples unseen_samples.json
```

`--parts` accepts `front`, `rear`, or `both`. `--mode` accepts `all`, `train`, `analysis`, or `unseen`. Training always exports features and test reports; `--outputs` selects optional visualizations. Available output names are `cam`, `species-tree`, `family-tree`, `consensus-tree`, `species-umap`, `chunk-umap`, `heatmap`, `unseen-cam`, `unseen-tree`, `unseen-umap`, `unseen-predictions`, and `unseen-features`. If omitted, notebook defaults are used. `--cam-count` sets the maximum random chunks per individual.

Copy [`unseen_samples.example.json`](./unseen_samples.example.json) to `unseen_samples.json` and replace its sample with your own paths. The selected model's trained checkpoint, reference features, and reference tree for the selected aggregation method must already exist. Supply images of the intended wing region.

## Configuration and results

Edit `MODEL_BATCH_SIZE` and `MODEL_NUM_WORKERS` in [`pipeline/settings.py`](./pipeline/settings.py); values are manual starting points, not measured maxima. `--output-root` and `--experiment` choose the result location. Preserve the experiment name and configuration when resuming. A completed model can reuse its best checkpoint; intermediate checkpoints restore optimizer, scheduler and progress. The default experiment name is `butterfly_wing_experiment`; to resume an earlier experiment, set `--experiment` to its existing name and keep the data and training configuration consistent.

The unseen tree inserts each unseen individual at its nearest reference tip. Original reference topology and pairwise branch lengths are retained; the new branch length is the cosine distance. This is a similarity-based heuristic, not a newly computed UPGMA tree. Unseen UMAP remains a joint fit and can move existing points.

All species enter the selected analysis split. There is no exclusion-list mode. The original two-way split uses the test set during checkpoint selection, so reported test metrics are not an independent final evaluation.

## Project structure

`main.py` orchestrates stage files in `pipeline/`. The stage files intentionally share one execution namespace to retain the Notebook's behavior; they are not independent importable library modules. [`butterfly_notebook.ipynb`](./butterfly_notebook.ipynb) is the corresponding notebook. This is a local working version: GPU end-to-end training has not yet been verified here, and no license has been chosen.
