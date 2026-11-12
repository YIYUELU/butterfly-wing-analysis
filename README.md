# Butterfly image classification and feature analysis / 蝶类图像分类与特征分析

This local project trains and compares 11 image models on 1024×1024 butterfly wing chunks. It supports front and rear wing regions, checkpoint-based continuation, per-individual CAM, feature analysis, UPGMA and UMAP, and inference on unseen individuals.

本地项目使用1024×1024蝶类翅区图块训练和比较11个模型，支持前翅和后翅、断点续训、按个体抽样的CAM、特征分析、UPGMA、UMAP及未见个体推理。

## Setup / 环境准备

The reference environment is Linux, Python 3.12, PyTorch 2.8.0, torchvision 0.23.0, CUDA 12.8 and timm 1.0.30. Install the PyTorch build matching your GPU first, then install the remaining packages:

参考环境为Linux、Python 3.12、PyTorch 2.8.0、torchvision 0.23.0、CUDA 12.8及timm 1.0.30。先安装适合显卡的PyTorch，再安装其他依赖：

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

MambaVision additionally requires a compatible `mambavision` and `mamba-ssm` CUDA environment. Its official dependencies may require a different timm version; this combination has not been verified for the reference environment. Other models do not require it. Check compatibility before installing; the project does not silently replace an unavailable model.

MambaVision还需要兼容的 `mambavision`、`mamba-ssm` 和CUDA环境。其官方依赖可能要求不同的timm版本；尚未在参考环境中验证该组合。其他模型不需要这些包。安装前请检查兼容性，程序不会悄悄替换不可用模型。

## Data layout / 数据目录

```text
data_root/
  species_name/
    individual_name/
      individual_name-前翅中室.jpg
      individual_name-后翅中室.jpg
```

Point `--data-path` at `data_root`. The image parser recognizes the selected wing-region suffix. Use `--workspace` for pretrained weights, caches and intermediate files. Defaults follow the original AutoDL layout under `/root/autodl-tmp`.

`--data-path` 指向数据总目录。解析器按所选翅区识别文件名后缀；`--workspace` 保存预训练权重、缓存和中间文件。默认路径沿用原AutoDL的 `/root/autodl-tmp`。

## Running / 运行

```bash
python main.py --help
python main.py --data-path /root/autodl-tmp/成图20261024 --parts both --download-weights
python main.py --data-path /root/autodl-tmp/成图20261024 --parts front --models ResNet50,ConvNeXtSmall --mode train
python main.py --data-path /root/autodl-tmp/成图20261024 --parts front --mode analysis --outputs species-tree,species-umap,chunk-umap
python main.py --parts front --mode unseen --unseen-model ResNet50 --unseen-samples unseen_samples.json
```

`--parts` accepts `front`, `rear`, or `both`. `--mode` accepts `all`, `train`, `analysis`, or `unseen`. Training always exports features and test reports; `--outputs` selects optional visualizations. Available output names are `cam`, `species-tree`, `family-tree`, `consensus-tree`, `species-umap`, `chunk-umap`, `heatmap`, `unseen-cam`, `unseen-tree`, `unseen-umap`, `unseen-predictions`, and `unseen-features`. If omitted, notebook defaults are used. `--cam-count` sets the maximum random chunks per individual.

`--parts` 可选 `front`、`rear`、`both`；`--mode` 可选 `all`、`train`、`analysis`、`unseen`。训练始终导出特征和测试报告；`--outputs` 选择可选图表，支持上述英文名称，省略时沿用Notebook默认设置。`--cam-count` 设置每个个体随机抽取的CAM图块上限。

Copy `unseen_samples.example.json` to `unseen_samples.json` and replace its sample with your own paths. The selected model's trained checkpoint, reference features, and reference tree for the selected aggregation method must already exist. Supply images of the intended wing region.

复制 `unseen_samples.example.json` 为 `unseen_samples.json`，填入自己的个体和路径。所选模型的训练权重、参考特征及所选聚合方法的参考树需预先存在；输入图片应与目标翅区一致。

## Configuration and results / 配置与结果

Edit `MODEL_BATCH_SIZE` and `MODEL_NUM_WORKERS` in `pipeline/settings.py`; values are manual starting points, not measured maxima. `--output-root` and `--experiment` choose the result location. Preserve the experiment name and configuration when resuming. A completed model can reuse its best checkpoint; intermediate checkpoints restore optimizer, scheduler and progress. The default experiment name is `butterfly_wing_experiment`; to resume an earlier experiment, set `--experiment` to its existing name and keep the data and training configuration consistent.

在 `pipeline/settings.py` 中编辑 `MODEL_BATCH_SIZE` 和 `MODEL_NUM_WORKERS`；这些是手动初始值，不是实测最大值。`--output-root` 和 `--experiment` 可设置结果位置。续训时保持实验名和配置一致；已完成模型可复用最佳权重，中断模型从已保存的优化器、学习率和进度继续。默认实验名为 `butterfly_wing_experiment`；如需续训已有实验，请将 `--experiment` 设置为原实验名，并保持数据与训练配置一致。

The unseen tree inserts each unseen individual at its nearest reference tip. Original reference topology and pairwise branch lengths are retained; the new branch length is the cosine distance. This is a similarity-based heuristic, not a newly computed UPGMA tree. Unseen UMAP remains a joint fit and can move existing points.

未见个体树将每个Unseen接到最近参考物种的末端，保留参考物种之间的拓扑和枝长；新增枝长采用余弦距离。这是相似性近似接枝，不是重新计算的UPGMA。Unseen UMAP仍采用联合拟合，原有点的位置可能变化。

All species enter the selected analysis split. There is no exclusion-list mode. The original two-way split uses the test set during checkpoint selection, so reported test metrics are not an independent final evaluation.

所选数据范围内的全部物种参与分析，不使用物种排除模式。原始双划分在训练时使用测试集选择最佳权重，因此最终测试指标并非完全独立评估。

## Project structure / 项目结构

`main.py` orchestrates stage files in `pipeline/`. The stage files intentionally share one execution namespace to retain the Notebook's behavior; they are not independent importable library modules. `butterfly_notebook.ipynb` is the corresponding notebook. This is a local working version: GPU end-to-end training has not yet been verified here, and no license has been chosen.

`main.py` 调度 `pipeline/` 中的步骤文件。为保留Notebook原行为，这些步骤文件有意共享运行命名空间，并非可独立导入的库模块。`butterfly_notebook.ipynb` 是对应Notebook。目前为本地工作版本，尚未在GPU上完成端到端验证，也尚未确定开源许可证。
