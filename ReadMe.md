Input-Aligned Visual Transformer Fine-Tuning Library
================

This repository provides a codebase implementing the methods described
in the paper titled **“Enhancing LULC Classification through
Input-Aligned Transfer Learning”**. The library includes components of
input alignment for customizing pretrained visual transformers and
baseline UNet, DeepLabV3+ and VMamba-UNet training workflows, and
systematic hyperparameter optimization.

<p align="center">

<img src="figs/GraphAbs.png" alt="Input-aligned System Framework" width="900">
</p>

## 🎯 Contributions

### 1.1 Input Alignment Module

A flexible input-aligned module (implemented in
`ResidualConvProjection`) adapts pretrained visual transformers like
Swin UNet, Double Swin T, and SegFormers.

**Key Features:**

- Series of residual convolutional blocks with shortcuts
- Supports gradient stabilization to prevent vanishing or explosion
- Fully configurable number of residual blocks for varying complexities

### 1.2 Adaptors for Pretrained Transformers

Input alignment adaptors are defined for: - Swin UNet (`pre_swinunet`) -
Double Swin T (`pre_doubleswint`) - SegFormer (`pre_segformer`) - vision
Mamba-Unet (`pre_vmunet`) - … … any other pretrained visual models

**Four input alignment modes:**

- Bypass (vanilla)
- 2D Convolution
- Linear Projection
- Multi-Residual Convolution Projection

Includes a shortcut mechanism (`torch.sum`) for gradient flow
enhancement and provides different optimization strategies for aligning
specific modules or fine-tuning the full model.

### 1.3 Preprocessing and Sampling Modules

- Provides the program to automatically sample the batches of small
  patch from the large images
- Includes argparse-based configuration for hyperparameters and custom
  testing setups
- Includes the split of training and testing samples to automatically
  select samples and record them in the local files. Just load the
  original training and testing samples if such local files already
  exists.

### 1.4 Training Modules

- Individual training flows for transformers, vision Mamba and baseline
  CNNs
- Includes argparse-based configuration for hyperparameters and custom
  testing setups
- A standardized shell script for running any pretrained input-aligned
  or pure baseline models

### 1.5 Hyperparameter Optimization

- Automatic testing via shell scripts for systematic hyperparameter
  exploration
- Gradual refinement of values (learning rates, number of residual
  blocks, clip values) to identify optimal configurations efficiently

## 🔁 Data, Preprocessing and Reproducibility

### Code and data availability

| Item | Location |
|----|----|
| Source code | <https://github.com/lspatial/tralignlearner> (release tag: V2.0) |
| Trained models | <https://huggingface.co/lspatial2025/tf_aligned> |
| DeepGlobe Land Cover | <https://www.kaggle.com/datasets/balraj98/deepglobe-land-cover-classification-dataset> |
| GID | <https://x-ytong.github.io/project/GID.html> |
| ISPRS Potsdam | <https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx> |
| OHID-1 | <https://www.kaggle.com/datasets/rusabsarmun/ohid-1-hyperspectral-image-dataset> |
| Meishan | Meishan dataset: Access is restricted by the partner organization’s data policy. For access requests, contact <lspatial@gmail.com>. |
| Swin-Unet pretrained weights | <https://github.com/HuCaoFighting/Swin-Unet/blob/main/README.md> |
| SegFormer pretrained weights | <https://github.com/NVlabs/SegFormer> |
| Double Swin T pretrained weights | <https://github.com/HSG-AIML/SSLTransformerRS> |
| VMamba-Unet pretrained weights | <https://github.com/JCruan519/VM-UNet> |

### Datasets and band selection

#### Table: Summary of datasets used for LULC classification experiments

| Dataset | Study region | Bands | Res. (m) | Level | Land use classes |
|:---|:---|:---|:---|:---|:---|
| GID | China | RGB+NIR | 0.8 | First | Built-up, farmland, forest, meadow, water |
| GID | China | RGB+NIR | 0.8 | Second | Industrial, garden, arbor, paddy field, irrigated field, etc. |
| Potsdam | Germany | RGB+NIR | 0.05 | – | Impervious surfaces, buildings, low vegetation, trees, cars, clutter |
| DeepGlobe<sup>a</sup> | SE and S Asia | RGB | 0.5 | – | Urban areas, agriculture, rangeland, forest, water bodies, barren land |
| OHID-1 | Zhuhai, China | Hyperspectral (32 bands, 400–1000 nm) | 10 | – | Building, farmland, forest, water, fish shed |
| Meishan | Meishan, China | RGB | 1 | First | Farmland, woodland, residence, transportation, water, garden, industry, commerce, public |
| Meishan | Meishan, China | RGB | 1 | Second | Paddy, irrigated, orchard, bamboo, river, arbor, shrub |

<sup>a</sup> DeepGlobe was evaluated for multi-class semantic
segmentation; the other datasets, including the Meishan application,
were evaluated for binary semantic segmentation.

The input channel number is set by `--origin_input_dim`; the channel
number expected by the pretrained backbone is set by `--pre_input_dim`.

### Resampling

- **Spatial Resolution:**Images are automatically resized to a target
  resolution. Set –image_size to resize the samples to a custom size
  such as 224, the default input size of the pretrained Swin-Unet.

- **Interpolation:** Continuous RGB/multispectral images use **bilinear
  interpolation**, whereas discrete semantic label masks use
  **nearest-neighbor interpolation** to preserve exact integer class IDs
  without introducing intermediate values.

### Patch Sampling

| Setting | Value |
|----|----|
| Patch size | `224 × 224` pixels |
| Stride & edge handling | `224` pixels (non-overlapping); boundary windows are shifted inward at image edges to maintain full `224 × 224` dimensions without padding |
| Border margin | `--border 0` (no outer border cropping) |
| No-data handling | Patches containing any no-data pixels are discarded (rejection threshold = `1` pixel) |
| Positive patch criterion (binary) | Target-class pixel fraction greater than `0.01` (`1%` of patch pixels) |
| Class balancing & split | Controlled via `--fprop` (skip probability for full-positive patches), `--nprop` (inclusion probability for full-negative patches), and `--sprop` (training split proportion); see Section 2.1 |
| RGB-to-class mapping | Defined via `--clsmap_file` (`data/datamapping.py`) |

### Train/test split

- **Default split parameters:** Training scripts use
  `--split 0.66 --split_seed 1` by default in the shell scripts (or
  `--sprop` during patch sampling), persisting split lists to local
  files and reusing them automatically if those files already exist.
- **Split unit & leakage control:** Splits are performed at the
  **source-image** level; when splitting at the patch level, patches
  from the same source image may appear across train and test sets.
- **Validation & model selection:** **Test/val metrics are evaluated
  periodically to select the best checkpoint, e.g., best mIoU / loss on
  the held-out evaluation split**.

### Normalization and augmentation

- **Intensity scaling:** Raw pixel intensities are scaled to `[0, 1]` by
  dividing by `255.0` .
- **Training augmentation (`--augment`):** Enabled during training. By
  default, each image gets a random crop resized to the target image
  size, a random horizontal flip, and a random brightness and contrast
  change (applied to 20% of samples). To use your own augmentations,
  edit `default_transform()` in `data/dataset.py` or pass a custom
  `transform`.
- **Test data augmentation:** None; evaluation runs on unaugmented
  `[224 × 224]` patches.

### Training settings

| Setting | Value |
|----|----|
| Input size | `224 × 224` |
| Random seed | `--seed 1`, deterministic cuDNN (`deterministic=1`) |
| Optimizer | SGD (momentum `0.9`, weight decay `0.0001`) or Adam |
| Learning-rate schedule | Polynomial decay (`power = 0.9`) |
| Batch-size scaling | Effective learning rate scales as `base_lr × (batch_size / 24)` when `batch_size` is a multiple of `6` other than `24` (for example, `0.01` becomes `0.04` at `batch_size = 96`) |
| Gradient clipping | Clipping by value using `--clip_value` (for example, `0.008` or `0.01`) |
| Loss | Binary: `DiceBCELoss` (`metric/lossmetrics.py`); Multiclass: `0.3 × CrossEntropyLoss(weight=weight) + 0.6 × LovaszLoss(mode="multiclass")` (`weight` applied when `num_classes == 7`, `None` otherwise) |
| Metrics | Per-class IoU and mean IoU (MIoU), PA, precision, F1, recall. |
| Software and hardware | Python `3.12`, PyTorch 2.1/ Cuda 12.1,with rasterio, albumentations, segmentation-models etc.; trained on NVIDIA GPUs (RTX 4090 40G plus A100 40G) |

## 📚 Library Overview

### 2.1 Data Sampling

Splits images and labels into patches (224x224) with parallel execution
support.

**Implementation:**

- Function: `data.patchsampling.parpatchSampling`
- Script: `maindatasampling.py`
- Arguments:
  - `--data_name`: Dataset name
  - `--img_src`: Directory containing corresponding images
  - `--label_src`: Directory containing corresponding labels
  - `--output_dir`: Directory to save sampled patches
  - `--img_exts`: List of image file extensions to consider
  - `--mask_exts`: List of mask file extensions to consider
  - `--seed`: Random seed for reproducible patch sampling
  - `--clsmap_file`: Optional file for class mapping RGB values
  - `--border`: Border size for patch sampling
  - `--multicls`: Flag for multiclass classification
  - `--fprop`: Probability of skipping a full positive instance
  - `--nprop`: Probability of including a full negative instance
  - `--sprop`: Proportion of samples to be used for training
  - `--output_root`: Root directory for saving the sampled patches

`--fprop`, `--nprop` and `--sprop` control how many fully positive and
fully negative patches are kept and the training proportion, which
balances positive and negative samples.

**Usage example:**

``` bash
python maindatasampling.py --data_name GID --img_src ./data/GID/images --label_src ./data/GID/labels \
    --output_dir ./data/GID/patches --img_exts .tif .jpg --mask_exts .png \
    --seed 42 --clsmap_file ./data/GID/class_mapping.txt --border 0 \
    --multicls --fprop 0.5 --nprop 0.5 --sprop 0.8 --output_root ./data/GID/patchsamples
```

### 2.2 Input Alignment Module

**Class:** `ResidualConvProjection` in `model.projection_mconvres.py`

Adapts input feature maps to match pretrained transformers.

**Class:** `IAFT2Base` in `model.iaft2base.py`

Basic class for input-aligned fine-tuning of pretrained transformers,
providing methods for selecting an alignment way with relevant
arguments, forward propagation and parameter management. The class is
designed to be extended by specific pretrained models’ adaptors, such as
Swin UNet, Double Swin T, SegFormer, and Vision Mamba-Unet.

### 2.3 Adaptors for Pretrained Transformers

**Classes:** - `pre_swinunet.preSwinUnet` -
`pre_doubleswint.preDoubleTSwinT` - `pre_segformer.preSegFormer` -
`pre_vmunet.preVMUNet`

### 2.4 Training Modules for Input-Aligned Transformers

**Scripts:** - `swinunet_train.py` - `doubleformer_train.py` -
`segformer_train.py` - `vmunet_train.py` - **Shared configuration:**
`buildargs.py` - **Shared utilities:** `trainer.py`

#### Example Training Command (Stage One):

``` bash
python swinunet_train.py --target_land industry --batch_size 24 --gpu 0 \
    --pretrained_base_file swin_tiny_patch4_window7_224.pth --input_align_way mconvres \
    --optimizer sgd --learn_para inalign_decoder --base_lr 0.01 \
    --output_root ./test_swinunet_res --max_epochs 180 --clip_value 0.01 \
    --duty_flag swinunet_stageone_test
```

The above command initiates the first-stage training for the industry
land-use class using Swin Unet:

- **Pretrained Base:** `swin_tiny_patch4_window7_224.pth`
- **Input Alignment Method:** Multi-residual convolution (`mconvres`)
- **Optimization Strategy:** Parameters of the input alignment and
  decoder layers will be optimized
- **Optimizer:** Stochastic Gradient Descent (SGD)
- **Hyperparameters:**
  - Initial learning rate: 0.01
  - Gradient clipping value: 0.01
  - Training epochs: 180
  - Default learning rate decay strategy: polynomial (power=0.9)
  - Default binary cross-entropy loss for binary classification
  - Default kernel size: 3 for residual convolution blocks
- **Output Directory:** Results saved in
  `./test_swinunet_res/swinunet_stageone_test`

#### Example Training Command (Stage Two):

``` bash
python swinunet_train.py --target_land industry --batch_size 24 --gpu 0 \
    --input_align_way mconvres --pretrained_file ./test_swinunet_res/swinunet_stageone_test/model/model_statedict_best.tor \
    --optimizer sgd --learn_para all --base_lr 0.01 --output_root ./test_swinunet_final \
    --max_epochs 180 --clip_value 0.01 --duty_flag swinunet_stagetwo_test
```

The above command performs second-stage training for Swin Unet, where
the model trained in the first stage is further fine-tuned:

- **Pretrained Model:** Uses the best model from the first stage
  (`<stage-one output>/model/model_statedict_best.tor`)
- **Optimization Strategy:** All model parameters, including the input
  alignment module, decoder, and transformer, will be fine-tuned
- **Optimizer:** Stochastic Gradient Descent (SGD)
- **Hyperparameters:**
  - Initial learning rate: 0.01
  - Gradient clipping value: 0.01
  - Training epochs: 180
  - Default learning rate decay strategy: polynomial (power=0.9)
  - Default binary cross-entropy loss for binary classification
  - Default kernel size: 3 for residual convolution blocks
- **Output Directory:** Results saved in
  `./test_swinunet_final/swinunet_stagetwo_test`

We also explain <a href="./index.html" target="_blank">the spatial
inductive bias in CNNs</a> that is absent in visual Transformers.

### 2.5 Training Modules for Baseline CNNs

**Scripts:** - `unet_train.py` - `deeplab3plus_train.py`

### 2.6 Shell Script for Systematic Testing

**Script:** `smodel2train.sh`

Automates hyperparameter optimization and multi-stage fine-tuning.
Depending on the configuration of other hyperparameters, such as the
optimizer, the number of residual convolution layers, and their channel
sizes, the command can generate multiple results for comparative
analysis.

#### Example Shell Command for the baseline UNet:

``` bash
./smodel2train.sh --rootpath ./unet_output --data_root ./data/forest_land --target_land  forest --num_classes 1 --gpu 0 --batch_size 128 --model unet --basic_lr 0.01 --max_epoch 200
```

#### Example Shell Command for Swin UNet (Two-Stage Training):

``` bash
./smodel2train.sh  --rootpath ./swinunet_modeling_output --data_root ./data/forest  --target_land  forest --num_classes 1 --gpu 0 --batch_size 128 --doublestage true --basic_lr_stage1 0.01 --basic_lr_stage2 0.01 --max_epoch_stage1 100 --max_epoch_stage2 200
```

The shell script enables systematic hyperparameter optimization by
allowing users to define configurable ranges for critical model
parameters. Researchers can automatically explore and compare different
combinations of optimizers (SGD vs. Adam), initial learning rates and
their schedulers, gradient clipping values, and residual convolution
configurations to identify the most effective settings for their
specific semantic segmentation task.

## 🛠️ Installation

``` bash
git clone https://github.com/lspatial/tralignlearner.git
cd tralignlearner

conda create -n tralign python=3.10 -y
conda activate tralign
conda install -c conda-forge gdal -y
pip install torch torchvision    # choose the build that matches your CUDA version
pip install numpy pandas scipy matplotlib tqdm sympy einops timm yacs h5py \
    tensorboardX torchmetrics Pillow rasterio albumentations opencv-python \
    segmentation-models-pytorch transformers
```

VMamba-UNet additionally needs **\[TODO: mamba-ssm / causal-conv1d
versions\]**.

## 🚀 Quick Start

Here, we use the DeepGlobe dataset as an example to demonstrate the
whole process, from data download, preprocessing, sampling to training
and testing, including binary sampling and training of binary semantic
segmentation, as well as multiclass sampling and training of multiclass
semantic segmentation.

3.1. **Download the DeepGlobe dataset:**

``` bash
# Download the dataset from the official source and extract it to a local directory
python download_deepglobe.py --output_dir ./data/DeepGlobe
```

3.2. **Prepare your data:** This step mainly involves sampling patches
from the large images and labels, which can be done using the provided
`maindatasampling.py` script. The script will create a balanced dataset
of patch samples for training and testing through setting up the
probability or proportion of sampling full positive and negative
examples. According to the learning target, you can choose to sample for
binary or multiclass classification. The sampled patches will be saved
in the specified output directory.

Binary semantic segmentation:

``` bash
python maindatasampling.py --data_name deepglobe --img_src ./data/DeepGlobe/train --label_src ./data/DeepGlobe/train  --output_root ./data/DeepGlobe/patches --img_exts _sat.jpg --mask_exts _mask.png   --seed 1 --clsmap_file ./data/DeepGlobe/class_dict.csv --border 0  --fprop 0.5 --nprop 0.5 --sprop 0.66
```

Multiclass semantic segmentation:

``` bash
python maindatasampling.py --data_name deepglobe --img_src ./data/DeepGlobe/train --label_src ./data/DeepGlobe/train  --output_root ./data/DeepGlobe/patches_multicls --img_exts _sat.jpg --mask_exts _mask.png   --seed 1 --clsmap_file ./data/DeepGlobe/class_dict.csv --border 0  --fprop 0.5 --nprop 0.5 --sprop 0.66 --multicls
```

3.3 **Train a baseline model:** We can execute the following command to
train a baseline model, such as UNet, DeepLabV3+, SwinUnet or
VMamba-Unet etc. on the sampled patches. The training process will be
automatically handled by the script, including data loading, model
initialization, and optimization. You can also customize the
hyperparameters, such as learning rate, batch size, and number of
epochs, by modifying the command line arguments.

Here we execute a SwinUnet training command (single stage, pretrained
backbone, no input alignment) as an example, which will train a binary
semantic segmentation model for the forest land-use class using the
sampled patches from the DeepGlobe dataset. The trained model will be
saved in the specified root path.

``` bash
./smodel2train.sh --rootpath ./deepglobe_dset/swinunet_vallina --model swinunet --data_root ./data/DeepGlobe/patches/deepglobe/samples_border_0/forest_land/scheme0 --target_land  forest --num_classes 1 --gpu 0 --batch_size 128
```

Here we execute a SwinUnet training command (single stage, pretrained
backbone, no input alignment) as an example, which will train a
multiclass semantic segmentation model for all the land-use classes
using the sampled multiclass patches from the DeepGlobe dataset. We also
give all the land-use names (7 in total). The trained model will be
saved in the specified root path.

``` bash
./smodel2train.sh --rootpath ./deepglobe_dset/swinunet_vallina_multicls --model swinunet  --data_root ./data/DeepGlobe/patches_multicls/deepglobe/samples_border_0_mclass/scheme_multicls --target_land  background urban agriculture rangland forest water barren  --num_classes 7 --gpu 0 --batch_size 128
```

Use –model to choose the network: swinunet (default), segformer,
doubleswint, vmunet, unet or deeplab3+.

3.4 **Train a model (two-stage approach):** The shell script
(smodel2train.sh) can also be used to train a model with the two-stage
approach, which first trains the input alignment module and then
fine-tunes the full model. By seting up the parameter, –doublestage as
true, you enter the two-stage modeling. The script will automatically
handle the two stages of training, including loading the pretrained
weights, optimizing the input alignment module, and fine-tuning the full
model. You can also customize the hyperparameters for each stage by
modifying the command line arguments, including different traning
epoches and learning rate etc. for the two stages.

The next command will train a SwinUnet model of binary semantic
segmentation with the input alignment module of MRCB (residual
convolution layers: 5) for the forest land-use class using the sampled
patches from the DeepGlobe dataset. The trained model will be saved in
the specified root path. The double stage training will be automatically
handled by the script, including loading the pretrained weights,
optimizing the input alignment module, and fine-tuning the full model.
You can also customize the hyperparameters for each stage by modifying
the command line arguments, including different traning epoches and
learning rate etc. for the two stages. The first stage epoch is 100 and
the second stage epoch is 200.

``` bash
./smodel2train.sh --rootpath ./deepglobe_dset/swinunet_aligned_mconvres --data_root ./data/DeepGlobe/patches/deepglobe/samples_border_0/forest_land/scheme0 --target_land  forest --num_classes 1 --gpu 0 --batch_size 24 --doublestage true  --input_align_way mconvres --npreslayer 5  --max_epoch_stage1 100 --max_epoch_stage2 200
```

The next command will train a SwinUnet model of multiclass semantic
segmentation with the input alignment module of MRCB (residual
convolution layers: 5) for all the land-use classes using the sampled
multiclass patches from the DeepGlobe dataset. The trained model will be
saved in the specified root path. The double stage training will be
automatically handled by the script, including loading the pretrained
weights, optimizing the input alignment module, and fine-tuning the full
model. You can also customize the hyperparameters for each stage by
modifying the command line arguments, including different traning
epoches and learning rate etc. for the two stages. Similar training
epoches are set for the two stages, 100 for the first stage and 200 for
the second stage. The land-use names are also given (7 in total).

``` bash
./smodel2train.sh --rootpath /sdc/deepglobe/swinunet_aligned_mconvres_multicls --data_root ./data/DeepGlobe/patches_multicls/deepglobe/samples_border_0_mclass/scheme_multicls --target_land background urban agriculture rangland forest water barren --num_classes  7 --gpu 1 --batch_size 96 --input_align_way mconvres --npreslayer 5 --doublestage true --max_epoch_stage1 100 --max_epoch_stage2 200 
```

Alternatively, you can skip patch sampling and train directly on the
original images, which are resized to a target size (default: `224`)
with `--image_size`:

``` bash
./smodel2train.sh \
  --target_land urban_land agriculture_land rangeland forest_land water barren_land unknown \
  --rootpath /sdc/tralgined_test2026_deepglobe_whole \
  --data_root /sde/deepglobe_land_cover/train \
  --colormap_fl /sde/deepglobe_land_cover/class_dict.csv \
  --image_ext _sat.jpg --label_ext _mask.png \
  --num_classes 7 --unknown_label 6 \
  --image_size 224 --batch_size 24 --gpu 1
```

For multiclass segmentation, also provide a colormap file
(`--colormap_fl`) that maps each land-use class to its mask color. It is
a CSV with one row per class (`name,r,g,b`), and the row order sets the
class index. Pixels whose color is not in the file get the label given
by `--unknown_label`.

You can also customize the hyperparameters for each stage by modifying
the command line arguments or the shell script, including different
traning epoches and learning rate etc. for the two stages.

3.5 **Hyperparameters optimization:** We also developed the shell script
(`main2modelgrid.sh`) to automatically explore the hyperparameter space
for the input-aligned fine-tuning of pretrained visual transformers. The
script can be configured to test different combinations of optimizers,
learning rates, gradient clipping values, and residual convolution
configurations. By running the script, you can systematically evaluate
the performance of various hyperparameter settings and identify the
optimal configuration for your specific semantic segmentation task.

``` bash
# preview commands only
./main2modelgrid.sh --doublestage true --dry_run true
```

Each option such as `--clip_val` or `--npreslayer` accepts several
values. Finished runs are marked and skipped on restart, and logs are
saved in `<rootpath>/logs/`. Set `--data_root` and `--rootpath` for your
system.

``` bash
# two-stage grid
 ./main2modelgrid.sh --gpu 1 --doublestage true \
  --clip_val 0.005 0.008 0.01 --npreslayer 5 6 --basechannel_inres 3 5 \
  --basic_lr_stage1 0.005 0.01 --basic_lr_stage2 0.008 > grid.out 2>&1 &
```

``` bash
# 7-class single-stage grid
./main2modelgrid.sh --gpu 1 --num_classes 7 --batch_size 96 \
  --data_root /sde/deepglobe_mcls/deepglobe/samples_border_0_mclass/scheme_multicls \
  --target_land background urban agriculture rangland forest water barren \
  --basic_lr 0.01 0.02 --clip_val 0.005 0.008 --rootpath /sdc/tralgined_test2026_multicls
```

## 📁 Project Structure

    ├── data/
    │   ├── datamapping.py            # Data mapping 
    │   ├── dataset.py                # Data dataset class for loading and preprocessing
    │   └── patchsampling.py          # Data preprocessing utilities for patch sampling 
    ├── metric/
    │   ├── lossmetrics.py           # Loss metrics for evaluation
    │   ├── miou.py                  # MIoU metric for evaluation
    │   └── semetrics.py             # Semantic metrics for evaluation
    ├── model/
    │   ├── Transformer_SSL           # Basic Self-supervised learning modules for pretrained vision transformers
    │   ├── vmunet                   # Basic vision Mamba-Unet modules
    │   ├── dtransformer_config.py    # Configuration for Double Swin T
    │   ├── iaft2gbase.py             # Base class for input-aligned fine-tuning of pretrained transformers or other models 
    │   ├── projection_mconvres.py    # Input alignment module
    │   ├── pre_swinunet.py          # Swin UNet adaptor
    │   ├── pre_doubleswint.py       # Double Swin T adaptor
    │   ├── pre_segformer.py         # SegFormer adaptor
    │   ├── pre_vmunet.py            # Vision Mamba-Unet adaptor
    │   └── gunet.py                 # Basic U-Net module
    ├── util/
    │   ├── parameters_to_fine_tune.py # LoRALayerWrapper class 
    │   ├── utilinfo.py              # Utility functions 
    ├── buildargs.py             # Argument building script in common for any pretrained input-aligned or pure baseline models
    ├── unet_train.py            # UNet training script
    ├── deeplab3plus_train.py    # DeepLabV3+ baseline training
    ├── swinunet_train.py        # Swin UNet training script
    ├── doubleformer_train.py    # Double Transformer training
    ├── segformer_train.py       # SegFormer training
    ├── trainer.py               # Shared training utilities
    ├── vmunet_train.py          # Vision Mamba-Unet training
    ├── maindatasampling.py      # Data patch cut and sampling script
    ├── download_deepglobe.py    # Download DeepGlobe dataset script
    ├── main2modelgrid.sh        # Automated hyperparameter grid search script
    ├── smodel2train.sh          # Automated training pipeline script
    └── ReadMe.md

## 📊 Performance

Our method achieves significant improvements across multiple benchmarks:

- **GID Dataset:** 0.3-5% MIoU improvement
- **Potsdam Dataset:** 3.4-13.2% MIoU improvement  
- **DeepGlobe Dataset:** 0.66 MIoU vs 0.43 baseline
- **Meishan Dataset:** about 5% or more improvements, exceeding national
  survey standards by 3.6% in total accuracy and 4.7% in Kappa

## 🏗️ Share Trained Models

We also share the trained models with the good input-aligned module at
<a href="https://huggingface.co/lspatial2025/tf_aligned/tree/main">our
huggingface repository</a>.

## 📝 Citation

If you use this code in your research, please cite our paper:

``` bibtex
@article{li2024input,
  title={Enhancing LULC Classification through Input-Aligned Transfer Learning},
  author={Li, Lianfa and Chen, Miaomiao and He, Wei and Wang, Zhe and Yang, Xiaomei},
  year={2026}
}
```

## 📧 Contact

For questions or issues, please contact: <lspatial@gmail.com>

## 📄 License

This project is licensed under the MIT License - see the
[LICENSE](LICENSE) file for details.

------------------------------------------------------------------------
