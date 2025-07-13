Input-Aligned Visual Transformer Fine-Tuning Library
================

This repository provides a codebase implementing the methods described
in the paper titled **“Transfer Learning via Input-Aligned Fine-Tuning:
Enhanced Visual Transformers for Land Use and Land Cover
Classification”**. The library includes components of input alignment
for customizing pretrained visual transformers and baseline CNNs,
training workflows, and systematic hyperparameter optimization.

<p align="center">
<img src="figs/GraphAbs.png" alt="Input-aligned System Framework" width="900">
</p>

## 🎯 Contributions

### 1.1 Input Alignment Module

A flexible input-aligned module (implemented in
`ResidualConvProjection`) adapts pretrained visual transformers like
Swin UNet, Double Swin T, and SegFormers.

**Key Features:** - Series of residual convolutional blocks with
shortcuts - Supports gradient stabilization to prevent vanishing or
explosion - Fully configurable number of residual blocks for varying
complexities

### 1.2 Adaptors for Pretrained Transformers

Input alignment adaptors are defined for: - Swin UNet (`pre_swinunet`) -
Double Swin T (`pre_doubleswint`) - SegFormer (`pre_segformer`)

**Four input alignment modes:** - Bypass (vanilla) - 2D Convolution -
Linear Projection - Multi-Residual Convolution Projection

Includes a shortcut mechanism (`torch.sum`) for gradient flow
enhancement and provides different optimization strategies for aligning
specific modules or fine-tuning the full model.

### 1.3 Training Modules

- Individual training flows for transformers and baseline CNNs
- Includes argparse-based configuration for hyperparameters and custom
  testing setups

### 1.4 Hyperparameter Optimization

- Automatic testing via shell scripts for systematic hyperparameter
  exploration
- Gradual refinement of values (learning rates, number of residual
  blocks, clip values) to identify optimal configurations efficiently

## 📚 Library Overview

### 2.1 Data Sampling

Splits images and labels into patches (224x224) with parallel execution
support.

**Implementation:** - Function: `data.patchsampling.parpatchSampling` -
Script: `maindatasampling.py`

**Usage:**

``` bash
python maindatasampling.py
```

### 2.2 Input Alignment Module

**Class:** `ResidualConvProjection` in `model.projection_mconvres.py`

Adapts input feature maps to match pretrained transformers.

### 2.3 Adaptors for Pretrained Transformers

**Classes:** - `pre_swinunet.preSwinUnet` -
`pre_doubleswint.preDoubleTSwinT` - `pre_segformer.preSegFormer`

### 2.4 Training Modules for Input-Aligned Transformers

**Scripts:** - `swinunet_train.py` - `doubleformer_train.py` -
`segformer_train.py` - **Shared utilities:** `trainer.py`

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
- **Output Directory:** Results saved in
  `./test_swinunet_res/swinunet_stageone_test`

#### Example Training Command (Stage Two):

``` bash
python swinunet_train.py --target_land industry --batch_size 24 --gpu 0 \
    --pretrained_file ./model/model_statedict_best.tor --optimizer sgd \
    --learn_para all --base_lr 0.01 --output_root ./test_swinunet_final \
    --max_epochs 180 --clip_value 0.01 --duty_flag swinunet_stagetwo_test
```

The above command performs second-stage training for Swin Unet, where
the model trained in the first stage is further fine-tuned:

- **Pretrained Model:** Uses the best model from the first stage
  (`./model/model_statedict_best.tor`)
- **Optimization Strategy:** All model parameters, including the input
  alignment module, decoder, and transformer, will be fine-tuned
- **Optimizer:** Stochastic Gradient Descent (SGD)
- **Hyperparameters:**
  - Initial learning rate: 0.01
  - Gradient clipping value: 0.01
  - Training epochs: 180
- **Output Directory:** Results saved in
  `./test_swinunet_final/swinunet_stagetwo_test`

We also explain <a href="index.html" target="_blank">the spatial
inductive bias in CNNs</a> that is absent in visual Transformers.

### 2.5 Training Modules for Baseline CNNs

**Scripts:** - `unet_train.py` - `deeplab3plus_train.py`

### 2.6 Shell Script for Systematic Testing

**Script:** `main2modeltrain.sh`

Automates hyperparameter optimization and multi-stage fine-tuning.
Depending on the configuration of other hyperparameters, such as the
optimizer, the number of residual convolution layers, and their channel
sizes, the command can generate multiple results for comparative
analysis.

#### Example Shell Command for the baseline UNet:

``` bash
./main2modeltrain.sh --gpu 0 --model unet --luclass industry --basic_lr 0.005 --max_epoch 200
```

#### Example Shell Command for Swin UNet (Two-Stage Training):

``` bash
./main2modeltrain.sh --gpu 0 --model swinunet --luclass industry \
    --input_align_way mconvres --learn_para inalign_decoder --clip_value 0.01 \
    --basic_lr 0.01 --max_epoch 200
```

The shell script enables systematic hyperparameter optimization by
allowing users to define configurable ranges for critical model
parameters. Researchers can automatically explore and compare different
combinations of optimizers (SGD vs. Adam), initial learning rates,
gradient clipping values, and residual convolution configurations to
identify the most effective settings for their specific semantic
segmentation task.

## 🛠️ Installation

``` bash
# Clone the repository
git clone https://github.com/lspatial/tralignlearner.git
cd tralignlearner

# Install dependencies
pip install -r requirements.txt
```

## 🚀 Quick Start

1.  **Prepare your data:**

``` bash
python maindatasampling.py
```

2.  **Train a model (two-stage approach):**

``` bash
# Stage 1: Input alignment training
./main2modeltrain.sh --gpu 0 --model swinunet --luclass industry \
    --input_align_way mconvres --learn_para inalign_decoder --clip_value 0.01 \
    --basic_lr 0.01 --max_epoch 200

# Stage 2: Full model fine-tuning (automatically handled by the script)
```

## 📁 Project Structure

    ├── data/
    │   └── patchsampling.py          # Data preprocessing utilities
    ├── model/
    │   ├── projection_mconvres.py    # Input alignment module
    │   ├── pre_swinunet.py          # Swin UNet adaptor
    │   ├── pre_doubleswint.py       # Double Swin T adaptor
    │   └── pre_segformer.py         # SegFormer adaptor
    ├── training/
    │   ├── swinunet_train.py        # Swin UNet training script
    │   ├── doubleformer_train.py    # Double Transformer training
    │   ├── segformer_train.py       # SegFormer training
    │   ├── unet_train.py            # U-Net baseline training
    │   ├── deeplab3plus_train.py    # DeepLabV3+ baseline training
    │   └── trainer.py               # Shared training utilities
    ├── main2modeltrain.sh           # Automated training pipeline
    ├── maindatasampling.py          # Data sampling script
    └── README.md

## 📊 Performance

Our method achieves significant improvements across multiple benchmarks:

- **GID Dataset:** 0.3-5% MIoU improvement
- **Potsdam Dataset:** 3.4-13.2% MIoU improvement  
- **DeepGlobe Dataset:** 0.66 MIoU vs 0.43 baseline
- **Meishan Dataset:** about 5% or more improvements, exceeded national
  survey standards3.6% total accuracy and 4.7% Kappa enhancement

## 🏗️ Share Trained Models

We also share the trained models with the good input-aligned module at
<a href="https://huggingface.co/lspatial2025/tf_aligned/tree/main">our
huggingface repository</a>.

## 📝 Citation

If you use this code in your research, please cite our paper:

``` bibtex
@article{li2024input,
  title={Input-Aligned Fine-Tuning of Visual Transformers to Improve Semantic Segmentation in Remote Sensing},
  author={Li, Lianfa, Chen, Miaomiao, He, Wei, Wang, Chengyi, & Yang Xiaomei},
  year={2025}
}
```

## 📧 Contact

For questions or issues, please contact: <lspatial@gmail.com>

## 📄 License

This project is licensed under the MIT License - see the
[LICENSE](LICENSE) file for details.

------------------------------------------------------------------------

**Note:** For clarity and focus on the core functionality, certain
auxiliary scripts for data processing, sampling splits, and result
summarization are not included in this library.
