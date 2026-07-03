# **BreastPathDB: A histopathology dataset for breast cancer subtype classification**

This repository contains the official implementation code for the paper **"**BreastPathDB: A histopathology dataset for breast cancer subtype classification**"**.

## 📋 Table of Contents
- [Overview](#overview)
- [Installation](#installation)
- [Dataset Preprocessing](#dataset-preprocessing)
- [Model Training](#model-training)
- <u>Visualization</u>
- [Acknowledgments](#acknowledgments)
- [Citation](#citation)

## 🔍 Overview

This project provides code for breast cancer subtype classification using whole slide images (WSIs). We implement and evaluate three state-of-the-art Multiple Instance Learning (MIL) methods on the BreastPathDB dataset.

## 🛠️ Installation

### 1. Create Conda Environment

First, create a conda environment named `breast` with Python 3.8:

```bash
conda create -n breast python=3.8
conda activate breast
```

### 2. Install Dependencies

Install the required packages using the provided requirements file:

```bash
pip install -r requirements.txt
```

## 📊 Dataset Preprocessing



### Step 1: Create Dataset Splits

Divide the dataset into training set, validation set, and test set using Step1_creat_stplits_seq. py:

```bash
python Step1_create_splits_seq.py --data_dir ./data --save_dir ./splits --k 5
```

**Key parameters:**

- --data_dir: Directory containing WSI files or CSV labels
- --save_dir: Directory to save the split results
- --k: Number of folds for cross-validation
- --seed: Random seed to ensure reproducibility

### Step 2: Patch Extraction

Use `Step2_create_patches_fp.py` to extract patches from Whole Slide Images (WSIs):

```bash
python Step2_create_patches_fp.py --source ./data --save_dir ./patches --patch_size 256
```

**Key parameters:**

- --source: Source directory of the WSI images
- --save_dir:  Output directory for the extracted patches
- --patch_size: Size of the patches

### Step 3: Feature Extraction

```
python Step3_feature_extract.py --data_dir ./patches --save_dir ./features --backbone resnet50 --batch_size 32
```

**Key parameters:**

- `--data_dir`: Directory of the patches generated in the previous step.
- `--save_dir`: Directory to save the extracted feature files (.pt / .h5).
- `--backbone`: Feature extraction network to be used (default: resnet50).
- `--batch_size`: Batch size, adjust according to GPU memory.

### Step 4: Model Training

This step supports three different MIL algorithms. Please choose the corresponding script to run based on your needs.

### Option A: CLAM

```
python Step4_WSI_classification_CLAM.py --data_root_dir ./features --results_dir ./results_clam
```

### Option B: DTFD-MIL

```
python Step4_WSI_classification_DTFD.py --data_root_dir ./features --results_dir ./results_dtfd
```

### Option C: TransMIL

```
python Step4_WSI_classification_Transmil.py --data_root_dir ./features --results_dir ./results_transmil
```

### Step 5: Visualization

### Step 5: Visualize Heatmap

Use `Step5_visualize_heatmap.py` to generate pathology heatmaps based on the trained model, visually highlighting the regions of interest focused on by the model.

```
python Step5_visualize_heatmap.py --model_path ./results_clam/s_0/checkpoint.pt --save_dir ./heatmaps --alpha 0.5
```




## Acknowledgments

We gratefully acknowledge the following resources and works that made this project possible:

### Datasets
- **BreastPathDB Dataset**: 

### Methods
This project implements and evaluates the following methods:

1. **CLAM** - Clustering-constrained Attention Multiple Instance Learning
   - Paper: [Data-efficient and weakly supervised computational pathology on whole-slide images](https://www.nature.com/articles/s41551-020-00682-w)
   - Original Code: [mahmoodlab/CLAM](https://github.com/mahmoodlab/CLAM)

2. **TransMIL** - Transformer-based Multiple Instance Learning
   - Paper: [TransMIL: Transformer based Correlated Multiple Instance Learning for Whole Slide Image Classification](https://proceedings.neurips.cc/paper_files/paper/2021/hash/10c272d06794d3e5785d5e7c5356e9ff-Abstract.html)
   - Original Code: [szc19990412/TransMIL](https://github.com/szc19990412/TransMIL)

3. **DTFDMIL** - Double-Tier Feature Distillation for Histopathology
   - Paper: [[DTFD-MIL: Double-Tier Feature Distillation Multiple Instance Learning for Histopathology Whole Slide Image Classification](https://arxiv.org/abs/2203.12081?spm=a2ty_o01.29997173.0.0.4dd855fbpMaVQP&file=2203.12081)](https://doi.org/10.1109/TMI.2022.3176598)
   - Original Code: [hrzhang1123/DTFD-MIL](https://github.com/vkola-lab/tmi2022)

## 📝 Citation

If you find this work useful for your research, please consider citing:

```bibtex
@article{,
  title={BreastPathDB: A histopathology dataset for breast cancer subtype classification},
  author={},
  journal={},
  year={}
}
```
---

**Note**: Please ensure you have the necessary permissions and comply with data usage agreements when using the BreastPathDB dataset.
