# Localized and Globalized Frequency Fusion Swin-Mamba Model for Brain Tumor Detection from MRI Images

## Project Overview
This project presents a deep learning approach for classifying brain MRI images into four categories using spatial and frequency-domain features.

The proposed architecture combines Swin Transformer Tiny, Local Frequency Features, Global Frequency Features, Frequency Fusion and a custom SSM-inspired block.

## Team Members
- S. Sangamithran
- T. Karthik
- Sarath Chandra
- Aaron

## Brain Tumor Categories
1. Glioma
2. Meningioma
3. No Tumor
4. Pituitary

## Proposed Architecture
1. MRI image preprocessing and resizing to 224 × 224.
2. Swin Transformer Tiny for spatial feature extraction.
3. Local FFT branch for extracting localized frequency features.
4. Global FFT branch for extracting global frequency features.
5. Frequency fusion to combine local and global descriptors.
6. Custom SSM-inspired block for feature processing.
7. Mean pooling and classification into four categories.

**Note:** The state-space block is a custom SSM-inspired implementation and does not use the official Mamba library.

## Models Evaluated
- ResNet18
- Swin Transformer Tiny
- Proposed Swin + Local/Global FFT + SSM-inspired architecture

## Experimental Results

| Model | Test Accuracy |
|---|---:|
| ResNet18 | 94.06% |
| Swin Transformer Tiny | 94.44% |
| Proposed Model | 94.63% |

The proposed model achieved the highest observed accuracy in this experiment. Statistical testing did not establish significant superiority over the baselines.

## Technologies Used
- Python
- PyTorch
- Torchvision
- NumPy
- OpenCV
- Matplotlib
- Scikit-learn

## Project Structure
- `Brain_Tumor_Complete.py` – Combined Python source file
- `project_code.zip` – Original project source package

## Execution
Install the required dependencies and prepare the dataset in the expected directory structure before running the training or evaluation commands.

Refer to the original project source package for the individual training and model modules.

## Dataset
Brain Tumor MRI Dataset:
https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

## Research Paper
The research paper describes the proposed architecture, methodology, experimental evaluation, limitations and future work.

## Limitations
- Low recall for the glioma category.
- No external or multicentre validation.
- No component-wise ablation study.
- The model performs image classification, not tumor localization or segmentation.

## Authors
S. Sangamithran, T. Karthik, Sarath Chandra and Aaron.
