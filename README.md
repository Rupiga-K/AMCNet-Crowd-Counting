# AMCNet: Adaptive Multi-Context Network for Real-World Crowd Counting

An adaptive deep learning framework for crowd counting in dense and
complex environments using multi-scale feature extraction, attention
mechanisms, and transformer-inspired blocks.

**Research Publication:** 2026 International Conference on Recent
Advances in Electrical, Electronics, Ubiquitous Communication, and
Computational Intelligence (RAEEUCCI)

**Authors:** Rupiga K and Vijayalakshmi A

**DOI:**
[10.1109/RAEEUCCI67649.2026.11504585](https://doi.org/10.1109/RAEEUCCI67649.2026.11504585)

------------------------------------------------------------------------

## 1. Overview

Crowd counting is a challenging computer vision task due to severe
occlusion, variations in crowd density, scale differences, and complex
backgrounds.

This project implements **Adaptive Multi-Context Network (AMCNet)**, a
deep learning architecture designed to estimate crowd density maps and
predict the number of people in an image.

The model is evaluated on both subsets of the ShanghaiTech Crowd
Counting Dataset:

-   **ShanghaiTech Part A:** Highly congested scenes collected from the
    Internet.
-   **ShanghaiTech Part B:** Moderately crowded street scenes.

The implementation includes separate training and evaluation workflows
for Part A and Part B.

## 2. Key Contributions

-   **Adaptive Density Map Generation:** Generates Gaussian density maps
    using locally adaptive kernel widths based on the spatial
    distribution of annotated head points.
-   **Adaptive Receptive Field (ARF):** Uses parallel dilated
    convolution branches to capture crowd features at multiple spatial
    scales.
-   **Channel and Spatial Attention:** Emphasizes informative features
    and crowd-relevant image regions.
-   **Efficient Transformer Blocks:** Captures long-range dependencies
    and global contextual information.
-   **Dual-Output Architecture:** Predicts both crowd density maps and
    background masks to improve crowd-region representation and suppress
    false positives.

## 3. Model Architecture

AMCNet consists of the following components:

  -----------------------------------------------------------------------
  Component                           Description
  ----------------------------------- -----------------------------------
  Frontend                            VGG16-inspired pretrained
                                      convolutional feature extractor

  ARF Modules                         Two adaptive receptive field
                                      modules with dilation rates 1, 2,
                                      3, and 6

  Attention                           Sequential channel and spatial
                                      attention

  Transformer Blocks                  Four efficient transformer-inspired
                                      blocks

  Density Head                        Predicts the crowd density map

  Background Head                     Predicts the background mask
  -----------------------------------------------------------------------

The network combines local multi-scale feature extraction with global
contextual representation to handle challenging crowd scenes.

## 4. Dataset

The experiments use the **ShanghaiTech Crowd Counting Dataset**.

  Dataset   Scene Characteristics
  --------- ----------------------------------
  Part A    Highly congested Internet images
  Part B    Moderately crowded street scenes

The dataset is not included in this repository. Users must obtain it
separately and configure the corresponding dataset paths in the
notebooks.

## 5. Methodology

The implementation follows these major stages:

1.  **Preprocessing:** Image loading, normalization, and adaptive
    density map generation.
2.  **Data Augmentation:** Random horizontal flipping and cropping.
3.  **Feature Extraction:** VGG16-based frontend.
4.  **Multi-Scale Processing:** Adaptive Receptive Field modules.
5.  **Feature Refinement:** Channel and spatial attention mechanisms.
6.  **Global Context Modeling:** Efficient Transformer Blocks.
7.  **Dual Prediction:** Density map and background mask generation.
8.  **Training and Evaluation:** Composite loss optimization and
    crowd-counting performance evaluation.

### Loss Function

The model uses a composite scale-aware loss:

\[ L = L\_{`\text{MSE}`{=tex}} + 0.1L\_{`\text{BCE}`{=tex}} +
L\_{`\text{Scale}`{=tex}} \]

The scale loss uses an L1 objective weighted by 0.1 to encourage
accurate crowd-count estimation.

## 6. Experimental Results

The following are the reported results from the published work.

  Metric     ShanghaiTech Part A   ShanghaiTech Part B
  -------- --------------------- ---------------------
  MAE                  **79.19**             **14.33**
  MSE                   12803.06                620.50
  RMSE                    113.15                 24.91

**MAE (Mean Absolute Error)** is the primary evaluation metric for
crowd-counting accuracy.

## 7. Repository Structure

``` text
AMCNet-Crowd-Counting/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   ├── AMCNet_Part_A.ipynb
│   └── AMCNet_Part_B.ipynb
│
└── checkpoints/
    └── README.md
```

## 8. Technologies Used

-   Python
-   PyTorch
-   Torchvision
-   OpenCV
-   NumPy
-   SciPy
-   Scikit-learn
-   Matplotlib
-   Pillow
-   Jupyter Notebook

## 9. Installation and Execution

Clone the repository:

``` bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AMCNet-Crowd-Counting
```

Install dependencies:

``` bash
pip install -r requirements.txt
```

Open the notebooks:

``` bash
jupyter notebook
```

Select the appropriate notebook:

-   `AMCNet_Part_A.ipynb` for ShanghaiTech Part A.
-   `AMCNet_Part_B.ipynb` for ShanghaiTech Part B.

Before execution, configure the dataset paths according to your local
directory structure.

The notebooks contain the corresponding preprocessing, training, and
evaluation workflows.


## 10. Future Work

Potential directions for further development include:

-   Improving counting accuracy using advanced transformer
    architectures.
-   Exploring multimodal feature integration.
-   Reducing annotation requirements through semi-supervised learning.
-   Optimizing inference for real-time and edge deployment.
-   Extending the framework to video-based crowd analysis.

## 11. Citation

If you use or refer to this work, please cite:

``` bibtex
@INPROCEEDINGS{11504585,
  author={K, Rupiga and A, Vijayalakshmi},
  booktitle={2026 International Conference on Recent Advances in Electrical, Electronics, Ubiquitous Communication, and Computational Intelligence (RAEEUCCI)}, 
  title={Adaptive Multi-Context Network for Real-World Crowd Counting}, 
  year={2026},
  volume={},
  number={},
  pages={1-6},
  keywords={Modeling;Printing;Transformers;Computers;Conferences;Modules (abstract algebra);Accuracy;Equations;Labeling;Computer vision;Crowd counting;Multi-Scale feature Extraction;Attention mechanism;Transformer block;Adaptive Receptive Field;Scale variation},
  doi={10.1109/RAEEUCCI67649.2026.11504585}}

```

------------------------------------------------------------------------

**Note:** This repository contains the research implementation and
experimental notebooks associated with the published AMCNet work.
