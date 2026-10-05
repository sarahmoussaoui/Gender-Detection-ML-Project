# Gender Detection from Face Images using a CNN

A deep learning project that classifies gender (`Female` / `Male`) from images using a convolutional neural network (CNN) built with TensorFlow/Keras. The whole pipeline (data loading, augmentation, model building, training, evaluation, and single-image prediction) is in one notebook: `Gender_project.ipynb`.

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Training Setup](#training-setup)
- [Results](#results)
- [Predicting on a Single Image](#predicting-on-a-single-image)


## Overview

- **Task:** binary image classification (gender detection)
- **Input:** RGB images resized to 64x64
- **Output:** a probability between 0 and 1 (`< 0.5` = Female, `>= 0.5` = Male)
- **Model:** AlexNet-style CNN with batch normalization and dropout
- **Framework:** TensorFlow / Keras

## Dataset

The dataset is **not included** in this repository because of its size. Download it from `[dataset source / link]` and place it in a `Dataset/` folder next to the notebook:

```
Dataset/
├── Train/                  # 160,000 images
│   ├── Female/
│   └── Male/
├── Test/                   # 20,001 images
│   ├── Female/
│   └── Male/
└── single_predictions/     # individual images to try the trained model on
```

Class labels are assigned alphabetically by Keras: `Female = 0`, `Male = 1`.

> **Note:** the notebook uses `Dataset/Train` for training and `dataset/Test` (lowercase `d`) for testing. This works on Windows, but on Linux/macOS paths are case-sensitive, so make both paths use `Dataset/`.

## Project Structure

```
.
├── Gender_project.ipynb    # Main notebook (full pipeline)
└── README.md
```

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/<your-repo>.git
   cd <your-repo>
   ```

2. (Optional) Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

3. Install the dependencies:
   ```bash
   pip install numpy pandas tensorflow jupyter
   ```

Developed with Python 3.11.

## Usage

1. Download the dataset and arrange it as shown above.
2. Launch Jupyter:
   ```bash
   jupyter notebook
   ```
3. Open `Gender_project.ipynb` and run the cells in order.

> Training on 160,000 images takes a long time on CPU (about 75 minutes per epoch in the original run). A GPU, or Google Colab, is recommended.

## Model Architecture

| Block | Layers |
|-------|--------|
| Conv 1 | Conv2D (96 filters, 11x11, stride 4, ReLU) → BatchNorm → MaxPool (2x2) |
| Conv 2 | Conv2D (256 filters, 11x11, stride 4, ReLU, same padding) → BatchNorm |
| Conv 3 | Conv2D (384 filters, 3x3, ReLU, same padding) → BatchNorm |
| Conv 4 | Conv2D (384 filters, 3x3, ReLU, same padding) → BatchNorm |
| Conv 5 | Conv2D (256 filters, 3x3, ReLU, same padding) → BatchNorm → MaxPool (2x2) |
| Classifier | Flatten → Dense (4096, ReLU) → Dropout (0.5) → Dense (4096, ReLU) → Dropout (0.5) → Dense (1, sigmoid) |

## Training Setup

- **Preprocessing:** pixel values rescaled to [0, 1]; images resized to 64x64
- **Data augmentation (train only):** shear (0.2), zoom (0.2), horizontal flip
- **Optimizer:** Adam (learning rate 0.001)
- **Loss:** binary cross-entropy
- **Batch size:** 32
- **Epochs:** 3

## Results

Accuracy and loss per epoch (the `Test` folder is used as the validation set during training):

| Epoch | Train accuracy | Train loss | Test accuracy | Test loss |
|-------|----------------|------------|---------------|-----------|
| 1 | 84.04% | 0.3930 | 91.78% | 0.2135 |
| 2 | 90.55% | 0.2437 | 91.67% | 0.2166 |
| 3 | 91.96% | 0.2011 | **94.18%** | 0.4587 |

The model reaches about **94% accuracy** on the test set after 3 epochs. Test loss increased in epoch 3 even though accuracy improved, so the model may be overconfident on some predictions and longer training should be monitored carefully.

## Predicting on a Single Image

The last cells of the notebook load an image from `Dataset/single_predictions/`, resize it to 64x64, normalize it, and print the predicted label:

```python
test_image = image.load_img('Dataset/single_predictions/your_image.png', target_size=(64, 64))
test_image = image.img_to_array(test_image)
test_image = np.expand_dims(test_image, axis=0) / 255.
result = cnn.predict(test_image)
prediction = 'female' if result[0][0] < 0.5 else 'male'
```
### Note
- This project is for **educational purposes** only.
