# Histopathologic Cancer Detection

A deep learning project for binary classification of histopathologic images to detect metastatic cancer tissue using Convolutional Neural Networks (CNNs). This project was developed as part of a Deep Learning course and submitted to the [Kaggle Histopathologic Cancer Detection competition](https://www.kaggle.com/c/histopathologic-cancer-detection).

**Author:** Dyego Fernandes de Sousa
**Date:** November 2025

## Table of Contents

- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Technical Details](#technical-details)
- [References](#references)
- [Acknowledgments](#acknowledgments)

## Problem Statement

The goal is to identify metastatic cancer in small image patches taken from larger digital pathology scans. This is a binary classification task where the model must predict whether a given 96x96 pixel image patch contains metastatic tissue (label 1) or not (label 0).

Early detection of metastatic cancer is crucial for treatment planning and patient outcomes. Automating this process through deep learning can assist pathologists in efficiently analyzing large volumes of histopathologic images.

## Dataset

The dataset consists of:
- **Training set:** 220,025 labeled image patches (96x96 pixels, RGB)
- **Test set:** 57,458 unlabeled image patches
- **Format:** TIFF files (.tif)
- **Source:** [Kaggle Competition Dataset](https://www.kaggle.com/c/histopathologic-cancer-detection/data)

The dataset is derived from the PatchCamelyon (PCam) benchmark dataset, which contains histopathologic scans of lymph node sections.

### Class Distribution

The dataset exhibits some class imbalance, which was addressed through:
- Class weight balancing during training
- Data augmentation techniques
- Stratified train-validation split

## Methodology

### 1. Exploratory Data Analysis (EDA)

- Statistical analysis of label distribution
- Visualization of sample images from both classes
- Data quality checks and preprocessing

### 2. Data Preprocessing

- Image normalization (rescaling to [0, 1])
- Train-validation split (80-20) with stratification
- Batch processing using `ImageDataGenerator` for memory efficiency

### 3. Data Augmentation

Applied to training data to improve generalization:
- Random rotation (20 degrees)
- Width and height shifts (20%)
- Horizontal and vertical flips
- Random zoom (20%)

### 4. Model Development

#### Baseline Model
- 3 convolutional layers with ReLU activation
- Max pooling layers for spatial dimension reduction
- Fully connected layers with dropout for regularization
- Binary cross-entropy loss with Adam optimizer
- **Parameters:** 1.73M
- **Initial Performance:** ~83% validation accuracy

#### Enhanced Model (After Hyperparameter Tuning)
- 4 convolutional layers with Batch Normalization
- Optimized filter sizes and dense units
- Dropout regularization (60%)
- Adam optimizer with learning rate = 0.0001
- **Parameters:** 225K (more efficient)
- **Final Performance:** 90% validation accuracy, 0.96 AUC

### 5. Hyperparameter Optimization

Used [Keras Tuner](https://keras.io/keras_tuner/) with RandomSearch strategy:
- **Search space:**
  - Number of convolutional layers: 2-4
  - Filter sizes: [32, 64, 128, 256]
  - Dense units: [128, 256, 512]
  - Dropout rate: 0.3-0.7
  - Learning rate: [1e-2, 1e-3, 1e-4]
- **Trials:** 10 combinations
- **Objective:** Maximize validation AUC
- **Runtime:** ~5 hours on Apple M3 Pro with Metal GPU

### 6. Training Strategies

- Early stopping (patience=5) to prevent overfitting
- Learning rate reduction on plateau
- Class weight balancing
- Batch size: 32 (for memory management)

## Model Architecture

### Enhanced Model Structure

```
Input (96x96x3)
    ↓
Conv2D (64 filters, 3x3) + ReLU + BatchNorm
    ↓
MaxPooling (2x2)
    ↓
Conv2D (filters vary) + ReLU + BatchNorm
    ↓
MaxPooling (2x2)
    ↓
[Additional Conv blocks based on tuning]
    ↓
Flatten
    ↓
Dense (optimized units) + ReLU
    ↓
Dropout (0.6)
    ↓
Dense (1) + Sigmoid
```

**Key Features:**
- Batch Normalization for training stability
- Dropout for regularization
- Progressive filter size increases
- Efficient parameter usage

## Results

### Performance Metrics

| Metric | Baseline Model | Enhanced Model |
|--------|---------------|----------------|
| Validation Accuracy | ~83% | 90% |
| Validation AUC | - | 0.96 |
| Parameters | 1.73M | 225K |
| Training Epochs | 10 | 30 (with early stopping) |

### Kaggle Submissions

1. **First Submission (Baseline):** Lower performance due to class imbalance and overfitting
2. **Second Submission (Enhanced):** Significant improvement with hyperparameter tuning and data augmentation

### Key Improvements

- 7% increase in validation accuracy
- More balanced predictions across classes
- Better generalization to test set
- 87% reduction in model parameters while improving performance

## Installation & Setup

### Requirements

- Python 3.8+
- TensorFlow 2.x
- Keras
- Keras Tuner
- NumPy
- Pandas
- OpenCV
- Matplotlib
- Seaborn
- scikit-learn

### Installation

```bash
# Clone the repository
git clone https://github.com/dyegofern/mini-project-kaggle-histopathologic-cancer-detection.git
cd mini-project-kaggle-histopathologic-cancer-detection

# Install dependencies
pip install -q keras-tuner tensorflow numpy pandas opencv-python matplotlib seaborn scikit-learn
```

### Dataset Setup

**Note:** The `data/` directory in this repository is empty for obvious reasons (the dataset is ~7GB). You must download it separately from Kaggle.

1. Download the dataset from [Kaggle](https://www.kaggle.com/competitions/histopathologic-cancer-detection/data)
2. Extract to a `data/` directory with the following structure:

```
data/
├── train/           # Training images (.tif files)
├── test/            # Test images (.tif files)
├── train_labels.csv # Training labels
└── sample_submission.csv
```

## Usage

### Running the Notebook

Open and run [histopathologic_cancer_detection.ipynb](histopathologic_cancer_detection.ipynb) sequentially to:

1. Perform exploratory data analysis
2. Train the baseline model
3. Generate initial predictions
4. Run hyperparameter tuning
5. Train the enhanced model
6. Create submission files

### Training Custom Models

Modify the `build_tuned_model()` function to experiment with different architectures or hyperparameters.

### Making Predictions

```python
# Load your trained model
model = tf.keras.models.load_model('path_to_model')

# Generate predictions
predictions = model.predict(test_generator)
```

## Technical Details

### Computational Challenges

- **Memory Management:** Large dataset required batch processing and generators
- **Training Time:** Hyperparameter search took ~5 hours
- **Hardware:** Apple M3 Pro with Metal GPU acceleration
- **Optimization:** Used TensorFlow Metal plugin for GPU acceleration on macOS

### Class Imbalance Handling

```python
from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(train_labels['label']),
    y=train_labels['label']
)
```

### Data Generators

Used TensorFlow's `ImageDataGenerator` for:
- Memory-efficient batch loading
- Real-time data augmentation
- Automatic rescaling and preprocessing

## References

### Dataset & Competition

- [Kaggle Histopathologic Cancer Detection Competition](https://www.kaggle.com/c/histopathologic-cancer-detection)
- [PatchCamelyon (PCam) Benchmark](https://github.com/basveeling/pcam) - Veeling, B. S., et al. "Rotation Equivariant CNNs for Digital Pathology." *MICCAI 2018*

### Frameworks & Libraries

- [TensorFlow Documentation](https://www.tensorflow.org/api_docs) - Abadi, M., et al. "TensorFlow: Large-Scale Machine Learning on Heterogeneous Systems." 2015
- [Keras Documentation](https://keras.io/) - Chollet, F. "Keras: Deep Learning for Humans." 2015
- [Keras Tuner](https://keras.io/keras_tuner/) - Hyperparameter optimization framework
- [TensorFlow Metal Plugin](https://developer.apple.com/metal/tensorflow-plugin/) - GPU acceleration for macOS

### Books & Learning Resources

- **AI and Machine Learning for Coders** by Laurence Moroney (O'Reilly, 2021)
  *Practical guide to TensorFlow and Keras for developers*

- **Deep Learning with Python** by François Chollet (Manning, 2021)
  *Comprehensive guide to deep learning with Keras*

- **Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow** by Aurélien Géron (O'Reilly, 2022)
  *Practical machine learning techniques and best practices*

### Deep Learning Techniques

- **Convolutional Neural Networks:** LeCun, Y., et al. "Gradient-Based Learning Applied to Document Recognition." *Proceedings of the IEEE*, 1998
- **Batch Normalization:** Ioffe, S., & Szegedy, C. "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift." *ICML 2015*
- **Dropout:** Srivastava, N., et al. "Dropout: A Simple Way to Prevent Neural Networks from Overfitting." *JMLR 2014*
- **Data Augmentation:** Shorten, C., & Khoshgoftaar, T. M. "A Survey on Image Data Augmentation for Deep Learning." *Journal of Big Data*, 2019

### Medical Imaging & Digital Pathology

- Litjens, G., et al. "A Survey on Deep Learning in Medical Image Analysis." *Medical Image Analysis*, 2017
- Ehteshami Bejnordi, B., et al. "Diagnostic Assessment of Deep Learning Algorithms for Detection of Lymph Node Metastases in Women With Breast Cancer." *JAMA*, 2017

## Acknowledgments

- **Inspiration:** This project was developed as part of the CS5642 Deep Learning course at the University of Colorado Boulder, with techniques heavily influenced by Laurence Moroney's "AI and Machine Learning for Coders"
- **Frameworks:** TensorFlow and Keras teams for excellent deep learning tools
- **Hardware:** Apple Metal for GPU acceleration on macOS

---

**Project Repository:** https://github.com/dyegofern/mini-project-kaggle-histopathologic-cancer-detection.
