# Medical Imaging and Computer Vision: Pneumonia Classification

## EXSU 500 – Fundamentals of AI in Medicine
McGill University | Fall 2026 | Group 4

## Team Members

| Team member | Role |
|---|---|
| Camille Cheeseman | Data Preparation and Preprocessing |
| Taha Amkadou | Model Development and Training |
| Zenia Ichkhan | Model Evaluation and Validation |
| Lucy Han | Results Interpretation and Reporting |

---

## 1. Project Overview

This project investigates the application of artificial intelligence and computer vision to the classification of pediatric chest X-ray images as normal or pneumonia.

Pneumonia is an important cause of pediatric morbidity and mortality. Chest radiography is frequently used to support clinical assessment, although image interpretation can be challenging and subject to interobserver variability.

This project compares conventional machine learning, deep learning, and transfer learning approaches under a consistent experimental framework.

### Research Question

How accurately can different machine learning and computer vision models classify pediatric chest X-ray images as pneumonia or normal using the PneumoniaMNIST+ dataset?

### Classification Task

- Input: Pediatric chest X-ray image.
- Output: Normal (0) or pneumonia (1).
- Task: Binary image classification.

This project is intended exclusively for educational and research purposes and is not intended for clinical diagnosis or decision-making.

---

## 2. Dataset

### Dataset Description

PneumoniaMNIST+ is part of the MedMNIST collection of standardized biomedical image classification datasets.

The original chest X-rays were obtained from pediatric patients approximately one to five years of age at Guangzhou Women and Children's Medical Center, China.

| Characteristic | Description |
|---|---|
| Dataset | PneumoniaMNIST+ |
| Modality | Chest X-ray |
| Image resolution | 224 × 224 pixels |
| Image channels | Grayscale |
| Classification task | Binary classification |
| Original dataset size | 5,856 images |
| Normal label | 0 |
| Pneumonia label | 1 |

The 224 × 224 version was selected instead of the original 28 × 28 version to preserve more radiographic detail while maintaining manageable computational requirements.

### Dataset Source and Licence

- Dataset website: https://medmnist.com/
- Official repository: https://github.com/MedMNIST/MedMNIST
- Dataset download: https://doi.org/10.5281/zenodo.10519652
- Reported dataset licence: Creative Commons Attribution 4.0 International (CC BY 4.0).

The original dataset is not redistributed in this repository. Users should obtain the dataset through the official MedMNIST distribution. Dataset-specific licensing and attribution requirements should be confirmed before final submission.

### Original Dataset Distribution

The predefined MedMNIST training, validation, and testing partitions were used as the starting point for the experimental framework.

| Partition | Normal | Pneumonia | Total | Pneumonia (%) |
|---|---:|---:|---:|---:|
| Training | 1,214 | 3,494 | 4,708 | 74.21 |
| Validation | 135 | 389 | 524 | 74.24 |
| Testing | 234 | 390 | 624 | 62.50 |
| **Total** | **1,583** | **4,273** | **5,856** | **72.97** |

Approximately 73% of the original dataset consists of pneumonia images, indicating substantial class imbalance.

![Original dataset class distribution](figures/class_distribution.png)

The original class distribution is available in:

`data_reports/class_distribution.csv`

### Data Quality Assessment

Dataset inspection included:

- Verification of image dimensions.
- Verification of image labels.
- Inspection of pixel intensity ranges.
- Identification of exact duplicate images.
- Assessment of cross-partition duplicate overlap.
- Assessment of conflicting labels among duplicate images.
- Visual inspection of representative training images.

The data quality assessment is documented in:

`data_reports/data_quality_report.csv`

### Duplicate Image Analysis

Exact duplicate image analysis identified 27 duplicate groups involving 56 image records.

| Duplicate analysis finding | Count |
|---|---:|
| Exact duplicate groups | 27 |
| Image records belonging to duplicate groups | 56 |
| Training-only duplicate groups | 16 |
| Training-validation overlap groups | 8 |
| Testing-only duplicate groups | 3 |
| Conflicting labels among duplicate groups | 0 |
| Training-testing exact overlap groups | 0 |
| Validation-testing exact overlap groups | 0 |

Redundant training observations and identified training-validation overlaps were addressed by excluding the corresponding images from the training partition.

For duplicate groups occurring exclusively within the training partition, one representative image was retained.

For duplicate groups occurring across the training and validation partitions, the corresponding training images were excluded while the validation images were preserved.

The original validation and testing partitions were retained to maintain consistency with the official benchmark.

The three testing-only duplicate groups were retained as part of the official testing partition and constitute a limitation of the evaluation.

Exact duplicate detection does not establish patient-level independence or exclude the possibility of near-duplicate images.

The complete duplicate analysis is available in:

`data_reports/duplicate_image_report.csv`

### Training Dataset Cleaning

A total of 26 images were excluded from the original training partition.

| Class | Original training count | Excluded | Retained |
|---|---:|---:|---:|
| Normal | 1,214 | 1 | 1,213 |
| Pneumonia | 3,494 | 25 | 3,469 |
| **Total** | **4,708** | **26** | **4,682** |

### Final Dataset Distribution

Following training dataset cleaning, the following partitions will be used for model development and evaluation.

| Partition | Normal | Pneumonia | Total |
|---|---:|---:|---:|
| Cleaned training | 1,213 | 3,469 | 4,682 |
| Validation | 135 | 389 | 524 |
| Testing | 234 | 390 | 624 |
| **Total** | **1,582** | **4,248** | **5,830** |

The cleaned training dataset will be used consistently across all six classification approaches.

The retained training indices, excluded image records, and duplicate analysis are available in:

- `preprocessing/clean_train_indices.npy`
- `data_reports/excluded_training_images.csv`
- `data_reports/duplicate_image_report.csv`

---

## 3. Representative Training Images

![Representative PneumoniaMNIST+ training images](figures/sample_chest_xrays.png)

Representative examples of normal and pneumonia chest X-rays from the PneumoniaMNIST+ training partition.

Image source: PneumoniaMNIST+, MedMNIST collection, derived from the pediatric chest X-ray dataset described by Kermany et al.

---

## 4. Candidate Models

Six classification approaches were selected, consistent with the midterm project proposal.

| Model | Category |
|---|---|
| Majority-class baseline | Non-learning baseline |
| Logistic regression | Classical machine learning |
| Support vector machine (SVM) | Classical machine learning |
| CNN from scratch | Deep learning |
| ResNet-18 | Transfer learning |
| DenseNet-121 | Transfer learning |

The majority-class baseline provides a reference against which the performance of the trainable models can be compared.

Logistic regression and SVM provide classical machine learning comparisons, while the CNN from scratch assesses the ability of a convolutional architecture to learn image features directly from the dataset.

ResNet-18 and DenseNet-121 will investigate the benefits of transfer learning using pretrained ImageNet weights and end-to-end fine-tuning.

---

## 5. Data Preprocessing

A standardized preprocessing framework was developed to support all six classification approaches while accounting for their different input requirements.

All models will use the same cleaned training partition and original validation and testing partitions.

### 5.1 Majority-Class Baseline

The majority-class baseline predicts the most frequent class in the cleaned training dataset for every image.

The majority class is pneumonia (label 1).

This baseline does not require image preprocessing or model training.

Based on the official testing partition, the expected baseline accuracy is:

390 / 624 = 62.50%

This is a reference calculation rather than a trained-model result.

### 5.2 Classical Machine Learning

The logistic regression and SVM models use downsampled pixel intensity features.

The preprocessing pipeline consists of:

1. Conversion of grayscale image arrays to PIL images.
2. Downsampling from 224 × 224 to 32 × 32 pixels using bilinear interpolation.
3. Rescaling pixel intensities from 0–255 to 0–1.
4. Flattening each image into a one-dimensional feature vector.
5. Feature standardization using scikit-learn's StandardScaler.

Each image produces 1,024 numerical features.

| Partition | Number of images | Features per image |
|---|---:|---:|
| Cleaned training | 4,682 | 1,024 |
| Validation | 524 | 1,024 |
| Testing | 624 | 1,024 |

The standardization parameters were fitted exclusively on the cleaned training dataset and subsequently applied to the validation and testing datasets.

The fitted standardization object is available in:

`preprocessing/classical_standard_scaler.joblib`

No data augmentation is applied to the classical machine learning models.

### 5.3 CNN From Scratch

The CNN from scratch uses the original 224 × 224 grayscale image resolution.

The preprocessing pipeline consists of:

- Conservative training-only data augmentation.
- Conversion to PyTorch tensors.
- Rescaling pixel intensities to 0–1.
- Normalization using the mean and standard deviation calculated exclusively from the cleaned training dataset.

| Normalization parameter | Value |
|---|---:|
| Mean | 0.571572608495956 |
| Standard deviation | 0.17701138110066306 |

Each image is represented as a tensor with dimensions:

`1 × 224 × 224`

The same training-derived normalization parameters are applied to the validation and testing partitions without augmentation.

The normalization statistics are available in:

`preprocessing/normalization_statistics.csv`

### 5.4 Transfer Learning

ResNet-18 and DenseNet-121 use pretrained ImageNet weights.

Because these architectures expect three-channel input images, the original grayscale channel is replicated across three channels.

The preprocessing pipeline consists of:

- Conservative training-only data augmentation.
- Conversion from one grayscale channel to three replicated channels.
- Conversion to PyTorch tensors.
- Rescaling pixel intensities to 0–1.
- Normalization using fixed ImageNet normalization parameters.

Each input image has dimensions:

`3 × 224 × 224`

The ImageNet normalization parameters are:

| Channel | Mean | Standard deviation |
|---|---:|---:|
| First channel | 0.485 | 0.229 |
| Second channel | 0.456 | 0.224 |
| Third channel | 0.406 | 0.225 |

These fixed normalization parameters were selected for compatibility with pretrained ImageNet architectures and were not estimated from the validation or testing datasets.

### 5.5 Data Augmentation

Conservative data augmentation was implemented to introduce small variations in training images while limiting distortion of anatomical structures.

| Augmentation | Parameter |
|---|---|
| Random rotation | −5° to +5° |
| Horizontal translation | Up to 3% |
| Vertical translation | Up to 3% |
| Brightness variation | ±10% |
| Contrast variation | ±10% |
| Interpolation | Bilinear |
| Affine background fill | 0 |

Horizontal and vertical flipping were not included.

Data augmentation is applied exclusively to the training images used by:

- CNN from scratch.
- ResNet-18.
- DenseNet-121.

No augmentation is applied to validation or testing images.

![Training data augmentation examples](figures/augmentation_examples.png)

Examples of original and augmented normal and pneumonia chest X-rays from the training partition.

### 5.6 Class Imbalance Handling

The cleaned training dataset remains imbalanced, with pneumonia images representing the majority class.

Balanced class weights were calculated using:

w(c) = N / (K × N(c))

Where:

- N is the total number of cleaned training images.
- K is the number of classes.
- N(c) is the number of training images belonging to class c.

| Label | Class | Training count | Class weight |
|---|---|---:|---:|
| 0 | Normal | 1,213 | 1.929926 |
| 1 | Pneumonia | 3,469 | 0.674834 |

The weights provide greater emphasis to the minority class during training when class-weighted learning is used.

Class weights were calculated exclusively from the cleaned training dataset.

Their implementation in the trainable models will be documented during model development.

The class weights are available in:

`preprocessing/class_weights.csv`

### 5.7 DataLoaders

PyTorch DataLoaders were prepared for the CNN from scratch and transfer learning models.

| Parameter | Training | Validation | Testing |
|---|---|---|---|
| Default batch size | 32 | 32 | 32 |
| Shuffle | Yes | No | No |
| Data augmentation | Yes | No | No |

The preprocessing consistency checks are available in:

`data_reports/preprocessing_consistency.csv`

---

## 6. Reproducibility

A reproducibility configuration was established to support consistent model development and comparison.

| Parameter | Value |
|---|---|
| Random seeds | 42, 123, 2026 |
| Default random seed | 42 |
| Default batch size | 32 |
| cuDNN deterministic | True |
| cuDNN benchmark | False |
| Programming language | Python |
| Development environment | Google Colab |
| Classical ML framework | scikit-learn |
| Deep learning framework | PyTorch |

The configuration is available in:

`preprocessing/reproducibility_config.json`

Additional environment information and software dependencies are documented in:

- `environment_info.json`
- `requirements.txt`

Random seeds and deterministic settings are intended to improve reproducibility, although exact numerical agreement across different hardware and software environments is not guaranteed.

---

## 7. Model Development

**Lead: Taha Amkadou**

Model development will include:

- Implementation of the majority-class baseline.
- Logistic regression implementation and training.
- SVM implementation and training.
- CNN architecture development and training from scratch.
- ResNet-18 transfer learning.
- DenseNet-121 transfer learning.
- Hyperparameter optimization using the validation partition.
- Early stopping where applicable.
- Training and validation loss monitoring.
- Model checkpointing.
- Recording computational requirements.
- Repeated training using the designated random seeds where applicable.

All models will use the preprocessing framework established in the data preparation notebook.

The testing partition will not be used for hyperparameter selection, architecture selection, early stopping, or selection of decision thresholds.

---

## 8. Model Evaluation

**Lead: Zenia Ichkhan**

Models will be evaluated using a consistent evaluation framework.

### Performance Metrics

Primary metrics:

- Area under the receiver operating characteristic curve (AUROC).
- Area under the precision-recall curve (AUPRC).

Additional metrics:

- Accuracy.
- Balanced accuracy.
- Precision.
- Sensitivity (recall).
- Specificity.
- F1-score.
- Confusion matrices.

Accuracy alone will not be used to determine the best-performing model because of the dataset's class imbalance.

### Decision Threshold Selection

For models that produce continuous prediction scores, the decision threshold will be selected using the validation partition.

The intended operating point will maximize sensitivity while maintaining a specificity of at least 80%.

If the intended specificity requirement cannot be achieved, the highest achievable specificity and the unmet requirement will be reported.

The majority-class baseline will retain its fixed classification rule rather than undergo threshold optimization.

### Uncertainty Estimation

The planned evaluation framework includes:

- Repeated training across three random seeds where applicable.
- Mean and standard deviation of performance metrics.
- Bootstrap confidence intervals using 2,000 resamples.
- Paired statistical comparisons where appropriate.

### Model Calibration and Interpretability

Where applicable, additional evaluation will include:

- Calibration and reliability diagrams.
- ROC curves.
- Precision-recall curves.
- Confusion matrices.
- Analysis of incorrect predictions.
- Grad-CAM visualizations for suitable convolutional models.

Final testing will occur after model configurations and decision thresholds have been established using the validation partition.

---

## 9. Results Interpretation and Reporting

**Lead: Lucy Han**

The results interpretation component will include:

- Comparison of all six classification approaches.
- Interpretation of model performance metrics.
- Preparation of comparative results tables.
- Interpretation of confusion matrices and classification errors.
- Discussion of model calibration.
- Interpretation of model explainability outputs.
- Assessment of clinical relevance.
- Discussion of methodological limitations.
- Preparation of final manuscript and presentation figures.

### Model Performance

Model training and formal evaluation are currently pending.

| Model | AUROC | AUPRC | Accuracy | Sensitivity | Specificity | F1-score |
|---|---|---|---|---|---|---|
| Majority-class baseline | Pending | Pending | 62.50% (expected) | Pending | Pending | Pending |
| Logistic regression | Pending | Pending | Pending | Pending | Pending | Pending |
| SVM | Pending | Pending | Pending | Pending | Pending | Pending |
| CNN from scratch | Pending | Pending | Pending | Pending | Pending | Pending |
| ResNet-18 | Pending | Pending | Pending | Pending | Pending | Pending |
| DenseNet-121 | Pending | Pending | Pending | Pending | Pending | Pending |

This table will be updated following model development and evaluation.

---

## 10. Repository Structure

```text
500-Midterm-Report/
│
├── README.md
├── 01_Data_Inspection_and_Preprocessing.ipynb
├── requirements.txt
├── environment_info.json
│
├── data_reports/
│   ├── class_distribution.csv
│   ├── data_quality_report.csv
│   ├── duplicate_image_report.csv
│   ├── excluded_training_images.csv
│   └── preprocessing_consistency.csv
│
├── figures/
│   ├── augmentation_examples.pdf
│   ├── augmentation_examples.png
│   ├── class_distribution.pdf
│   ├── class_distribution.png
│   ├── sample_chest_xrays.pdf
│   └── sample_chest_xrays.png
│
├── preprocessing/
│   ├── class_weights.csv
│   ├── classical_standard_scaler.joblib
│   ├── clean_train_indices.npy
│   ├── normalization_statistics.csv
│   └── reproducibility_config.json
│
└── templates/
    ├── evaluation_log_template.csv
    └── training_log_template.csv
```

Additional notebooks, model development files, evaluation outputs, figures, and final project deliverables will be added as the project progresses.

---

## 11. Instructions for Reproducing Data Preparation

### Step 1: Clone the Repository

```bash
git clone https://github.com/ccheese23/500-Midterm-Report.git
cd 500-Midterm-Report
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Obtain the Dataset

The PneumoniaMNIST+ dataset can be downloaded using the MedMNIST Python package.

```python
from medmnist import PneumoniaMNIST

train_dataset = PneumoniaMNIST(
    split="train",
    size=224,
    download=True
)

val_dataset = PneumoniaMNIST(
    split="val",
    size=224,
    download=True
)

test_dataset = PneumoniaMNIST(
    split="test",
    size=224,
    download=True
)
```

### Step 4: Run the Data Preparation Notebook

Open:

`01_Data_Inspection_and_Preprocessing.ipynb`

The notebook can be opened in Google Colab using the following link:

[Open preprocessing notebook in Google Colab](https://colab.research.google.com/github/ccheese23/500-Midterm-Report/blob/main/01_Data_Inspection_and_Preprocessing.ipynb)

Run the notebook sequentially from the beginning.

The notebook contains:

- Dataset loading.
- Dataset inspection.
- Class distribution analysis.
- Exact duplicate detection.
- Training dataset cleaning.
- Class weight calculation.
- Data normalization.
- Data augmentation.
- Classical machine learning feature preparation.
- CNN preprocessing.
- Transfer learning preprocessing.
- DataLoader construction.
- Preprocessing verification.
- Export of reproducibility files.

The notebook should be run from a fresh environment to verify complete reproducibility.

### Step 5: Model Development and Evaluation

Additional instructions will be provided once the model development and evaluation notebooks have been completed.

---

## 12. Training and Evaluation Documentation

Standardized templates were created to support consistent documentation of model configurations and performance.

Training documentation:

`templates/training_log_template.csv`

Evaluation documentation:

`templates/evaluation_log_template.csv`

These templates will support recording of model configurations, random seeds, hyperparameters, training outcomes, and evaluation metrics.

---

## 13. Dataset and Methodological Limitations

Several limitations should be considered when interpreting the results:

- The dataset originates from a single medical centre.
- The population consists of young pediatric patients.
- The findings may not generalize to adults or patients from other clinical settings.
- The dataset exhibits substantial class imbalance.
- Pneumonia prevalence differs between the training and testing partitions.
- The standardized 224 × 224 images contain less information than the original full-resolution chest radiographs.
- Classical machine learning models use further downsampled 32 × 32 images.
- Patient-level independence between partitions cannot be confirmed using the available information.
- Exact duplicate detection does not identify all possible near-duplicate images.
- Three exact duplicate groups remain within the official testing partition.
- External clinical validation is not included in the current project.

Consequently, strong performance on this benchmark does not establish clinical diagnostic reliability or generalizability.

---

## 14. Team Responsibilities

### Camille Cheeseman – Data Lead

Responsibilities:

- Dataset acquisition and ingestion.
- Dataset inspection and quality assessment.
- Class distribution analysis.
- Duplicate image detection.
- Training dataset cleaning.
- Data leakage assessment.
- Class imbalance analysis and weight calculation.
- Classical machine learning feature preparation.
- CNN preprocessing.
- Transfer learning preprocessing.
- Data augmentation.
- DataLoader construction.
- Reproducibility configuration.
- Training and evaluation logging templates.
- Data-related manuscript sections.
- Repository documentation of data preparation.

### Taha Amkadou – Model Development and Training

Responsibilities:

- Majority-class baseline implementation.
- Logistic regression implementation and training.
- SVM implementation and training.
- CNN architecture development.
- ResNet-18 implementation and fine-tuning.
- DenseNet-121 implementation and fine-tuning.
- Hyperparameter optimization.
- Validation-based model selection.
- Early stopping.
- Training curves.
- Model checkpointing.
- Inference scripts.
- Documentation of model configurations and computational requirements.

### Zenia Ichkhan – Model Evaluation and Validation

Responsibilities:

- Development of a consistent evaluation framework.
- Calculation of classification performance metrics.
- ROC and precision-recall analysis.
- Confusion matrices.
- Validation-based decision threshold selection.
- Calibration analysis.
- Uncertainty estimation.
- Statistical model comparisons.
- Interpretability analysis where applicable.
- Documentation of evaluation procedures and results.

### Lucy Han – Results Interpretation and Reporting

Responsibilities:

- Synthesis of model performance.
- Comparative results tables.
- Interpretation of model predictions.
- Error analysis.
- Discussion of clinical implications.
- Discussion of methodological limitations.
- Manuscript preparation and editing.
- Presentation figures.
- Presentation narrative development.

All team members will contribute to the final manuscript, presentation, and project review.

---

## 15. Project Status

| Component | Status |
|---|---|
| Dataset selection | Completed |
| Dataset inspection | Completed |
| Class distribution analysis | Completed |
| Duplicate image analysis | Completed |
| Training dataset cleaning | Completed |
| Classical ML preprocessing | Completed |
| CNN preprocessing | Completed |
| Transfer learning preprocessing | Completed |
| Data augmentation | Completed |
| Class weight calculation | Completed |
| DataLoader preparation | Completed |
| Reproducibility configuration | Completed |
| Logging templates | Completed |
| Fresh-environment reproducibility check | Pending |
| Model training | Pending |
| Model evaluation | Pending |
| Results interpretation | Pending |
| Final manuscript | Pending |
| Final presentation | Pending |
| Model card | Pending |
| Source-code licence | Pending |
| Final dataset licence verification | Pending |

---

## 16. Generative AI Disclosure

Generative AI tools, including ChatGPT, were used to assist with code development, debugging, explanations of machine learning concepts, documentation organization, and language editing.

AI-assisted outputs are subject to review and verification by the project team.

The generative AI disclosure will be updated before final submission to accurately reflect usage throughout model development, evaluation, and manuscript preparation.

---

## 17. References

1. Yang J, Shi R, Wei D, et al. MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. Scientific Data. 2023;10:41.

   https://doi.org/10.1038/s41597-022-01721-8

2. Kermany DS, Goldbaum M, Cai W, et al. Identifying medical diagnoses and treatable diseases by image-based deep learning. Cell. 2018;172(5):1122–1131.e9.

   https://doi.org/10.1016/j.cell.2018.02.010

3. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 2016.

   https://doi.org/10.1109/CVPR.2016.90

4. Huang G, Liu Z, Van Der Maaten L, Weinberger KQ. Densely connected convolutional networks. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 2017.

   https://doi.org/10.1109/CVPR.2017.243

Additional references will be incorporated into the final manuscript.

---

## 18. Licence

The dataset and project source code are subject to separate licensing requirements.

Dataset information and licensing: https://medmnist.com/

The source-code licence will be finalized before project submission.

---

## Disclaimer

This repository was developed as part of EXSU 500 – Fundamentals of AI in Medicine at McGill University.

The models and associated outputs are intended for educational and research purposes only. They have not been clinically validated and must not be used for patient diagnosis, treatment, or clinical decision-making.
