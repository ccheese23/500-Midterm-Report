# Medical Imaging and Computer Vision: Pneumonia Classification
**EXSU 500 – Fundamentals of AI in Medicine**
**McGill University | Fall 2026 | Group 4**

## Team Members
| Team member | Role |
| --- | --- |
| Camille Cheeseman | Data Preparation and Preprocessing |
| Taha Amkadou | Model Development and Training |
| Zenia Ichkhan | Model Evaluation and Validation |
| Lucy Han | Results Interpretation and Reporting |
## 1. Project Overview
This project investigates the application of artificial intelligence and computer vision to the classification of pediatric chest X-ray images as normal or pneumonia.

Pneumonia is an important cause of pediatric morbidity and mortality. Chest radiography is frequently used to support clinical assessment, although image interpretation can be challenging and subject to interobserver variability.

This project compares conventional machine learning, deep learning, and transfer learning approaches under a consistent experimental framework.

### Research Question
How accurately can different machine learning and computer vision models classify pediatric chest X-ray images as pneumonia or normal using the PneumoniaMNIST+ dataset?

### Classification Task
Input: Pediatric chest X-ray image.
Output: Normal (0) or pneumonia (1).
Task: Binary image classification.
This project is intended exclusively for educational and research purposes and is not intended for clinical diagnosis or decision-making.

### Headline findings

ResNet-18 was selected by mean validation AUROC and achieved the highest mean test AUROC (0.9915) and average precision (0.9947). The scratch CNN achieved the highest mean test accuracy (90.97%), balanced accuracy (88.05%) and specificity (76.35%). No trained run maintained 80% test specificity.

## 2. Dataset
### Dataset Description
PneumoniaMNIST+ is part of the MedMNIST collection of standardized biomedical image classification datasets.

The original chest X-rays were obtained from pediatric patients approximately one to five years of age at Guangzhou Women and Children's Medical Center, China.

| Characteristic | Description |
| --- | --- |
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
Dataset website: https://medmnist.com/
Official repository: https://github.com/MedMNIST/MedMNIST
Dataset download: https://doi.org/10.5281/zenodo.10519652
Dataset licence: Creative Commons Attribution 4.0 International (CC BY 4.0).
The complete dataset is not redistributed. Obtain it from the official MedMNIST+ distribution. Both PneumoniaMNIST+ and the original Kermany dataset are published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [official MedMNIST licensing statement](https://github.com/MedMNIST/MedMNIST#license-and-citation) and [original source dataset](https://doi.org/10.17632/rscbjbr9sj.3). The source dataset is described as research-use data.

### Original Dataset Distribution
The predefined MedMNIST training, validation, and testing partitions were used as the starting point for the experimental framework.

| Partition | Normal | Pneumonia | Total | Pneumonia (%) |
| --- | --- | --- | --- | --- |
| Training | 1,214 | 3,494 | 4,708 | 74.21 |
| Validation | 135 | 389 | 524 | 74.24 |
| Testing | 234 | 390 | 624 | 62.50 |
| Total | 1,583 | 4,273 | 5,856 | 72.97 |
Approximately 73% of the original dataset consists of pneumonia images, indicating substantial class imbalance.

![Original dataset class distribution](figures/class_distribution.png)

The original class distribution is available in:

- `data_reports/class_distribution.csv`

### Data Quality Assessment
Dataset inspection included:

Verification of image dimensions.
Verification of image labels.
Inspection of pixel intensity ranges.
Identification of exact duplicate images.
Assessment of cross-partition duplicate overlap.
Assessment of conflicting labels among duplicate images.
Visual inspection of representative training images.
The data quality assessment is documented in:

- `data_reports/data_quality_report.csv`

### Duplicate Image Analysis
Exact duplicate image analysis identified 27 duplicate groups involving 56 image records.

| Duplicate analysis finding | Count |
| --- | --- |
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

- `data_reports/duplicate_image_report.csv`

### Training Dataset Cleaning
A total of 26 images were excluded from the original training partition.

| Class | Original training count | Excluded | Retained |
| --- | --- | --- | --- |
| Normal | 1,214 | 1 | 1,213 |
| Pneumonia | 3,494 | 25 | 3,469 |
| Total | 4,708 | 26 | 4,682 |
### Final Dataset Distribution
Following training dataset cleaning, the following partitions were used for model development and evaluation.

| Partition | Normal | Pneumonia | Total |
| --- | --- | --- | --- |
| Cleaned training | 1,213 | 3,469 | 4,682 |
| Validation | 135 | 389 | 524 |
| Testing | 234 | 390 | 624 |
| Total | 1,582 | 4,248 | 5,830 |
The cleaned training dataset were used consistently across all six classification approaches.

The retained training indices, excluded image records, and duplicate analysis are available in:

- `preprocessing/clean_train_indices.npy`
- `data_reports/excluded_training_images.csv`
- `data_reports/duplicate_image_report.csv`
## 3. Representative Training Images
![Representative PneumoniaMNIST+ training images](figures/sample_chest_xrays.png)

Representative examples of normal and pneumonia chest X-rays from the PneumoniaMNIST+ training partition.

Image attribution: Yang et al., [MedMNIST+](https://doi.org/10.5281/zenodo.10519652), derived from Kermany, Zhang and Goldbaum, [original dataset](https://doi.org/10.17632/rscbjbr9sj.3), CC BY 4.0. Images resized by MedMNIST and selected and arranged by the project team.

## 4. Implemented Models
Six classification approaches were implemented, consistent with the midterm project proposal.

| Model | Category |
| --- | --- |
| Majority-class baseline | Non-learning baseline |
| Logistic regression | Classical machine learning |
| Support vector machine (SVM) | Classical machine learning |
| CNN from scratch | Deep learning |
| ResNet-18 | Transfer learning |
| DenseNet-121 | Transfer learning |
The majority-class baseline provides a reference against which the performance of the trainable models can be compared.

Logistic regression and SVM provide classical machine learning comparisons, while the CNN from scratch assesses the ability of a convolutional architecture to learn image features directly from the dataset.

ResNet-18 and DenseNet-121 investigate the benefits of transfer learning using pretrained ImageNet weights and end-to-end fine-tuning.

## 5. Data Preprocessing
A standardized preprocessing framework was developed to support all six classification approaches while accounting for their different input requirements.

All models used the same cleaned training partition and original validation and testing partitions.

### 5.1 Majority-Class Baseline
The majority-class baseline predicts the most frequent class in the cleaned training dataset for every image.

The majority class is pneumonia (label 1).

This baseline does not require image preprocessing or model training.

Based on the official testing partition, the baseline accuracy is:

390 / 624 = 62.50%

This fixed-rule baseline achieved 62.50% test accuracy.

### 5.2 Classical Machine Learning
The logistic regression and SVM models use downsampled pixel intensity features.

The preprocessing pipeline consists of:

Conversion of grayscale image arrays to PIL images.
Downsampling from 224 × 224 to 32 × 32 pixels using bilinear interpolation.
Rescaling pixel intensities from 0–255 to 0–1.
Flattening each image into a one-dimensional feature vector.
Feature standardization using scikit-learn's StandardScaler.
Each image produces 1,024 numerical features.

| Partition | Number of images | Features per image |
| --- | --- | --- |
| Cleaned training | 4,682 | 1,024 |
| Validation | 524 | 1,024 |
| Testing | 624 | 1,024 |
The standardization parameters were fitted exclusively on the cleaned training dataset and subsequently applied to the validation and testing datasets.

The fitted standardization object is available in:

- `preprocessing/classical_standard_scaler.joblib`

No data augmentation is applied to the classical machine learning models.

### 5.3 CNN From Scratch
The CNN from scratch uses the original 224 × 224 grayscale image resolution.

The preprocessing pipeline consists of:

Conservative training-only data augmentation.
Conversion to PyTorch tensors.
Rescaling pixel intensities to 0–1.
Normalization using the mean and standard deviation calculated exclusively from the cleaned training dataset.
| Normalization parameter | Value |
| --- | --- |
| Mean | 0.571572608495956 |
| Standard deviation | 0.17701138110066306 |
Each image is represented as a tensor with dimensions:

1 × 224 × 224

The same training-derived normalization parameters are applied to the validation and testing partitions without augmentation.

The normalization statistics are available in:

- `preprocessing/normalization_statistics.csv`

### 5.4 Transfer Learning
ResNet-18 and DenseNet-121 use pretrained ImageNet weights.

Because these architectures expect three-channel input images, the original grayscale channel is replicated across three channels.

The preprocessing pipeline consists of:

Conservative training-only data augmentation.
Conversion from one grayscale channel to three replicated channels.
Conversion to PyTorch tensors.
Rescaling pixel intensities to 0–1.
Normalization using fixed ImageNet normalization parameters.
Each input image has dimensions:

3 × 224 × 224

The ImageNet normalization parameters are:

| Channel | Mean | Standard deviation |
| --- | --- | --- |
| First channel | 0.485 | 0.229 |
| Second channel | 0.456 | 0.224 |
| Third channel | 0.406 | 0.225 |
These fixed normalization parameters were selected for compatibility with pretrained ImageNet architectures and were not estimated from the validation or testing datasets.

### 5.5 Data Augmentation
Conservative data augmentation was implemented to introduce small variations in training images while limiting distortion of anatomical structures.

| Augmentation | Parameter |
| --- | --- |
| Random rotation | −5° to +5° |
| Horizontal translation | Up to 3% |
| Vertical translation | Up to 3% |
| Brightness variation | ±10% |
| Contrast variation | ±10% |
| Interpolation | Bilinear |
| Affine background fill | 0 |
Horizontal and vertical flipping were not included.

Data augmentation is applied exclusively to the training images used by:

CNN from scratch.
ResNet-18.
DenseNet-121.
No augmentation is applied to validation or testing images.

![Training data augmentation examples](figures/augmentation_examples.png)

Examples of original and augmented normal and pneumonia chest X-rays from the training partition. Source: Yang et al. and Kermany et al. (links above), CC BY 4.0. Modified by the team using the augmentation transformations listed above.

### 5.6 Class Imbalance Handling
The cleaned training dataset remains imbalanced, with pneumonia images representing the majority class.

Balanced class weights were calculated using:

w(c) = N / (K × N(c))

Where:

N is the total number of cleaned training images.
K is the number of classes.
N(c) is the number of training images belonging to class c.
| Label | Class | Training count | Class weight |
| --- | --- | --- | --- |
| 0 | Normal | 1,213 | 1.929926 |
| 1 | Pneumonia | 3,469 | 0.674834 |
The weights provide greater emphasis to the minority class during training when class-weighted learning is used.

Class weights were calculated exclusively from the cleaned training dataset.

Logistic regression and SVM used balanced class weighting; the neural networks used weighted cross-entropy with these training-derived weights.

The class weights are available in:

- `preprocessing/class_weights.csv`

### 5.7 DataLoaders
PyTorch DataLoaders were prepared for the CNN from scratch and transfer learning models.

| Parameter | Training | Validation | Testing |
| --- | --- | --- | --- |
| Default batch size | 32 | 32 | 32 |
| Shuffle | Yes | No | No |
| Data augmentation | Yes | No | No |
The preprocessing consistency checks are available in:

- `data_reports/preprocessing_consistency.csv`

## 6. Reproducibility
A reproducibility configuration was established to support consistent model development and comparison.

| Parameter | Value |
| --- | --- |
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

- `preprocessing/reproducibility_config.json`

Additional environment information and software dependencies are documented in:

- `environment_info.json`
- `requirements.txt`
Random seeds and deterministic settings are intended to improve reproducibility, although exact numerical agreement across different hardware and software environments is not guaranteed.

### Recorded training environment

| Component | Recorded value |
|---|---|
| Python | 3.13.16 |
| PyTorch | 2.14.1+cu130 |
| torchvision | 0.29.1+cu130 |
| scikit-learn | 1.6.1 |
| GPU | Tesla T4 |
| Mixed precision | Enabled |

The runtime-recorded values above are documented in `model_training/selected_configurations.json` (also available as `logs/selected_configurations.json` in the training archive). The training dependency file is [model_training/requirements_training.txt](model_training/requirements_training.txt).

| Additional package | Version | Provenance |
|---|---|---|
| MedMNIST | 3.0.2 | Confirmed by the training lead |
| NumPy | 2.4.6 | Preprocessing requirements; training-time version not recorded |
| pandas | 2.2.3 | Preprocessing requirements; training-time version not recorded |
| Matplotlib | 3.10.0 | Preprocessing requirements; training-time version not recorded |
| joblib | 1.6.0 | Preprocessing requirements; training-time version not recorded |

The archived training notebook installs MedMNIST without a version constraint; the training lead subsequently confirmed version 3.0.2. Use this pinned version when reproducing training. The remaining four package pins are recommended reconstruction versions taken from the preprocessing environment, not verified historical training versions. A complete historical dependency lock was not captured.

Dependency files by stage:

- Preprocessing: [requirements.txt](requirements.txt) and [environment_info.json](environment_info.json).
- Training: [model_training/requirements_training.txt](model_training/requirements_training.txt).
- Evaluation: [validation_requirements.txt](validation_requirements.txt).

Use GPU-compatible PyTorch and torchvision builds for training. Fixed seeds, fresh seeded training loaders and deterministic settings support reproducibility but do not guarantee bitwise agreement across environments.

### Reproducibility verification

The data preparation notebook was successfully rerun by the data lead in Google Colab. The training and evaluation leads separately executed the evaluation pipeline using the exported training predictions and confirmed matching numerical results, performance metrics and confidence intervals. These team-reported checks demonstrate preprocessing rerun success, compatibility between training outputs and evaluation code, and reproducibility of evaluation results from the same exported predictions.

Full retraining from a fresh repository clone and independent inference from saved checkpoints have not been verified. The training requirements document runtime-recorded versions, the subsequently confirmed MedMNIST version (listed above), and reconstruction pins from preprocessing. A complete historical dependency lock and fresh-environment installation have not been independently verified.

## 7. Model Development and Training

**Lead: Taha Amkadou**

The baseline was evaluated once; five trainable model families were each trained using seeds 42, 123 and 2026. Training code verifies the cleaned partition, scaler, normalization and class weights against the preprocessing artifacts.

| Model | Configuration | Search candidates (seed 42) |
|---|---|---|
| Majority baseline | Always predicts pneumonia | None |
| Logistic regression | C=0.01, L-BFGS, max_iter=5000, balanced weights | C=0.001, 0.01, 0.1, 1 |
| SVM | C=10, RBF kernel, gamma=scale, balanced weights | C=0.1, 1, 10 |
| Scratch CNN | LR=0.0003 | LR=0.001, 0.0003 |
| ResNet-18 | LR=0.0001, ImageNet initialization | LR=0.0001, 0.00003 |
| DenseNet-121 | LR=0.0001, ImageNet initialization | LR=0.0001, 0.00003 |

The scratch CNN has four blocks with 32, 64, 128 and 256 filters. Each block contains two 3 × 3 convolutions, batch normalization, ReLU and max pooling after the two convolutions. Global average pooling, dropout (0.3) and a two-output linear classifier complete the network. Both pretrained networks use ImageNet V1 weights and full fine-tuning with a two-output classification head.

| Training parameter | Scratch CNN | ResNet-18 | DenseNet-121 |
|---|---|---|---|
| Optimizer | AdamW | AdamW | AdamW |
| Weight decay | 0.0001 | 0.0001 | 0.0001 |
| Batch size | 32 | 32 | 32 |
| Maximum epochs | 30 | 15 | 15 |
| Early stopping patience | 6 | 4 | 4 |
| Loss | Weighted cross-entropy | Weighted cross-entropy | Weighted cross-entropy |

Learning rate scheduling uses ReduceLROnPlateau (factor 0.5, patience 2). Hyperparameter selection uses validation AUROC, then average precision to break ties. Neural network checkpoints retain the best validation AUROC. Test scores are exported after model development; test performance is not used for tuning in the documented code.

See [training notebook](02_Model_Training.ipynb) and [training files](model_training/). The shared archive includes model utility code, selected configurations, hyperparameter search logs, training histories, curves, 15 final trained checkpoints and 16 prediction files per evaluation split (including the baseline).

## 8. Model Evaluation and Validation

**Lead: Zenia Ichkhan**

See [validation documentation](VALIDATION_README.md), [evaluation notebook](03_Model_Evaluation_and_Validation.ipynb) and [evaluation script](evaluate.py).

Primary metrics are AUROC and average precision (AP, reported as AUPRC). Additional metrics are accuracy, balanced accuracy, sensitivity and specificity. All 16 files per split were checked for consistent labels and unique contiguous indices; this does not independently verify image identity or patient independence. SVM scores are decision margins, not probabilities.

For each trained run, validation thresholds maximize sensitivity subject to specificity ≥80%, using all distinct scores and the all-negative point. Positive predictions satisfy score ≥ threshold. Ties favor greater specificity and then higher threshold. All trained runs met the validation constraint. The baseline retains its fixed rule.

Mean validation AUROC, then AP, selects the model family; the highest validation AUROC, then AP, selects its representative run. The evaluation code records these decisions and thresholds in `locked_protocol.json` before reading test predictions.

Mean and sample SD across seeds are reported in the evaluation outputs; the baseline has no seed SD. Case-level bootstrap uses 2,000 ordinary resamples with identical case indices across models and runs. Each metric is averaged over the fixed seed runs within each resample. Percentile 95% intervals represent image-level sampling uncertainty conditional on these runs, not training or patient-level uncertainty. Paired comparisons use the same draws and are descriptive, without multiplicity adjustment.

ROC and PR curves, confusion matrices and case-level error inventories were produced. Confusion matrices summarize mean counts across seeds, not pooled unique images. Confusion matrices with error analysis serve as the interpretability artifact. Calibration, Grad-CAM and visual review of misclassified images were not performed.

## 9. Results Interpretation and Reporting

**Lead: Lucy Han**

### Test performance

Means across three seeds, except the single baseline run. AP is reported as AUPRC.

| Model | AUROC | AUPRC | Accuracy (%) | Sensitivity (%) | Specificity (%) | Balanced accuracy (%) |
|---|---:|---:|---:|---:|---:|---:|
| Majority baseline | 0.5000 | 0.6250 | 62.50 | 100.00 | 0.00 | 50.00 |
| Logistic regression | 0.9280 | 0.9265 | 78.21 | 100.00 | 41.88 | 70.94 |
| SVM | 0.9518 | 0.9671 | 84.13 | 99.23 | 58.97 | 79.10 |
| Scratch CNN | 0.9872 | 0.9910 | **90.97** | 99.74 | **76.35** | **88.05** |
| ResNet-18 | **0.9915** | **0.9947** | 89.00 | 99.83 | 70.94 | 85.38 |
| DenseNet-121 | 0.9900 | 0.9919 | 87.50 | 100.00 | 66.67 | 83.33 |

| Model | AUROC 95% CI | AUPRC 95% CI |
|---|---|---|
| Majority baseline | 0.5000–0.5000 | 0.5865–0.6635 |
| Logistic regression | 0.9026–0.9506 | 0.8926–0.9596 |
| SVM | 0.9347–0.9672 | 0.9526–0.9786 |
| Scratch CNN | 0.9793–0.9934 | 0.9850–0.9957 |
| ResNet-18 | 0.9866–0.9954 | 0.9913–0.9973 |
| DenseNet-121 | 0.9824–0.9959 | 0.9834–0.9975 |

ResNet-18 had the highest mean validation AUROC (0.999587); seed 2026 is its representative run. See [MODEL_CARD.md](MODEL_CARD.md). The scratch CNN exceeded ResNet-18 in mean test accuracy by 1.98 percentage points (95% CI 0.85 to 3.10), while its AUROC difference was −0.00434 (95% CI −0.00990 to −0.00028). These comparisons are descriptive.

| Model | False positives per run | False negatives per run |
|---|---:|---:|
| Majority baseline | 234 | 0 |
| Logistic regression | 136 | 0 |
| SVM | 96 | 3 |
| Scratch CNN | 52–61 | 1 |
| ResNet-18 | 55–87 | 0–1 |
| DenseNet-121 | 60–98 | 0 |

High sensitivity came at the cost of false positives. No trained run maintained the validation target of 80% specificity on test. Strong discrimination does not guarantee reliable performance at a fixed operating point. False positives could increase unnecessary investigations in a clinical setting; these benchmark findings do not establish clinical utility.

## 10. Repository Structure

```text
README.md
LICENSE
MODEL_CARD.md
VALIDATION_README.md
01_Data_Inspection_and_Preprocessing.ipynb
02_Model_Training.ipynb
03_Model_Evaluation_and_Validation.ipynb
evaluate.py
requirements.txt
validation_requirements.txt
environment_info.json
data_reports/
figures/
preprocessing/
templates/
model_training/
    requirements_training.txt
results/
```

Large checkpoints and test prediction files are hosted externally. See Section 11. The accompanying MIT licence should be committed as the root `LICENSE` file.

## 11. Instructions for Reproducing the Project

### A. Full training and evaluation

1. Clone the repository:

```bash
git clone https://github.com/ccheese23/500-Midterm-Report.git
cd 500-Midterm-Report
pip install -r requirements.txt
```

2. Open [the preprocessing notebook](01_Data_Inspection_and_Preprocessing.ipynb) and run sequentially. The official dataset can also be obtained with:

```python
from medmnist import PneumoniaMNIST
train = PneumoniaMNIST(split="train", size=224, download=True)
val = PneumoniaMNIST(split="val", size=224, download=True)
test = PneumoniaMNIST(split="test", size=224, download=True)
```

Expected cleaned partition sizes: 4,682 training, 524 validation and 624 test images. The notebook exports the preprocessing artifacts in Section 5.

3. Open [the training notebook](02_Model_Training.ipynb) in a GPU-enabled environment, using [model_training/requirements_training.txt](model_training/requirements_training.txt) and the provenance notes in Section 6. Install the listed dependencies in a separate training environment, using a compatible PyTorch CUDA wheel source where needed. Ensure `medmnist==3.0.2` is installed before running the notebook (replace its unpinned MedMNIST installation with `pip install medmnist==3.0.2` if necessary). Ensure the preprocessing artifacts are accessible in the cloned repository. Disable smoke testing and enable all model runs. Use a fresh output directory to avoid resuming prior runs. Run all cells sequentially, including final test-score export. The notebook creates validation/test prediction directories, logs, histories and checkpoints.

4. Use the generated output directory as the input for evaluation below.

### B. Reproduce evaluation without retraining

[Shared model training outputs (Google Drive)](https://drive.google.com/drive/folders/1Iu9skBvGKkRZCsyfhQrOVZO8rO67x8sE)

The training lead confirmed that anyone with the link can download the shared checkpoints and test predictions. Anonymous download access has not been independently verified. The training notebook, utility code, logs and validation predictions are also available in GitHub. Checkpoints and test predictions are stored externally.

Download `EXSU500_model_outputs_no_checkpoints.zip` from the shared folder (or extract it from the outer shared training archive), then extract the smaller ZIP. Select the extracted directory containing `predictions/validation/` and `predictions/test/`. Checkpoints are not required for this pathway.

### Run evaluation (both pathways)

```bash
pip install -r validation_requirements.txt
python evaluate.py /path/to/extracted_outputs results
```

Replace the input path with the generated or extracted output directory. Alternatively, run [the evaluation notebook](03_Model_Evaluation_and_Validation.ipynb) in Colab after setting the input directory. See [VALIDATION_README.md](VALIDATION_README.md) for detailed instructions.

This regenerates evaluation tables, thresholds, bootstrap intervals, paired comparisons, error inventories and figures from exported scores. It does not independently regenerate model inference. Checkpoints can be downloaded from the shared folder or regenerated by training. Both the training and evaluation leads confirmed matching evaluation outputs from separate executions using the exported predictions. Full end-to-end retraining from a fresh clone has not been independently verified.

## 12. Training and Evaluation Documentation

The original logging templates remain in `templates/`. Completed training outputs include `logs/hyperparameter_search.csv`, `logs/selected_configurations.json`, `logs/training_log.csv`, training histories and curves in the shared archive. Evaluation outputs include:

- `results/locked_protocol.json`
- `results/validation_thresholds.csv`
- `results/test_by_seed.csv`
- `results/test_summary.csv`
- `results/paired_comparisons.csv`
- `results/misclassified_cases.csv`
- Evaluation figures in `results/`

## 13. Dataset and Methodological Limitations

- Single-centre pediatric dataset; generalizability to adults and other clinical settings is unestablished.
- Class imbalance and different prevalence across partitions; prevalence alone does not explain lower specificity.
- Reduced image resolution, especially 32 × 32 classical features.
- Patient-level independence and near-duplicate absence cannot be established; three test-only duplicate groups remain.
- Image-level bootstrap intervals may not account for correlations among observations.
- High validation performance and lower test specificity may reflect score-distribution differences, validation optimization or patient-level correlations; causes are not established.
- No trained run achieved 80% test specificity at its locked threshold.
- No probability calibration, Grad-CAM, visual error review or external clinical validation.
- Evaluation uses exported predictions; independent checkpoint inference and full retraining from a fresh clone have not been established.

## 14. Team Contributions (CRediT)

| Contributor | Roles and contributions |
|---|---|
| Camille Cheeseman | Data curation, methodology, software, validation (preprocessing checks), visualization, writing – review & editing; dataset inspection, duplicate handling, preprocessing, reproducibility configuration and repository documentation. |
| Taha Amkadou | Methodology, software, investigation, visualization; model development, training, tuning, checkpointing, prediction export and training documentation. |
| Zenia Ichkhan | Formal analysis, validation, software, visualization; thresholds, model selection, uncertainty, paired comparisons, error analysis, evaluation documentation and model card. |
| Lucy Han | Writing – original draft, writing – review & editing, visualization; results synthesis, interpretation, clinical relevance, limitations and manuscript preparation. |

## 15. Project Status

| Component | Status |
|---|---|
| Data preparation and preprocessing | Completed |
| Model training and prediction export | Completed |
| Evaluation and results interpretation | Completed |
| Model card | Available |
| Dataset licensing | Verified against official sources |
| Source-code licence | MIT (agreed by all team members) |
| External archive sharing | Public link access confirmed by training lead; anonymous download not independently tested |
| Preprocessing notebook rerun | Completed by data lead |
| Training-to-evaluation integration | Confirmed by training and evaluation leads |
| Evaluation reproducibility (exported predictions) | Matching metrics and confidence intervals confirmed by both leads |
| Training dependency file | Available; runtime pins and preprocessing-derived pins distinguished |
| MedMNIST training version | 3.0.2, confirmed by training lead |
| Complete historical dependency lock | Not captured; reconstruction versions documented |
| Full end-to-end retraining | Not independently verified |
| Final manuscript and presentation | Finalization in progress |

## 16. Generative AI Disclosure

All four team members used generative AI assistance. Camille used ChatGPT for preprocessing code, debugging, concept explanations and documentation. Taha used generative AI for coding assistance and other model-development tasks. Zenia used ChatGPT for evaluation code, debugging and figures. Lucy used generative AI for coding assistance and other tasks within her results interpretation and reporting section. ChatGPT also assisted with revising the main README. The team is responsible for reviewing AI-assisted outputs and for the accuracy of the code, results and submitted materials.

## 17. References

1. Yang J, Shi R, Wei D, et al. MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. Scientific Data. 2023;10:41. https://doi.org/10.1038/s41597-022-01721-8
2. Yang J, Shi R, Ni B. MedMNIST Classification Decathlon: A Lightweight AutoML Benchmark for Medical Image Analysis. IEEE ISBI. 2021;191–195.
3. Yang J, et al. MedMNIST+ (version 3.0). Zenodo. 2024. https://doi.org/10.5281/zenodo.10519652
4. Kermany DS, Goldbaum M, Cai W, et al. Identifying medical diagnoses and treatable diseases by image-based deep learning. Cell. 2018;172(5):1122–1131.e9. https://doi.org/10.1016/j.cell.2018.02.010
5. Kermany D, Zhang K, Goldbaum M. Large Dataset of Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images. Mendeley Data. 2018;V3. https://doi.org/10.17632/rscbjbr9sj.3
6. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. CVPR. 2016. https://doi.org/10.1109/CVPR.2016.90
7. Huang G, Liu Z, Van Der Maaten L, Weinberger KQ. Densely connected convolutional networks. CVPR. 2017. https://doi.org/10.1109/CVPR.2017.243

## 18. Licence

The team's original source code is released under the MIT licence (see [LICENSE](LICENSE)). PneumoniaMNIST+ and source chest X-ray images are published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Representative and augmented image figures retain that attribution and are not relicensed under MIT. MedMNIST's own code is Apache-2.0. Third-party software and pretrained weights remain subject to their respective terms.

## Disclaimer

This repository was developed for EXSU 500 – Fundamentals of AI in Medicine at McGill University. Models and outputs are for educational and research purposes only. They have not been clinically validated and must not be used for diagnosis, treatment or clinical decision-making.
