# EXSU 500: model evaluation and validation

## Reproduce
Extract the nested `EXSU500_model_outputs_no_checkpoints.zip` from the team's shared training archive. Run `python evaluate.py /path/to/extracted_outputs results`, or open the included notebook in Colab and set the input directory. No retraining is necessary. Input CSVs are not redistributed in this package. The analysis uses the exported scores, not fresh inference from checkpoints.

## Protocol
The 524 validation labels (389 pneumonia, 135 normal) and 624 test labels (390 pneumonia, 234 normal) were verified to agree across all 16 prediction files per split, with unique contiguous image indices. This verifies internal CSV consistency, not independently verified image identity or patient independence. For each trained run, candidate thresholds were all distinct validation scores plus the all-negative point. Predictions were positive when score >= threshold. We maximized sensitivity subject to specificity >= 0.80; ties were resolved by greater specificity then higher threshold. Every trained run met the validation constraint. The majority baseline always predicts pneumonia. SVM scores are decision margins, not probabilities. Thresholds and model choice were written to locked_protocol.json before the code read test predictions. Mean validation AUROC, then AUPRC, selected the model family; highest validation AUROC then AUPRC selected its representative run. This additional tie/representative policy was chosen for reproducibility and should be confirmed by the team.

Test metrics include accuracy, AUROC, average precision (reported as AUPRC), sensitivity, specificity and balanced accuracy. Mean and sample SD across seeds are reported; the baseline has no seed SD. Logistic regression and SVM predictions produced identical metrics across seeds. Case-level bootstrap used 2,000 ordinary resamples, with identical sampled case indices across all runs and models. Each bootstrap metric was averaged across the fixed seed runs; percentile 95% intervals quantify case sampling uncertainty conditional on those runs, not training or patient-level uncertainty. Paired differences use those same draws; intervals are descriptive, not multiplicity-adjusted. ROC/PR curves emphasize each family's validation-selected run; faint traces represent all runs. Confusion matrices show mean counts over seeds (not pooled unique images).

## Results and error analysis
All trained models improved over the majority baseline. ResNet-18 had the highest mean validation AUROC (0.999587), and is the validation-selected family. On test, it had the highest mean AUROC (0.9915) and AP (0.9947). The scratch CNN had the highest mean accuracy (90.97%), balanced accuracy (88.05%) and specificity (76.35%). Its paired accuracy difference relative to ResNet-18 was 1.98 percentage points (95% case-bootstrap CI 0.85 to 3.10); its AUROC difference was -0.00434 (95% CI -0.00990 to -0.00028). These are descriptive comparisons. No trained run maintained 80% test specificity. High sensitivity was accompanied by false positives: the scratch CNN had 52–61 false positives and one false negative per run; ResNet-18 had 55–87 false positives and zero or one false negative. DenseNet-121 had zero false negatives but 60–98 false positives. Logistic regression had 136 false positives and zero false negatives per run; SVM had 96 false positives and three false negatives. The confusion matrix and case-level error inventory satisfy the assignment's permitted confusion-matrix-with-error-analysis artifact; no Grad-CAM or visual image review was performed. No claims about radiographic features are made.

Validation performance was very high, while test specificity was lower. Potential contributors include score-distribution differences, threshold selection on validation, and possible patient-level correlations; the change in prevalence alone does not explain a change in specificity. The official dataset partitions do not establish patient independence. The study is internally evaluated only and cannot establish clinical generalizability. Exported predictions were supplied by the training teammate, so the analysis cannot independently establish whether test scores had previously been inspected or independently reproduce model inference. Team should confirm preprocessing, duplicate handling and training-side leakage safeguards.

## Files
- evaluate.py and notebook: reproducible evaluation
- results/locked_protocol.json and validation_thresholds.csv: frozen selection
- results/test_by_seed.csv and test_summary.csv: metrics and uncertainty
- results/paired_comparisons.csv: paired bootstrap differences
- results/misclassified_cases.csv: case indices and errors
- results/*.png: manuscript figures
- MODEL_CARD.md: validation-selected model card draft

## Disclosure
ChatGPT assisted with evaluation code, debugging, figures and drafting analysis documentation. 