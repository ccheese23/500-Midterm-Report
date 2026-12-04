# Model card: ResNet-18 (seed 2026)

Selected using validation AUROC, not test performance. ImageNet-pretrained ResNet-18 fine-tuned for binary pneumonia classification on PneumoniaMNIST+ 224 x 224 pediatric chest radiographs. The training team reports AdamW, learning rate 0.0001, class-weighted cross-entropy and training-only augmentation. See original training notebook for exact preprocessing and model loading. Checkpoint: resnet18_seed2026.pt in the shared training archive.

Operating threshold: 0.067721605 on exported pneumonia probability (positive if score >= threshold). Validation sensitivity 100%, specificity 96.30%. Test (624 images): accuracy 0.9103, AUROC 0.9940, average precision 0.9964, sensitivity 0.9974, specificity 0.7650, balanced accuracy 0.8812. TN 179, FP 55, FN 1, TP 389. Family-level uncertainty is in results/test_summary.csv.

Research and educational prototype only; not a medical device, not for clinical use. No external validation, no established patient-level independence, single-centre pediatric data and no clinical covariates. Not validated for adults, other hospitals, other imaging protocols or clinical deployment. Scores are not established calibrated probabilities. Test specificity fell below the intended 80% target.
