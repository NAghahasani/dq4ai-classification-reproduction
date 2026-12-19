# DQ4AI Classification Baseline Reproduction

GPU-accelerated reproduction and empirical analysis of the **DQ4AI** classification benchmark on the **Contraceptive Method Choice (`cmc.data`)** dataset under the `train_polluted_test_clean` scenario.

## Attribution & Reference
This repository is a reproduction study inspired by and built upon the official **DQ4AI** framework introduced in:

> Budach, L., Feuerpfeil, M., Ihde, N., Nathansen, A., Noack, N., Patzlaff, H., Naumann, F., & Harmouch, H. (2022). *The Effects of Data Quality on Machine Learning Performance*. arXiv preprint arXiv:2207.14529.

## Scope & Experimental Setup
- **Dataset:** `cmc.data` — 3-class tabular classification (295 test samples).
- **Data Quality Dimensions (6):** `ClassBalance`, `Completeness`, `ConsistentRepresentation`, `FeatureAccuracy`, `TargetAccuracy`, and `Uniqueness`.
- **Models Evaluated (8):** Logistic Regression, Decision Tree, Gradient Boosting, PyTorch KNN, PyTorch MLP (default, 5-layer, 10-layer), and PyTorch SVM.
- **GPU Compatibility Fixes:** Enabled PyTorch GPU experiment classes, added a default `random_state` to `PytorchMLPClassifier`, set `DataLoader(num_workers=0)` for Colab stability, and implemented 0-indexed label remapping for CUDA cross-entropy compatibility.

## Key Findings
- **Gradient Boosting** is the most robust model across data quality degradation, while **Logistic Regression**, **PyTorch KNN**, and **Decision Tree** show steady, predictable sensitivity—especially under label noise (`TargetAccuracy`).
- **PyTorch MLP-5**, **PyTorch MLP-10**, and **PyTorch SVM** suffer from majority-class collapse on this small tabular dataset even at low pollution levels.
- Overall dimension sensitivity aligns with Table 3 of the original DQ4AI paper.

![Baseline Weighted F1](figures/cmc_baseline_f1.png)
![Baseline Accuracy](figures/cmc_baseline_accuracy.png)

## Repository Structure
```text
.
├── notebooks/
│   └── 01_baseline_cmc_reproduction.ipynb
├── results/
│   └── classification_results_cmc_train_polluted.json
├── figures/
│   └── cmc_baseline_degradation.png
├── src/
├── requirements.txt
└── README.md
```

## Quick Start
```bash
pip install -r requirements.txt
```
Open `notebooks/01_baseline_cmc_reproduction.ipynb` and run all cells (`RUN_EXPERIMENTS = False` by default) to reproduce all summary tables and figures directly from the persisted JSON results.
