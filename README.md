# Explainable Machine Learning for Network Intrusion Detection

Independent Study (COSC 4050), Sam Houston State University, Fall 2026.

This project partially replicates XAI-IDS using CICIDS2017, Random Forest, approximate SVM, MLP and SHAP. It compares baseline experiments with a common preprocessing pipeline, class weighting, feature selection and redundancy removal.

## Results

| Improved model | Mean Macro F1 (five seeds) |
|---|---:|
| Balanced RF (77 features) | 76.01% |
| Approximate balanced SVM | 53.22% |
| Standard MLP | 70.67% |
| Balanced RF (73 features) | 76.44% |
| RF first 15 | 67.27% |
| RF SHAP top 15 | 74.30% |

These are descriptive results from repeated random splits, not independent external validation. Rare attack detection and false alarms remain limitations.

## Repository structure

- `Baseline/`: earlier experiment scripts and available outputs.
- `Improved_Experiments/`: common pipeline and experiment scripts.
- `Improved_Experiments/Results/`: saved metrics, rankings, reports and plots.
- `Independent_Study_Final.pdf`: final report.

## Setup

Use Python 3.13. Install dependencies with `python -m pip install -r requirements.txt`. Exact original package versions were not recorded.

Download the eight machine-learning CSV files from the [official CICIDS2017 dataset](https://www.unb.ca/cic/datasets/ids-2017.html) and extract them into a `CICIDS2017/` directory at the repository root. Raw data is not included.

Run the improved experiments from the repository root:

```bash
cd Improved_Experiments
python run_rf.py
python run_svm.py
python run_mlp.py
python run_final.py
python run_shap.py
python run_redundancy.py
python run_reduced_rf.py
python run_feature_selection.py
python run_per_class.py
python run_svm_grid.py
```

Training may take substantial time and memory. The baseline scripts use different preprocessing and should be run from `Baseline/`. Their local dataset paths were made relative for this archive. Saved outputs are from the original experiments; the packaged scripts have not been rerun.

## References

- Arreche et al. (2024), [XAI-IDS](https://doi.org/10.3390/app14104170).
- Original research code: [XAI_NIDS](https://github.com/ogarreche/XAI_NIDS).
- [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html).

See the final report for methodology, limitations and further references. Review upstream code licensing before public redistribution.
