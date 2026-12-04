# Airline Passenger Profiles and Satisfaction

Can a small set of profiles characterize subpopulations of airline customers? This project fits a
from-scratch Gaussian mixture model (GMM) and relates its clusters to a from-scratch NumPy neural
network that predicts satisfaction.

## Dataset

Source: [Airline Passenger Satisfaction (Kaggle)](https://www.kaggle.com/teejmahal20/airline-passenger-satisfaction)

1. Sign in to Kaggle and download the dataset.
2. Place `train.csv` and `test.csv` in `original_data/`.

The combined data should have 129,880 rows. The data files are inputs and are not produced by this code.

## Environment

Python 3 (developed with 3.13).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas scipy matplotlib scikit-learn
```

scikit-learn is used only for checks and comparison metrics, not for the GMM or network models.
A LaTeX installation is needed only to compile the write-ups.

## Layout

```
original_data/   train.csv, test.csv, concat_data.py
gmm/             gmm_em.py, gmm_k4_pca.py
nn/              forward_pass.py, backprop.py, train.py, verify.py
./               normalize_data.py, split_data.py, prepare_experiments.py,
                 run_experiments.py, analyze_experiments.py, error_analysis.py
```

## Running

Commands start from the project root.

### 1. Prepare data

```bash
(cd "original_data" && python3 concat_data.py)
cp "original_data/combined.csv" complete_data.csv
python3 normalize_data.py
```

### 2. Create the GMM splits

`gmm/` needs `gmm_train.csv`, `gmm_validate.csv` and `gmm_test.csv`: a 70/20/10 split of
`complete_data_normalized.csv` with seed 69, containing 19 features (no ID, flight distance,
delays or satisfaction).

To generate the necessary files, run
```bash
cd gmm
python3 gmm_split_data.py
```

### 3. Fit the GMM

```bash
(cd gmm && python3 gmm_em.py)       # compare values of K
(cd gmm && python3 gmm_k4_pca.py)   # final K=4 model and PCA plot
```

The reported K comparison used K = 1 to 19 and uniform noise on discrete columns
(set in `gmm_em.py`).

### 4. Main experiments

```bash
(cd nn && python3 verify.py)        # implementation checks
python3 prepare_experiments.py
python3 run_experiments.py          # runs nn/train.py for M1, V1 and V2
python3 analyze_experiments.py
python3 error_analysis.py
```

| Model | Input |
|---|---|
| Majority | none (baseline) |
| M1 | 22 features |
| V1 | 4 GMM membership probabilities |
| V2 | 22 features and 4 membership probabilities |

To train on another CSV (numeric, header row, 0/1 label last):
`python3 nn/train.py --csv FILE`. Outputs go to the current directory.

## Outputs

| Step | Files |
|---|---|
| Data preparation | `complete_data.csv`, `complete_data_normalized.csv` |
| `gmm_em.py` | in `gmm/`: `gmm_params.npz`, `gmm_{train,validate,test}_clusters.csv` |
| `gmm_k4_pca.py` | in `gmm/`: `gmm_k4_params.npz`, `gmm_{train,validate,test}_k4_clusters.csv`, `gmm_k4_pca.png` |
| `prepare_experiments.py` | in `experiments/`: `m1.csv`, `v1.csv`, `v2.csv`, `rows.csv` |
| `run_experiments.py` | in `experiments/{m1,v1,v2}/`: `log.txt`, `test_predictions.csv`, `lr_sweep.png`, `training_curves.png` |
| `analyze_experiments.py` | in `experiments/`: `results_overall.csv`, `results_by_cluster.csv` |
| `error_analysis.py` | in `experiments/`: `error_analysis.png`, `errors_by_subgroup.csv`, `misclassified.csv` |

## Expected results

From one recorded run; small differences may occur across environments.

- GMM, K=4: mean log-likelihood about -20.78 (train) and -20.76 (validation).
- Experiments: 393 rows with missing or non-numeric values dropped, leaving 129,487;
  19,425 test rows.

| Model | Accuracy | AUC | Log loss |
|---|---|---|---|
| Majority | 0.5655 | 0.5000 | 0.6845 |
| M1 | 0.9539 | 0.9919 | 0.1103 |
| V1 | 0.7979 | 0.8519 | 0.4477 |
| V2 | 0.9533 | 0.9914 | 0.1125 |

## Reports

`results.tex` and `error_analysis.tex` contain the write-ups. Compile `error_analysis.tex` from the
project root with `pdflatex` so that it finds `experiments/error_analysis.png`.

## Limitations

Results use one training seed and one network split. The GMM and network use different splits, so
some network test rows contributed to the unsupervised GMM fit.
