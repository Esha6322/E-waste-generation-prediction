# Predictive Analysis of Electronic Waste Generation Using Machine Learning

Predicting **national e-waste generation per capita (kg)** from economic and digital-adoption indicators, and comparing 20+ machine learning models under a strict **leave-one-country-out** validation scheme.

> Course project: Green Computing

## Overview

The central question is: *how well can we estimate e-waste generation for a country the model has never seen?*

Because the data contains several years per country, a normal random train/test split would leak a country's other years into training and give flattering results. This project therefore holds out **entire countries** at test time (leave-one-country-out, LOCO), and tunes hyperparameters with **nested cross-validation** so the reported scores are honest.

## Dataset

File: `ewaste_final_dataset.csv` (269 rows, 40 countries, 2000-2023, median 4.5 years per country)

| Column | Meaning |
|---|---|
| `country`, `iso3`, `year` | Identifiers |
| `generated_kg_per_capita` | E-waste generated per person (kg), the **target** |
| `generated_tonnes`, `collected_tonnes`, `collection_rate_pct` | Other e-waste columns (not used as features) |
| `gdp_pc_usd`, `population`, `mobile_per100`, `internet_pct` | World Bank predictors |
| `log_gdp`, `log_pop` | Natural logs of GDP per capita and population |

**Features used by most models:** `log_gdp`, `mobile_per100`, `internet_pct`, `log_pop`, `year`

## Methodology

1. **EDA**: data coverage, target distribution, Spearman correlations.
2. **Baselines** (default settings): Mean, Linear, Ridge, ElasticNet, Huber, SVR, Kernel Ridge, Gaussian Process, Random Forest, Gradient Boosting, XGBoost.
3. **Hyperparameter tuning with nested CV**: outer loop = LOCO, inner loop = grouped 5-fold.
   - `GridSearchCV`: Gradient Boosting, SVR, Kernel Ridge
   - `RandomizedSearchCV`: Random Forest
   - Bayesian optimisation (Optuna TPE): XGBoost
4. **Stacking diagnosis and fix**: shows why the original stack (Ridge + RF + SVR) underperformed (row-wise out-of-fold leakage, wrong meta-weights, correlated base models, small data) and rebuilds it with country-grouped out-of-fold predictions.
5. **Log-target experiment**.
6. **Bootstrap uncertainty**: 2,000 resamples over countries for 95% confidence intervals.
7. **Error analysis** by country.
8. **Time-based split** (train up to 2018, test 2019+), including a check of a confound: 19 of 40 countries have no rows before 2019, so about half of that split is really a new-country test.
9. **Extra feature engineering**: growth rates, rank-in-year wealth, region / income group.

## Results (leave-one-country-out)

| Model | RMSE (kg) | MAE (kg) | R² |
|---|---|---|---|
| **SVR, tuned (nested CV)** | **3.09** | 2.24 | 0.83 |
| Stack: SVR + Kernel Ridge (average) | 3.33 | 2.31 | 0.80 |
| Kernel Ridge, tuned | 3.36 | 2.43 | 0.80 |
| SVR, default | 3.42 | 2.51 | 0.79 |
| Gaussian Process | 3.60 | 2.53 | 0.77 |
| Gradient Boosting, tuned | 3.98 | 2.93 | 0.72 |
| XGBoost, tuned | 4.01 | 2.81 | 0.71 |
| Random Forest, tuned | 4.02 | 2.86 | 0.71 |
| Linear (log GDP, log pop) | 4.08 | 2.97 | 0.70 |
| Mean baseline | 7.77 | 6.89 | -0.08 |

### Key findings

- **Kernel methods beat tree models** for predicting unseen countries. Tuned SVR (RMSE 3.09, 95% CI [2.35, 3.87]) is the best single model; all tree ensembles stay around 4.0, about the same as a simple log-linear model.
- **Tuning gains are small** (a few tenths of a kg). Un-nested tuning scores are too optimistic, which is why nested CV is used.
- **Stacking needs diversity, not more models.** A plain average of SVR and Kernel Ridge (3.33) beats the original 3-member stack (3.53) and an 8-member "everything" stack (3.49).
- **The extra engineered features did not help.** Growth rates, rank-in-year and region/income dummies made almost every model worse under LOCO. `log_gdp` alone accounts for about 82% of Random Forest's importance. With only 40 countries, extra dimensions mostly add noise.
- **New country vs. new year are different problems.** For countries the model has already partly seen, RMSE drops to about 2.1-2.3 kg, versus 3.1-4.3 kg for completely new countries.

### Limitations

- Only 269 rows and 40 countries, so the ceiling on cross-country generalisation is set by data size rather than model sophistication.
- Some implausible values exist in the data (handled partly with a robust Huber model).
- The region / income-group mapping was hand-coded and is approximate, not an official source.

## Repository structure

```
.
├── E-waste-generation-management-prediction.ipynb   # full analysis
├── ewaste_final_dataset.csv                         # dataset (add this file)
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/Esha6322/<your-repo-name>.git
cd <your-repo-name>
pip install -r requirements.txt
jupyter notebook E-waste-generation-management-prediction.ipynb
```

Place `ewaste_final_dataset.csv` in the same folder as the notebook (the notebook also finds it automatically on Kaggle under `/kaggle/input`). Running the full notebook takes a while because of the nested tuning (20,000+ model fits).

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, Optuna, Matplotlib
