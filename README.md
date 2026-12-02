# Predicting Tenancy Breakdown in Greater Sydney

Can a neural network spot which rental tenancies are likely to end badly, so support can reach people **before** they lose their home?

Inspired by the UN's **Project Jetson**, which uses data to predict displacement before it happens, this project applies the same idea locally. We joined **666,267 real NSW rental bond refunds (2023–2025)** with **2021 Census suburb data** and trained dense neural networks to predict tenancy distress.

> **Distress** = the landlord or agent kept more than half of the bond when the tenancy ended. It is a proxy for tenancy breakdown, not a direct measure of hardship.

---

## Key results (2025 test set)

| Model | Type | ROC-AUC | **PR-AUC** | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| **Gradient Boosting** | Baseline | **0.710** | **0.350** | **0.310** | **0.604** | **0.410** |
| E3: Class-weighted MLP | Neural network | 0.700 | 0.337 | 0.307 | 0.593 | – |
| E2: Regularised MLP | Neural network | 0.700 | 0.337 | 0.309 | 0.584 | 0.404 |
| E1: Basic MLP | Neural network | 0.697 | 0.333 | 0.305 | 0.586 | 0.401 |
| E4: Early-warning MLP | Neural network | 0.685 | 0.326 | 0.307 | 0.548 | – |
| Logistic Regression | Baseline | 0.674 | 0.317 | 0.299 | 0.545 | 0.386 |
| *No skill (guessing)* | | *0.5* | *0.179* | | | |

**PR-AUC is the main metric**, because only 18% of tenancies end in distress. A model that always says "no distress" would be 82% accurate but catch no one.

### What we found
- **There is a real but modest signal.** Every model is about **2× better than guessing**. Contacting the riskiest 20% of tenancies would reach about 40% of all distress cases.
- **Gradient Boosting beat every neural network.** The networks beat Logistic Regression but not the tree model. On tabular data with 19 features, boosted trees remain the stronger tool.
- **Early warning is possible at a small cost.** E4 drops the two features only known after a tenancy ends (tenancy length, refund month). It loses only about 3% PR-AUC, and could score a tenancy on its first day.
- **The models mostly predict from *where* a tenancy is.** Shuffling the 11 suburb features removes 71–82% of each model's skill.
- **Fairness:** the scores are well calibrated in both lower- and higher-income suburbs, but one cut-off flags about **3× as many tenancies in lower-income suburbs**. This is why the model should only be used to **direct voluntary support to areas**, never to screen individual tenants.

---

## Data

| Source | What it contains | Link |
|---|---|---|
| NSW Fair Trading: Rental Bond Refunds (2023, 2024, 2025) | One row per ended tenancy: dwelling type, bedrooms, bond paid to agent/tenant, days the bond was held | [NSW rental bond data](https://www.nsw.gov.au/housing-and-construction/rental-forms-surveys-and-data/rental-bond-data) |
| ABS Census 2021, General Community Profile by Postal Area (Tables G02, G37, G43) | Suburb income, rent, unemployment, % renting, social housing, % flats, residential movement | [ABS Census DataPacks](https://www.abs.gov.au/census/find-census-data/datapacks) |

The raw data is not stored in this repo. Download it from the links above and place it in a `data/` folder to re-run the notebooks.

**Final dataset:** 666,267 Greater Sydney tenancies × 19 features (6 about the tenancy, 11 about the suburb, 2 comparing the two). Only 0.3% of Sydney rows were removed during cleaning.

---

## Project structure

```
DL Pro/
├── notebooks/
│   ├── 01_data_prep.ipynb                 Cleaning, Census join, target creation
│   ├── 02_eda.ipynb                       12 charts on what drives distress
│   ├── 03_preprocessing_baselines.ipynb   Time-based split, scaling, LogReg + Gradient Boosting
│   ├── 04_nn_experiments_E1_E2.ipynb      Basic and regularised neural networks
│   ├── 05_nn_experiments_E3_E4.ipynb      Class weights and early-warning network
│   └── 06_advanced_evaluation.ipynb       Six-model comparison, feature importance, errors, fairness
├── charts/        All charts, grouped by stage
└── results/       Metric tables (CSV) for every model and analysis
```

**Run the notebooks in order (01 → 06).** Each one saves the files the next one needs.

---

## Method

1. **Data prep:** filtered to Greater Sydney, removed impossible values, capped extremes instead of deleting them, kept "duplicate" rows after confirming they were student rooms, and joined suburb Census data on postcode.
2. **EDA:** on 2023–24 only, so the test year stays unseen.
3. **Split by time:** train on 2023–24 (with 15% held out for validation), test on 2025. This tests what matters: can past tenancies predict next year's?
4. **Preprocessing:** median imputation, standard scaling and one-hot encoding, all fitted on training data only.
5. **Models:** two baselines (Logistic Regression, Gradient Boosting) and four Keras MLPs:

| Experiment | Change | Question |
|---|---|---|
| E1 | 64 → 32 → 16, ReLU, Adam, early stopping | Does a basic network beat the baselines? |
| E2 | + BatchNorm, Dropout 0.3, L2 | Does regularisation help? |
| E3 | + class weights | Does focusing on rare cases help? |
| E4 | E3 without end-of-tenancy features | What does a true early warning cost? |

6. **Evaluation:** thresholds chosen on validation only; bootstrap confidence intervals; permutation feature importance; error analysis; fairness by suburb income.

---

## Limitations

- **The target is a proxy.** A bond claim records a landlord's claim, not a tenant's hardship.
- **No household data.** Suburb averages drive most predictions (the ecological fallacy).
- **About 7 in 10 flags are false alarms.** Not accurate enough for decisions about individuals.
- **The full models rely on hindsight.** Tenancy length is only known once the tenancy ends.
- **The Census is from 2021**, while the tenancies are from 2023–25.
- **One test year, one training run per network, no hyperparameter tuning.** Rent is estimated as bond ÷ 4.

---

## Team

| Member | Role |
|---|---|
| Harshitha Senthilkumar | Data preparation, EDA, final integration |
| Aaryaveer | Preprocessing and baseline models |
| Khushi Mathur | Neural networks E1 and E2 |
| Anaya | Neural networks E3 and E4 |
| Yuvraj Guliani | Advanced evaluation, fairness and interpretation |

Deep Learning group project · BSc Data Science · SP Jain School of Global Management · 2026

**Tools:** Python, pandas, scikit-learn, TensorFlow/Keras, matplotlib, Google Colab
