# Used-Vehicle ML: Price Prediction and On-Schedule Sales Classification

Two machine learning models for a used-vehicle dealership use case, built on a historical dataset of 1,815 vehicle records:

1. **Price regression:** predict a vehicle's selling price from its details.
2. **On-schedule classification:** predict whether a vehicle will sell within its permitted time, using only information available when it is prepared for sale.

**Tech:** Python, pandas, NumPy, scikit-learn, matplotlib, seaborn

---

## Results at a glance

| Task | Best model | Key results (held-out test set) |
|---|---|---|
| Price regression | Linear regression | MAE about $4,822, RMSE about $6,400, R² 0.81 |
| On-schedule classification | Logistic regression | ROC-AUC 0.755, macro F1 0.604 (baseline 0.454), recall on late vehicles 35% at the chosen cutoff |

The price model explains most of the variation in selling prices. The classifier is more modest, and the reasons are explained below.

---

## Notebooks

| Notebook | What it does |
|---|---|
| [`01-price-regression.ipynb`](01-price-regression.ipynb) | EDA, data cleaning, preprocessing pipeline, linear regression, residual and error analysis |
| [`02-on-schedule-classification.ipynb`](02-on-schedule-classification.ipynb) | Target definition, comparison of four classifiers with cross-validation, cutoff selection, final test evaluation |

---

## Project 1: Selling price regression

**Goal:** predict `SELLING_PRICE` for a used vehicle.

**Data problems found and fixed**
- Negative kilometres treated as missing
- Condition scores outside the valid 1 to 10 range treated as missing
- Zero engine size on non-electric vehicles treated as missing
- Inconsistent labels (capitalisation, spacing, "auto" and "automatic") standardised
- Two impossible future model years (2027 and 2029) kept, because the correct years cannot be determined
- `LISTING_DAYS` and `SELLING_PRICE` kept out of the predictors, since they are not known when a vehicle is first priced

**Method**
- 80/20 train/test split
- Median imputation for numeric columns and most-frequent imputation with one-hot encoding for categorical columns, all inside a scikit-learn pipeline so nothing is learned from the test set
- Linear regression

**Results**

| Metric | Value |
|---|---|
| MAE | $4,821.96 |
| RMSE | $6,399.66 |
| R² | 0.810 |

**What the errors show:** the largest mistakes come from vehicles with unusual values, such as a 1992 model year on a listing priced at about $37,000, and a vehicle with more than 950,000 km that received a negative predicted price. These cases were already flagged as data quality concerns during EDA.

---

## Project 2: Will the vehicle sell on schedule?

**Goal:** flag vehicles likely to sell late, so the dealership can act early.

**Target definition:** a vehicle is on schedule (1) if it was sold and its listing time is no more than `target_days × 2 + 2` days, where `target_days` depends on body type (for example 40 for a hatchback, 65 for a wagon). Otherwise it is late (0).

**Data**
- 1,815 records, 39 sold vehicles excluded because their schedule status could not be determined
- 1,776 vehicles used: 1,475 on schedule (83.05%) and 301 late (16.95%), so the classes are imbalanced
- 80/20 stratified split, with 5-fold cross-validation on the training set only

**Why accuracy alone is misleading:** a model that always predicts "on schedule" is right about 83% of the time without catching a single late vehicle. Every model is compared with that baseline, and the focus is on how many late vehicles each one catches.

**Models compared (cross-validated on the training set)**

| Model | Accuracy | Precision (late) | Recall (late) | Macro F1 | ROC-AUC |
|---|---|---|---|---|---|
| Majority baseline | 0.830 | 0.000 | 0.000 | 0.454 | 0.500 |
| Logistic regression | 0.556 | 0.217 | 0.622 | 0.496 | 0.633 |
| K-nearest neighbours | 0.827 | 0.000 | 0.000 | 0.453 | 0.553 |
| Decision tree | 0.456 | 0.207 | 0.780 | 0.435 | 0.623 |
| Support vector machine | 0.637 | 0.221 | 0.452 | 0.526 | 0.615 |

Logistic regression and the decision tree were within 0.01 ROC-AUC of each other, so the simpler, more interpretable model (logistic regression) was selected.

**Choosing the cutoff:** the default 0.5 cutoff flagged 49% of all vehicles as late. Using cross-validated probabilities from the training set only, the cutoff with the best macro F1 was 0.62.

**Final test results (logistic regression)**

| Cutoff | Accuracy | Precision (late) | Recall (late) | Macro F1 | ROC-AUC |
|---|---|---|---|---|---|
| Default (0.5) | 0.618 | 0.282 | 0.817 | 0.567 | 0.755 |
| Chosen (0.62) | 0.775 | 0.339 | 0.350 | 0.604 | 0.755 |

The default cutoff catches more late vehicles (82%) but flags nearly half of all vehicles. The chosen cutoff reduces false alarms at the cost of catching fewer late vehicles (35%). Which one is better depends on the dealership: if missing a late vehicle costs more than a false alarm, a lower cutoff should be used.

---

## Limitations

- **Performance is modest.** Most of the signal comes from body type, which is partly built into the target definition. The vehicle details known when a car is prepared for sale say little about how long it sits on the lot.
- **Small test set.** Only about 60 late vehicles are in the test set, so the results are noisy and a different random split could change which model wins.
- **No fixed random seed** in the notebooks, so numbers may differ slightly each run.
- **No hyperparameter tuning** yet.
- `MAKE` and `COLOUR` were tested as extra predictors and did not improve cross-validated ROC-AUC, so they were left out.

## Next steps

- Set a random seed and report results across several repeated splits
- Tune hyperparameters and compare tree ensembles
- Add stronger features, such as asking price compared with the market and the season of listing

---

## How to run

The notebooks were built in Google Colab and load the data with `files.upload()`.

**In Colab:** open a notebook, run the cells, and upload the data file when prompted.

**Locally:**
```bash
git clone https://github.com/lakshmi-naga/used-vehicle-ml.git
cd used-vehicle-ml
pip install -r requirements.txt
jupyter notebook
```
Then, in each notebook, delete the `google.colab` import and the `files.upload()` cell, and point `pd.read_csv(...)` at your local copy of the data.

## Data

The dataset (`used_vehicle_data.csv`, 1,815 rows and 18 columns) is **included** in this repository.

## Author

Lakshmi Naga
Master of Artificial Intelligence Design and Development, Seneca Polytechnic
[LinkedIn](https://www.linkedin.com/in/lakshmi-naga-a74274307)
