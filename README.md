# Predicting Adult Obesity from Demographic and Socioeconomic Factors (NHANES 2021–2023)

## Summary

This project tests whether **age, sex, race/ethnicity, education and income** can predict obesity (BMI ≥ 30) in U.S. adults.
It compares a standard statistical model (logistic regression) with a machine learning model (random forest)
and identifies which factors matter most.

**Key findings**
- **Weak prediction:** these five factors alone predict obesity only weakly. Both models scored a ROC AUC of about 0.55–0.61,
  where 0.5 is chance and 1.0 is perfect.
- **No clear winner:** cross-validation favoured logistic regression, while the test set favoured the random forest.
- **Education and race/ethnicity** were consistently linked to obesity in both models.
- **Age** has a rise-and-fall pattern: obesity peaks at ages 50–59. The random forest captured this; logistic regression did not.
- **Income:** obesity falls as income rises (46.1% below the poverty line against 35.1% at five times the poverty line or more).
  In logistic regression, however, income added little once education was included.

**Tools:** Python, pandas, scikit-learn, matplotlib, Jupyter.

## Data

- **Source:** National Health and Nutrition Examination Survey (NHANES), CDC. Survey period August 2021 – August 2023.
- **Files** (not included in this repository; download from the CDC and place in `data/raw/`):
  - `DEMO_L.xpt`: demographics ([codebook](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DEMO_L.htm))
  - `BMX_L.xpt`: body measures ([codebook](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/BMX_L.htm))

| Variable | Description |
|---|---|
| `SEQN` | Participant ID, used to join the two files |
| `BMXBMI` | Body mass index. **Outcome:** obese = 1 if BMI ≥ 30, otherwise 0. |
| `RIDAGEYR` | Age in years (ages 80 and over are recorded as 80) |
| `RIAGENDR` | Sex |
| `RIDRETH3` | Race/ethnicity |
| `DMDEDUC2` | Education level (adults 20+) |
| `INDFMPIR` | Family income-to-poverty ratio (1.0 = at the poverty line; values of 5.0 and above are recorded as 5.0) |

## Method

All code is in [`notebooks/obesity_ml.ipynb`](notebooks/obesity_ml.ipynb).

1. **Load and merge:** joined the two files by participant ID (8,860 participants).
2. **Clean:**
   - Kept adults aged 20 and over (6,064).
   - Set "Refused" and "Don't know" answers to missing.
   - Removed participants with missing data: BMI 94, education 3, income 775.
   - **Final sample: 5,192 adults, 41.3% with obesity.**
   - Converted the categories (sex, race/ethnicity, education) to 0/1 columns.
3. **Split:**
   - **Training set:** 80% (4,153 adults), used to fit the models.
   - **Test set:** 20% (1,039 adults), held back to measure performance on unseen data.
   - Both sets have the same obesity rate.
4. **Baseline model:** logistic regression (the standard statistical version, with no penalty).
   Reference groups: Male, Non-Hispanic White, and College graduate or above.
5. **Machine learning model:** random forest, an average of 100 decision trees.
6. **Evaluation:**
   - Accuracy, precision, recall, F1 and ROC AUC on the test set.
   - 5-fold cross-validation on the training set: the training data is split into five parts, and each part is used once for testing.
7. **Interpretation:**
   - Permutation importance for the random forest: how much the score drops when a factor is randomly shuffled.
   - Odds ratios for logistic regression.

A fixed random seed (`random_state=42`) is used throughout, so results are reproducible.

## Results

### Model performance

| Model | Accuracy | Precision | Recall | F1 | ROC AUC (test) | ROC AUC (5-fold CV, mean ± SD) |
|---|---|---|---|---|---|---|
| Logistic regression | 0.564 | 0.433 | 0.179 | 0.254 | 0.564 | 0.609 ± 0.018 |
| Random forest | 0.585 | 0.497 | 0.427 | 0.459 | 0.593 | 0.551 ± 0.025 |

- **Accuracy:** share of all predictions that were correct.
- **Precision:** share of "obese" predictions that were correct.
- **Recall:** share of obese adults the model identified.
- **F1:** a single score combining precision and recall.
- **ROC AUC:** how well the model ranks people by risk (0.5 = chance, 1.0 = perfect).

For reference, predicting "not obese" for everyone gives 58.7% accuracy. ROC AUC is therefore the fairer comparison here.

![ROC curves](figures/roc_curves.png)

### Most important factors

**Random forest:** drop in ROC AUC when each factor is shuffled (larger = more important).

| Factor | Drop in ROC AUC |
|---|---|
| Age | 0.056 |
| Income | 0.038 |
| Education | 0.035 |
| Race/ethnicity | 0.034 |
| Sex | 0.026 |

![Permutation importance](figures/rf_permutation_importance.png)

**Logistic regression, odds ratios:** values above 1 mean higher odds of obesity than the comparison group, holding the other factors constant.

| Group | Odds ratio | Compared with |
|---|---|---|
| Some college / associate degree | 1.685 | College graduates |
| High school / GED | 1.624 | College graduates |
| 9th–11th grade | 1.586 | College graduates |
| Less than 9th grade | 1.384 | College graduates |
| Non-Hispanic Black | 1.446 | Non-Hispanic White |
| Mexican American | 1.429 | Non-Hispanic White |
| Other / Multiracial | 1.081 | Non-Hispanic White |
| Other Hispanic | 0.935 | Non-Hispanic White |
| Non-Hispanic Asian | 0.222 | Non-Hispanic White |
| Female | 1.300 | Male |
| Age (per 10 years) | 1.022 | — |
| Income-to-poverty ratio (per 1 unit) | 0.994 | — |

### Obesity rate by age and income (training set)

![Obesity rate by age and income](figures/obesity_rate_by_age_income.png)

| Age | 20–29 | 30–39 | 40–49 | 50–59 | 60–69 | 70–79 | 80+ |
|---|---|---|---|---|---|---|---|
| % obese | 31.5 | 42.7 | 43.8 | 48.3 | 40.9 | 41.5 | 30.5 |

| Income-to-poverty ratio | < 1 | 1–1.99 | 2–2.99 | 3–3.99 | 4–4.99 | ≥ 5 |
|---|---|---|---|---|---|---|
| % obese | 46.1 | 43.7 | 44.2 | 42.6 | 37.6 | 35.1 |

### Interpretation

- **Education:** adults without a college degree had 1.38–1.69 times the odds of obesity of college graduates.
- **Race/ethnicity:**
  - Non-Hispanic Asian adults had about one fifth of the odds of Non-Hispanic White adults.
  - Non-Hispanic Black and Mexican American adults had about 1.4 times the odds.
- **Sex:** women had about 1.3 times the odds of men.
- **Age:** age is the random forest's most important factor, but its effect is not linear.
  Logistic regression assumes a straight-line effect, so it shows almost no age effect.
- **Income:**
  - In the random forest, shuffling income lowers the score about as much as shuffling education or race/ethnicity.
  - In logistic regression, income shows almost no effect once education is included.
  - A likely explanation is the overlap between income and education. This was not tested directly.

## Limitations

- **Survey weights not applied:** results describe this sample, not the U.S. population.
- **Cross-sectional data:** one survey period, so these are associations, not causes.
- **Limited predictors:** diet, physical activity and health conditions are not included.
- **Missing income:**
  - 775 adults (13%) were excluded because their income was missing.
  - Their obesity rate was similar to the rest of the sample (40.3% vs 41.3%).
  - Fewer of them were Non-Hispanic White (49.5% vs 60.5%) or college graduates (28.4% vs 36.6%).
- **Capped values:** the CDC caps age at 80 and the income ratio at 5.
- **Untuned models:** default model settings were used, and no confidence intervals were calculated for the test scores.

## Next steps

- Apply NHANES survey weights for population-level estimates.
- Model age as a curve in logistic regression.
- Tune the random forest settings using cross-validation.
- Test whether keeping adults with missing income (using imputation) changes the results.

## How to run

```bash
# 1. Download DEMO_L.xpt and BMX_L.xpt from the CDC into data/raw/
# 2. Install packages
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# 3. Run the notebook
cd notebooks
jupyter nbconvert --to notebook --execute --inplace obesity_ml.ipynb
```

## Repository structure

```
nhanes-obesity-ml/
├── data/raw/              # CDC data files (not included)
├── data/processed/        # cleaned data, created by the notebook (not included)
├── notebooks/obesity_ml.ipynb
├── figures/
├── requirements.txt
└── README.md
```
