# NHANES Obesity Prediction with Machine Learning

## Question

Can demographic and socioeconomic characteristics predict whether a U.S. adult has obesity (BMI ≥ 30)?
How does a simple baseline model (logistic regression) compare with a machine learning model (random forest),
and which factors matter most? In particular, is family income among them?

## Data

- **Source:** CDC National Health and Nutrition Examination Survey (NHANES), cycle **August 2021–August 2023**.
- **Files** (CDC SAS transport format), placed in `data/raw/` (not committed to Git):
  - `DEMO_L.xpt`: Demographic Variables and Sample Weights ([codebook](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DEMO_L.htm))
  - `BMX_L.xpt`: Body Measures ([codebook](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/BMX_L.htm))
- **Variables** (all checked against the 2021–2023 codebooks):

| Variable | Meaning | Notes from the codebook |
|---|---|---|
| `SEQN` | Participant ID | Used to merge the two files |
| `BMXBMI` | Body mass index (kg/m²) | Target: `obese = 1` if `BMXBMI >= 30` |
| `RIDAGEYR` | Age in years at screening | Top-coded: 80 = "80 or older" |
| `RIAGENDR` | Sex | 1 Male, 2 Female |
| `RIDRETH3` | Race/Hispanic origin with NH Asian | 1 Mexican American, 2 Other Hispanic, 3 NH White, 4 NH Black, 6 NH Asian, 7 Other/Multiracial (code 5 not used) |
| `DMDEDUC2` | Education, adults 20+ | 1 <9th grade … 5 College graduate+; 7 Refused, 9 Don't know → set to missing |
| `INDFMPIR` | Family income-to-poverty ratio | Top-coded: 5.00 = "5.00 or more" |

## Steps

All code is in [`notebooks/obesity_ml.ipynb`](notebooks/obesity_ml.ipynb). `random_state=42` is used everywhere.

1. **Load and merge.** `DEMO_L` has 11,933 participants and `BMX_L` has 8,860. An inner merge on `SEQN` gives 8,860 rows.
   The 3,073 participants only in `DEMO_L` were interviewed but not examined.
2. **Clean.**

   | Step | Rows dropped | Rows left |
   |---|---|---|
   | Merged | — | 8,860 |
   | Keep age ≥ 20 | 2,796 | 6,064 |
   | Missing BMI | 94 | 5,970 |
   | Missing age / sex / race | 0 | 5,970 |
   | Missing education (incl. 4 "Don't know" recoded) | 3 | 5,967 |
   | Missing income-to-poverty ratio | 775 | **5,192** |

   41.3% of the 5,192 adults are obese (2,143 of 5,192). Sex, race/ethnicity and education are one-hot encoded.
   The cleaned data are saved to `data/processed/nhanes_2021_2023_adults_clean.csv`.
3. **Split.** 80% training (4,153) and 20% test (1,039), stratified on `obese`. Both sets are 41.3% obese.
4. **Baseline model.** Logistic regression in a scikit-learn `Pipeline`:
   - age and income-to-poverty ratio are standardized;
   - the category columns pass through, with one reference category per variable dropped (Male, Non-Hispanic White, College graduate or above);
   - scikit-learn defaults (L2 penalty, `C=1.0`).
5. **Machine learning model.** Random forest with scikit-learn defaults (100 trees), using all 15 predictor columns.
6. **Validate.** Test-set metrics, using a 0.5 probability threshold for class predictions.
   Also 5-fold stratified cross-validation of ROC AUC on the training set.
7. **Interpret.**
   - Random forest: permutation importance on the test set, per column and grouped by original variable.
   - Logistic regression: odds ratios.
   - A descriptive check of obesity rate by age band and income band (training set).

## Results

### Model comparison

| Model | Accuracy | Precision | Recall | F1 | ROC AUC (test) | CV ROC AUC (train, mean ± SD) |
|---|---|---|---|---|---|---|
| Logistic regression | 0.565 | 0.434 | 0.177 | 0.252 | 0.564 | 0.609 ± 0.018 |
| Random forest | 0.597 | 0.514 | 0.441 | 0.474 | 0.591 | 0.552 ± 0.023 |

Always predicting "not obese" would give a test accuracy of 0.587.

![ROC curves](figures/roc_curves.png)

**Interpretation**

- **Both models are weak.** ROC AUC is between about 0.55 and 0.61, only a little better than chance (0.5).
  Demographic and socioeconomic variables alone do not separate obese from non-obese adults well.
- **Cross-validation and the test set disagree on which model is better.**
  - Cross-validation favours logistic regression in all 5 folds.
  - The single test set (n = 1,039) favours the random forest.
  - Given this disagreement and the small differences, neither model is shown to be clearly better.
- **Logistic regression's accuracy is below the "always not obese" reference.** At the 0.5 threshold it rarely predicts "obese"
  (recall 0.177). Because of this, ROC AUC is the fairer comparison.

### Which factors matter most

**Random forest, grouped permutation importance:** mean drop in test ROC AUC when a variable is shuffled, over 30 repeats.

| Variable | Mean AUC drop | SD |
|---|---|---|
| Age | 0.060 | 0.018 |
| Education | 0.042 | 0.013 |
| Race/ethnicity | 0.038 | 0.014 |
| Income-to-poverty ratio | 0.030 | 0.014 |
| Sex | 0.023 | 0.012 |

![Permutation importance](figures/rf_permutation_importance.png)

**Logistic regression, odds ratios:** each is relative to the reference group, holding the other predictors fixed.

| Predictor | Odds ratio | Compared with |
|---|---|---|
| Some college / AA degree | 1.671 | College graduate+ |
| High school / GED | 1.609 | College graduate+ |
| 9–11th grade | 1.551 | College graduate+ |
| Less than 9th grade | 1.350 | College graduate+ |
| Non-Hispanic Black | 1.441 | Non-Hispanic White |
| Mexican American | 1.435 | Non-Hispanic White |
| Other / Multiracial | 1.080 | Non-Hispanic White |
| Other Hispanic | 0.940 | Non-Hispanic White |
| Non-Hispanic Asian | 0.236 | Non-Hispanic White |
| Female | 1.296 | Male |
| Age | 1.023 per 10 years | — |
| Income-to-poverty ratio | 0.992 per +1 unit | — |

These odds ratios are point estimates only. scikit-learn gives no standard errors, and the L2 penalty shrinks coefficients slightly.

**Obesity rate by age and income** (training set, descriptive):

![Obesity rate by age and income](figures/obesity_rate_by_age_income.png)

| Age band | 20–29 | 30–39 | 40–49 | 50–59 | 60–69 | 70–79 | 80+ |
|---|---|---|---|---|---|---|---|
| % obese | 31.5 | 42.7 | 43.8 | 48.3 | 40.9 | 41.5 | 30.5 |

| Income-to-poverty ratio | <1.00 | 1.00–1.99 | 2.00–2.99 | 3.00–3.99 | 4.00–4.99 | ≥5.00 |
|---|---|---|---|---|---|---|
| % obese | 46.1 | 43.7 | 44.2 | 42.6 | 37.6 | 35.1 |

**In plain language**

- **Education and race/ethnicity** matter in both models.
  - Every education group below college graduate has about 1.35–1.67 times the odds of obesity of college graduates.
  - Non-Hispanic Asian adults have much lower odds than Non-Hispanic White adults (OR 0.236).
  - Non-Hispanic Black and Mexican American adults have higher odds (about 1.44).
- **Sex:** women have higher odds than men (OR 1.30). Sex is the least important variable for the random forest.
- **Age** is the most important variable for the random forest but has an odds ratio near 1 in the logistic regression.
  - The descriptive check explains why: obesity rises to a peak at ages 50–59 and then falls (an inverted U).
  - A model that is linear in age on the log-odds scale averages this to almost no effect. Trees can capture the shape.
- **Is income among the most important factors?**
  - **Random forest:** income ranks second per column and fourth when columns are grouped by variable. Its absolute contribution is small (shuffling it lowers AUC by about 0.03).
  - **Unadjusted:** obesity falls steadily with income, from 46.1% (ratio <1) to 35.1% (≥5).
  - **Logistic regression:** after adjusting for education, race/ethnicity, sex and age, income has essentially no linear association (OR 0.992 per unit).
  - A likely reason is that income overlaps with education. This was not tested directly.

## How to run

Requires Python 3 (developed with Python 3.13.1). From the project root:

```bash
# 1. Download DEMO_L.xpt and BMX_L.xpt from the CDC NHANES 2021–2023 pages into data/raw/
# 2. Create an environment and install the packages
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# 3. Run the notebook top to bottom (or open it in Jupyter and choose "Run All")
cd notebooks
jupyter nbconvert --to notebook --execute --inplace obesity_ml.ipynb
```

Versions used: pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1, matplotlib 3.11.2.

Outputs:
- `data/processed/nhanes_2021_2023_adults_clean.csv`
- `figures/roc_curves.png`
- `figures/rf_permutation_importance.png`
- `figures/obesity_rate_by_age_income.png`

## Project structure

```
nhanes-obesity-ml/
├── data/raw/              # original .xpt files (not committed)
├── data/processed/        # cleaned dataset
├── notebooks/obesity_ml.ipynb
├── figures/
├── requirements.txt
├── .gitignore
└── README.md
```

## Limitations

- **No survey weights or survey design.** NHANES is a complex, multistage probability sample. This analysis does not use
  the survey weights, strata or clusters, so the results describe **this sample**, not the U.S. adult population.
  The percentages and odds ratios above are not national estimates.
- **One survey cycle; associations, not causes.** The data are cross-sectional (2021–2023 only). None of the factors can be said to cause obesity.
- **Only demographic and socioeconomic predictors.** Diet, physical activity, health conditions, medications and
  other relevant factors are not included. This limits how well any model can predict obesity.
- **Complete-case analysis.** 775 adults (13% of those otherwise eligible) were excluded for a missing income-to-poverty ratio.
  - The CDC codebook notes the ratio is not computed when income data are missing or only a "<$20,000 / ≥$20,000" answer was given, so missingness is probably not random.
  - Excluded adults had a similar obesity rate (40.3% vs 41.3%), age and sex mix.
  - They were less often Non-Hispanic White (49.5% vs 60.5%) and less often college graduates (28.4% vs 36.6%), so the analysis sample is somewhat tilted toward those groups.
- **Top-coding.** Age is top-coded at 80 and the income-to-poverty ratio at 5.00, so differences above those values are not visible.
- **Default model settings.** Neither model was tuned.
  - The random forest's fully grown trees likely overfit; its CV AUC is lower than the logistic regression's.
  - Logistic regression treats age and income as linear on the log-odds scale, which misses the inverted-U pattern with age.
- **Uncertainty.** The test-set metrics come from one split of 1,039 people and have no confidence intervals.
  The odds ratios have no standard errors.

## Possible next steps

- Use the NHANES survey weights and design (e.g. a design-based logistic regression) for population-level estimates.
- Model age non-linearly in the logistic regression (e.g. age bands or splines).
- Tune the random forest (e.g. `min_samples_leaf`, `max_depth`) with cross-validation on the training set only.
- Add bootstrap confidence intervals for the test AUCs and odds ratios.
- Sensitivity analysis keeping adults with missing income (median imputation plus a missing-income indicator, fitted inside the pipeline).
