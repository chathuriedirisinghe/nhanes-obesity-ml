# Can we predict obesity from age, sex, race, education and income?

A beginner machine learning project using U.S. health survey data.

## The question

If we only know a person's **age, sex, race/ethnicity, education and income**,
can a computer model guess whether they have **obesity** (a BMI of 30 or more)?

We also ask: **which of these factors matter most?** Is income one of them?

## The data

- **Source:** NHANES (National Health and Nutrition Examination Survey), run by the CDC.
- **Years:** August 2021 to August 2023.
- **Files** (download them from the CDC website and put them in `data/raw/`):
  - `DEMO_L.xpt`: age, sex, race, education, income ([what the columns mean](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DEMO_L.htm))
  - `BMX_L.xpt`: body measurements, including BMI ([what the columns mean](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/BMX_L.htm))

**Columns used:**

| Column | What it is |
|---|---|
| `SEQN` | Person ID number (used to join the two files) |
| `BMXBMI` | BMI. We call someone "obese" if this is 30 or more. |
| `RIDAGEYR` | Age in years (everyone 80 or older is recorded as 80) |
| `RIAGENDR` | Sex |
| `RIDRETH3` | Race/ethnicity |
| `DMDEDUC2` | Education level (adults 20 and older) |
| `INDFMPIR` | Family income compared with the poverty line (1 = at the poverty line; values of 5 or more are recorded as 5) |

## What we did

All the code is in [`notebooks/obesity_ml.ipynb`](notebooks/obesity_ml.ipynb).

**1. Load and combine the files.** We joined the two files using each person's ID number. That gave 8,860 people.

**2. Clean the data.**
- Kept adults aged 20 and older: 6,064 people.
- Removed people with missing information:

  | Missing | People removed |
  |---|---|
  | BMI | 94 |
  | Education (including 4 "Don't know" answers) | 3 |
  | Income | 775 |

- **Final group: 5,192 adults.** Of these, **41.3% have obesity**.

**3. Split the data.**
- **Training set:** 80% of people (4,153). The models learn from them.
- **Test set:** 20% (1,039). Kept hidden until the end, to test the models fairly on people they have never seen.

**4. Simple model: logistic regression.** The standard statistics model for a yes/no outcome.

**5. Machine learning model: random forest.** Builds 100 decision trees and averages their answers.
A decision tree is a set of yes/no questions, like "Is age under 45?".

**6. Checked how good each model is,** on the test set and with **cross-validation**:
the training data is split into 5 parts, and each part takes a turn as a mini test set.

**7. Looked at which factors matter most.**

## Results

### How good are the models?

| Model | Accuracy | Precision | Recall | F1 | ROC AUC (test set) | ROC AUC (cross-validation) |
|---|---|---|---|---|---|---|
| Logistic regression | 0.565 | 0.434 | 0.177 | 0.252 | 0.564 | 0.609 ± 0.018 |
| Random forest | 0.597 | 0.514 | 0.441 | 0.474 | 0.591 | 0.552 ± 0.023 |

**What these mean:**
- **Accuracy:** how many people the model got right, out of everyone.
- **Precision:** when the model says "obese", how often it is right.
- **Recall:** out of the people who really are obese, how many the model found.
- **F1:** one number that combines precision and recall.
- **ROC AUC:** how well the model ranks people from least to most likely to be obese.
  **0.5 is a coin flip, 1.0 is perfect.**

![ROC curves](figures/roc_curves.png)

*The closer a curve is to the top-left corner, the better the model. The dotted line is a coin flip.*

**In short:**
- **Both models are only a little better than a coin flip** (ROC AUC about 0.55–0.61).
  Age, sex, race, education and income alone are not enough to predict obesity well.
- **Neither model is clearly better.** Cross-validation favours logistic regression, but the test set favours the random forest.
- **Guessing "not obese" for everyone would be right 58.7% of the time.** That is higher than the logistic regression's accuracy,
  so accuracy alone is not a good way to judge these models.

### Which factors matter most?

**Random forest:** we shuffled each factor to make it useless and measured how much the model's score (ROC AUC) dropped.
A bigger drop means the factor matters more.

| Factor | Drop in score |
|---|---|
| Age | 0.060 |
| Education | 0.042 |
| Race/ethnicity | 0.038 |
| Income | 0.030 |
| Sex | 0.023 |

![Permutation importance](figures/rf_permutation_importance.png)

**Logistic regression, odds ratios:** an odds ratio above 1 means higher odds of obesity than the comparison group, and below 1 means lower odds.

| Group | Odds ratio | Compared with |
|---|---|---|
| Some college / associate degree | 1.671 | College graduates |
| High school / GED | 1.609 | College graduates |
| 9th–11th grade | 1.551 | College graduates |
| Less than 9th grade | 1.350 | College graduates |
| Non-Hispanic Black | 1.441 | Non-Hispanic White |
| Mexican American | 1.435 | Non-Hispanic White |
| Other / Multiracial | 1.080 | Non-Hispanic White |
| Other Hispanic | 0.940 | Non-Hispanic White |
| Non-Hispanic Asian | 0.236 | Non-Hispanic White |
| Women | 1.296 | Men |
| Every 10 years older | 1.023 | — |
| Every +1 in income ratio | 0.992 | — |

**Obesity by age and by income:**

![Obesity rate by age and income](figures/obesity_rate_by_age_income.png)

| Age | 20–29 | 30–39 | 40–49 | 50–59 | 60–69 | 70–79 | 80+ |
|---|---|---|---|---|---|---|---|
| % with obesity | 31.5 | 42.7 | 43.8 | 48.3 | 40.9 | 41.5 | 30.5 |

| Income ratio | under 1 | 1–1.99 | 2–2.99 | 3–3.99 | 4–4.99 | 5 or more |
|---|---|---|---|---|---|---|
| % with obesity | 46.1 | 43.7 | 44.2 | 42.6 | 37.6 | 35.1 |

### What we learned

- **Education matters.** People without a college degree had about 1.35 to 1.67 times the odds of obesity of college graduates.
- **Race/ethnicity matters.**
  - Non-Hispanic Asian adults had much lower odds (about a quarter of the odds of Non-Hispanic White adults).
  - Non-Hispanic Black and Mexican American adults had higher odds (about 1.44 times).
- **Women** had somewhat higher odds than men (about 1.3 times).
- **Age matters, but not in a straight line.** Obesity goes **up until ages 50–59, then down again.**
  The random forest picked this up. Logistic regression assumes a straight line, so it showed almost no age effect.
- **Income:**
  - Obesity is lower at higher incomes: 46.1% below the poverty line, against 35.1% at 5 times the poverty line or more.
  - The random forest found income useful, but its effect was small.
  - Logistic regression found almost no income effect once education was included.
    This may be because income and education are closely linked, but we did not test this.

## How to run it

You need Python 3. In a terminal, from the project folder:

```bash
# 1. Download DEMO_L.xpt and BMX_L.xpt from the CDC website into data/raw/

# 2. Create a Python environment and install the packages
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Run the whole notebook
cd notebooks
jupyter nbconvert --to notebook --execute --inplace obesity_ml.ipynb
```

Or open `notebooks/obesity_ml.ipynb` in Jupyter and click **Run All**.

This creates the clean data in `data/processed/` and the charts in `figures/`.

## Limitations (what this project can't tell us)

- **The results describe these survey participants, not all U.S. adults.**
  NHANES has special "survey weights" for getting national estimates. We did not use them.
- **The results show links, not causes.** For example, we can't say that education *causes* lower obesity.
  The data also come from a single survey period (2021–2023).
- **We only used age, sex, race, education and income.**
  Diet, exercise, health conditions and many other things that affect obesity were not included.
- **775 people were removed because their income was missing.**
  - They had a similar obesity rate to the people we kept (40.3% vs 41.3%).
  - But fewer of them were Non-Hispanic White (49.5% vs 60.5%) or college graduates (28.4% vs 36.6%).
- **Ages over 80 and income ratios over 5 are capped** by the CDC, so we can't see differences above those values.
- **We used the models' default settings** and did not try to improve them.
- **The test set is fairly small (1,039 people)**, so the scores could shift a bit with a different split.

## Ideas for next steps

- Use the NHANES survey weights to get results for all U.S. adults.
- Let the logistic regression model age as a curve, not a straight line.
- Try different random forest settings to see if it improves.
- Keep the people with missing income (for example, by filling in a typical value) and see if the results change.

## Folders

```
nhanes-obesity-ml/
├── data/raw/              # original CDC files (not uploaded)
├── data/processed/        # clean data made by the notebook (not uploaded)
├── notebooks/obesity_ml.ipynb
├── figures/
├── requirements.txt
└── README.md
```
