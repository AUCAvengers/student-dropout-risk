# Who Should Advisors Call First?
### Predicting university student dropout risk at the end of the first semester

**ISOM 835 · Predictive Analytics & Machine Learning · Suffolk University · Fall 2026**
**Team AUC Avengers:** Elder Borges da Silva · Akshada Kamble · Sarah Rafiq

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AUCAvengers/student-dropout-risk/blob/main/AUC_Avengers_notebook.ipynb)
· [Project site](https://aucavengers.github.io/student-dropout-risk/)
· [Decision memo (PDF)](AUC_Avengers_memo.pdf)

---

## Summary

Universities have more at-risk students than advisors. We built a model that, using only what an advisor knows at the end of a student's first semester, ranks students by their risk of dropping out, so the first calls go to the students most likely to leave.

On 726 students held out from model building, **98 of the model's 100 highest-risk students did drop out** (39 would be expected at random). Turned into a ranked call list, the top 100 calls per 726 students are worth an estimated **$132,000** under stated assumptions, and a second block of 100 calls adds about **$118,500**. The model misses more dropouts among students aged 20 or younger (36% vs. 22% overall), so we recommend pairing the list with a guaranteed check-in for that group.

| | Result (test set, 726 students) |
|---|---|
| Naive baseline PR-AUC | 0.391 |
| "Zero units approved" rule PR-AUC | 0.580 |
| Logistic regression PR-AUC | 0.915 |
| **Tuned gradient boosting PR-AUC (final model)** | **0.905** |
| Hit rate of the top 100 | 98% |
| Break-even risk for a call | 9% |
| Net value, top 100 calls | ≈ $132,000 (stated assumptions) |

## Objectives

1. **A real question:** at the end of semester one, will this student drop out before graduating? Owner: the Director of Student Success.
2. **Honest data:** remove every column not known at the prediction point; split before fitting anything.
3. **A validated model:** beat the obvious baselines on PR-AUC with cross-validation inside the training set and one look at the test set.
4. **A decision with a number:** a ranked call list sized to advisor capacity, valued in dollars.
5. **A trust story:** SHAP explanations, calibration, error rates by age, attendance and gender, feature-removal checks, and a monitoring plan.

## Dataset

**Predict Students' Dropout and Academic Success**, UCI Machine Learning Repository (id 697), CC BY 4.0. Martins, M. V., Tolledo, D., Machado, J., Baptista, L. M. T., & Realinho, V. (2021). 4,424 undergraduates from a Portuguese higher-education institution with enrollment, demographic, socio-economic, macroeconomic and first/second-semester academic data.

- **Unit:** one student. **Target:** Dropout = 1, Graduate = 0. The 794 still-Enrolled students are excluded (outcome unknown), leaving 3,630 (39.1% dropout).
- **Leakage removed:** the six 2nd-semester curricular columns, plus `Debtor`, `Tuition fees up to date` and `Scholarship holder` (measurement timing unverified). 27 predictors remain.
- **Split:** stratified 80/20 (2,904 train / 726 test, `random_state=835`) before any fitted step.
- The notebook loads the data with `ucimlrepo`; if the UCI server is unavailable it reads the identical file in [`data/data.csv`](data/data.csv).

## Tools

Python 3 · pandas · NumPy · scikit-learn (`HistGradientBoostingClassifier`, `LogisticRegression`, `RandomizedSearchCV`, `CalibratedClassifierCV`) · SHAP · matplotlib · ucimlrepo · Google Colab

## Repository contents

```
├── AUC_Avengers_notebook.ipynb   # full analysis, runs top to bottom with outputs
├── AUC_Avengers_memo.pdf         # two-page decision memo to the Director of Student Success
├── index.html                    # project site (GitHub Pages)
├── data/data.csv                 # UCI dataset 697 (backup copy, CC BY 4.0)
├── visualizations/               # every chart the notebook produces
│   ├── 01_calibration_cv.png
│   ├── 02_calibration_and_separation_test.png
│   ├── 03_shap_case1_confident_dropout.png
│   ├── 04_shap_case2_confident_graduate.png
│   ├── 05_shap_case3_ambiguous.png
│   ├── 06_shap_top10_features.png
│   ├── 07_errors_by_slice.png
│   └── 08_value_vs_students_called.png
├── requirements.txt
└── README.md
```

## How to run

**Colab (recommended):** click the *Open in Colab* badge above, then *Runtime → Run all*. It installs `ucimlrepo` and `shap` and finishes in about a minute.

**Locally:**
```bash
git clone https://github.com/AUCAvengers/student-dropout-risk.git
cd student-dropout-risk
pip install -r requirements.txt
jupyter notebook AUC_Avengers_notebook.ipynb
```

## Notebook map

| Section | What it does |
|---|---|
| 1–5 | Question, data, target, leakage removal, train/test split |
| 6–8 | Naive baseline, zero-units rule, logistic regression |
| 9 | Gradient boosting tuned with 5-fold stratified CV (20 settings) |
| 10 | Calibration check (Brier score, calibration plot) |
| 11 | One-time test-set evaluation of every model |
| 12 | SHAP explanations for three students |
| 13 | Error rates by age, attendance and gender; fairness check; feature-removal test |
| 14 | **Decision:** break-even risk, call-list value, sensitivity table |
| 15 | Model card |

## Key findings

- **Both models beat the baselines by a wide margin and tie each other.** Tuning added 0.006 PR-AUC in cross-validation, inside fold-to-fold noise; logistic regression scored 0.010 higher on test. We keep tuned boosting because it was chosen before the test set was opened.
- **Calibrated as is.** Test Brier score 0.100; extra sigmoid calibration did not help.
- **What drives the score:** first-semester units approved, first-semester grade and age at enrollment. Removing units approved lowers CV PR-AUC from 0.911 to 0.867; removing all first-semester results drops it to 0.689.
- **Where it fails:** misses 36% of dropouts aged 20 or younger (22% overall) and 28% of female vs. 15% of male dropouts.
- **Decision:** a call pays for itself above 9% risk, so advisor capacity is the limit. Top 100 per 726 students ≈ $132,000; the list stays profitable unless fewer than 2% of reached dropouts are retained.

## Limitations

Random rather than next-cohort validation; integer category codes treated as numbers; some predictor timing unverified; excluding Enrolled students may bias the target; dollar figures are assumptions to be replaced with institutional data after a pilot term.

## AI use

ChatGPT and Claude assisted with code organization, debugging, the decision section, and writing. The team verified the split, leakage decisions, metric, baselines, tuning, calibration, SHAP cases, slice analysis and decision assumptions.
