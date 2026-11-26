# Heart Disease Prediction

Exploratory data analysis and machine learning models to predict the presence of heart disease from clinical data, with model interpretability using SHAP.

---

## Key Features

- Statistical EDA with non-parametric tests, effect sizes and multiple-testing correction.
- Leakage-safe Pipeline; hyperparameters chosen on cross-validation only and never on the test set.
- Random Forest, Logistic Regression and SVC all reach about 89% test accuracy (test ROC-AUC 0.93-0.94).
- Zero values in Cholesterol are not missing at random, and the model exploits this data-collection artifact. It should not be read as clinical knowledge.

---

## Dataset

- **Source:** [Heart Failure Prediction Dataset](https://www.kaggle.com/fedesoriano/heart-failure-prediction) (Kaggle, fedesoriano, 2021)
- **Size:** 918 patients, 11 features + 1 target, no duplicate rows
- **Target:** `HeartDisease` (1 = heart disease, 0 = normal)
- **Features:** `Age`, `Sex`, `ChestPainType`, `RestingBP`, `Cholesterol`, `FastingBS`, `RestingECG`, `MaxHR`, `ExerciseAngina`, `Oldpeak`, `ST_Slope`

The dataset is a combination of five public heart-disease datasets (Cleveland, Hungarian, Switzerland, Long Beach VA and Statlog) over 11 common features, with duplicates already removed by its author.

The dataset is downloaded automatically with `kagglehub`, so the CSV is not included in this repository.

---

## What I did

1. **Data checks and cleaning**:
   - No missing values at first sight, but `Cholesterol` has 172 zeros and `RestingBP` has 1 zero, which are physiologically impossible so I converted them to missing values.
   - Patients with `Cholesterol = 0` have heart disease in **88%** of cases versus **48%** for the others. The missingness is therefore *not random*, so the preprocessing adds a "missing indicator" column for the imputed features.
2. **Exploratory analysis**:
   - *Shapiro-Wilk test* and *Q-Q plots*: none of the continuous variables is normally distributed so I used non-parametric methods.
   - *Spearman* correlation matrix.
   - *Mann-Whitney U* test (with Bonferroni correction and effect size r) for the 5 continuous variables.
   - *Chi-square* test (with Bonferroni correction and Cramér's V) for the 6 categorical and binary variables.
   - *PCA* for exploration only.
3. **Modelling**:
   with a single scikit-learn `Pipeline` (imputation, scaling and encoding are fitted on the training data only and so there is *no data leakage*):
   - numeric features: median imputation + missing indicator and standardization
   - categorical features: most frequent imputation and one-hot encoding
   - stratified 80/20 split (734 train / 184 test)
4. **Model comparison**:
   Logistic Regression, Decision Tree, Random Forest and SVC, first with default parameters and then tuned with `GridSearchCV` (5-fold stratified CV and optimized on ROC-AUC).
5. **Interpretability**:
   *SHAP values* on the best model selected by cross-validation.

---

## Key findings from the EDA

**Continuous variables (Mann-Whitney U).**
All five variables differ significantly between patients with and without heart disease, even after Bonferroni correction. The effect is largest for `Oldpeak` and `MaxHR` (|r| ≈ 0.40), moderate for `Age` (|r| ≈ 0.29) and small for `RestingBP` and `Cholesterol` (|r| ≈ 0.11). Patients with heart disease tend to be older, have a higher `Oldpeak` and a lower `MaxHR`.

**Categorical variables (chi-square + Cramér's V).**
All six are significantly associated with the target:

| Feature          | Cramér's V |
|------------------|:----------:|
| `ST_Slope`       | 0.62       |
| `ChestPainType`  | 0.54       |
| `ExerciseAngina` | 0.49       |
| `Sex`            | 0.30       |
| `FastingBS`      | 0.26       |
| `RestingECG`     | 0.11       |

**Correlations (Spearman).**
Among the numeric variables, the ones most correlated with `HeartDisease` are `Oldpeak` (ρ = 0.42), `MaxHR` (ρ = -0.40), `Age` (ρ = 0.29) and `FastingBS` (ρ = 0.27), while `RestingBP` and `Cholesterol` show only weak correlations (≈ 0.11-0.12). This agrees with the effect sizes found with the Mann-Whitney U test. The correlations between the predictors are low to moderate (the highest is between `Age` and `MaxHR`).

![Spearman correlation matrix](image/correlation_plot.png)

**PCA.**
After preprocessing there are 22 features: 11 principal components are needed to explain 90% of the variance and this means that the information is spread over many variables.

![PCA of preprocessed features](image/pca_plot.png)

---

## Results

Metrics after hyperparameter tuning (test set = 184 patients):

| Model               | Best hyperparameters                                                | ROC-AUC train | ROC-AUC CV (5-fold) | ROC-AUC test | Accuracy test |
|---------------------|---------------------------------------------------------------------|:-------------:|:-------------------:|:------------:|:-------------:|
| Random Forest       | `n_estimators=100`, `max_depth=5`, `max_features="sqrt"`            | 0.965         | **0.933**           | 0.938        | 0.891         |
| Logistic Regression | `C=1`                                                               | 0.936         | 0.928               | 0.932        | 0.891         |
| SVC                 | `kernel="linear"`, `C=100`, `gamma="scale"`                         | 0.933         | 0.925               | 0.939        | 0.891         |
| Decision Tree       | `max_depth=5`, `min_samples_leaf=4`, `min_samples_split=10`         | 0.956         | 0.884               | 0.871        | 0.804         |

| ROC curve (Random Forest) | Confusion matrix (Random Forest) |
|:-------------------------:|:--------------------------------:|
| ![ROC Random Forest](image/ROC_Random%20Forest.png) | ![Confusion matrix Random Forest](image/confusion_matrix_Random%20Forest.png) |

Images for the other models are in the [`image/`](image) folder.

**Model selection.**
Random Forest has the best cross-validated ROC-AUC, so I used it for the SHAP analysis. However, Random Forest, Logistic Regression and SVC perform almost the same with all around 89% test accuracy. With only 184 test patients, the differences between them are within the noise and a simple model such as Logistic Regression is just as good. The Decision Tree is clearly worse and has the largest train-CV gap (0.073) and this is a sign of overfitting.
*Hyperparameters* were chosen on cross-validation only, never on the test set.

*Random Forest* correctly detects 96 of the 102 patients with heart disease in the test set and misses 6 of them (false negatives) and wrongly flags 14 healthy patients (false positives). In a screening context false negatives are usually the costlier error and so the decision threshold would need to be chosen with that trade-off in mind.

---

## Interpretability (SHAP)

![SHAP summary plot](image/SHAP_plot.png)

For the Random Forest, the most influential features are:

- `ST_Slope`: an **upward** slope lowers the predicted risk while a **flat** slope raises it.
- `ChestPainType = ASY` (asymptomatic) raises the predicted risk.
- `ExerciseAngina = Y` raises the risk.
- A higher `MaxHR` lowers the risk, a higher `Oldpeak` raises it.

This is consistent with the Cramér's V ranking obtained in the EDA.

The **missing-cholesterol indicator** also pushes the prediction towards heart disease. This probably reflects how the data were collected since the zeros are concentrated in sick patients.

---

## Limitations

- Small dataset (918 patients) and a single train/test split, so all metrics have wide uncertainty.
- The cholesterol "missing" pattern is a data-collection artifact and the model exploits it.
- The sample is unbalanced by sex (725 men vs 193 women).
- No external validation on other hospitals or populations.

---

## How to run

```bash
git clone https://github.com/carlofrigenti/heart-disease-prediction.git
cd heart-disease-prediction
pip install -r requirements.txt
jupyter notebook heart_disease_prediction.ipynb
```

Developed with Python 3.13.
The dataset is downloaded automatically on first run through `kagglehub`

## Repository structure

```
├── heart_disease_prediction.ipynb
├── README.md
├── requirements.txt
├── LICENSE
└── image/
```

## Dataset citation

fedesoriano. (September 2021). Heart Failure Prediction Dataset. Retrieved from https://www.kaggle.com/fedesoriano/heart-failure-prediction.

## Author

**Carlo Frigenti**:
[GitHub](https://github.com/carlofrigenti)
[LinkedIn](https://www.linkedin.com/in/carlo-frigenti-a33301316)
