# Hypothesis-Based End-to-End Interview Prep

This repository walks through a complete, hypothesis-driven machine learning workflow applied to a synthetic loan dataset. Starting from raw data exploration and missing-value analysis, it builds toward statistical hypothesis testing and six classification models - covering the full arc of an applied scientist or ML engineer technical interview. Two paired homework notebooks let you immediately apply the same workflow to different datasets to confirm that the skills transfer, not just the code.

---

## Learning Objectives

- Identify data quality issues (missing values, outliers, erroneous entries) and apply principled imputation strategies
- Formulate testable statistical hypotheses from exploratory visualizations
- Select and apply the correct statistical test (Mann-Whitney U, Chi-squared) for a given data type and hypothesis
- Engineer features from raw financial data: ratio features, ordinal encoding, log transforms, normalization
- Train and compare six classifiers (Logistic Regression, KNN, SVM, Perceptron, XGBoost, Random Forest) on the same dataset
- Interpret feature importance from a Random Forest and a correlation heatmap to support model explanation
- Transfer the full hypothesis-driven EDA and modeling workflow to new domains (Titanic survival, restaurant tips, breast cancer classification)

---

## Data / File Dictionary

| File | Description |
|------|-------------|
| `dummy-dataset.csv` | Synthetic loan dataset with 19 columns covering borrower demographics, credit history, and loan outcome (`Loan Status`: Fully Paid or Charged Off). Single data source for the two lesson notebooks. |
| `01_eda_and_hypothesis_testing.ipynb` | Notebook 1 (Parts 1-5): raw data ingestion, missing-value imputation, outlier detection, EDA visualizations, hypothesis formulation, and statistical inference (Mann-Whitney U, Chi-squared). Exports `filtered_data_for_modeling.csv`. |
| `02_feature_engineering_and_modeling.ipynb` | Notebook 2 (Parts 1-2): feature engineering (encoding, log transforms, normalization, feature selection), then six-classifier training and comparison. Loads `filtered_data_for_modeling.csv` from Notebook 1. |
| `eda_and_hypothesis_testing_homework.ipynb` | Homework paired with Notebook 1. Applies the same hypothesis-driven EDA workflow to Titanic survival data and a German credit risk dataset, with scaffold code and guided questions. |
| `feature_engineering_and_modeling_homework.ipynb` | Homework paired with Notebook 2. Applies feature engineering and multi-classifier comparison to a restaurant tips dataset and a breast cancer classification dataset, reinforcing encoding, ratio engineering, and feature importance interpretation. |
| `filtered_data_for_modeling.csv` | Intermediate file written by Notebook 1 and read by Notebook 2. Contains the cleaned, outlier-filtered dataset ready for feature engineering. Generated at runtime - not committed. |
| `requirements.txt` | Python package dependencies: pandas, numpy, scipy, seaborn, matplotlib, scikit-learn, xgboost, jupyter. |

---

## Workflow Diagram

```
dummy-dataset.csv
       |
       v
[ 01_eda_and_hypothesis_testing.ipynb ]
       |
       +-- Part 1: Data Overview
       |     - Shape, types, null counts, descriptive stats
       |
       +-- Part 2: Pre-Formulation Analysis
       |     - Identify data quality problems
       |     - Impute missing values per column
       |     - Detect and remove outliers (IQR method)
       |
       +-- Part 3: Exploratory Data Analysis
       |     - Three visualizations: credit score, loan purpose, home ownership
       |
       +-- Part 4: Hypothesis Formulation
       |     - Three testable hypotheses derived from EDA
       |
       +-- Part 5: Inferential Analysis
             - H1: Mann-Whitney U (Credit Score vs Loan Status)
             - H2: Chi-squared (Loan Purpose vs Loan Status)
             - H3: Chi-squared (Home Ownership vs Loan Status)
             |
             v
       filtered_data_for_modeling.csv
             |
             v
[ 02_feature_engineering_and_modeling.ipynb ]
       |
       +-- Part 1: Preprocessing & Feature Engineering
       |     - Encode categoricals, engineer DTI ratio,
       |       log transforms, normalization, feature selection
       |
       +-- Part 2: Model Building
             - Train 6 classifiers, compare accuracy,
               inspect feature importances

Homework (independent of filtered_data_for_modeling.csv):

[ eda_and_hypothesis_testing_homework.ipynb ]
       - Titanic survival: EDA + Mann-Whitney U + Chi-squared
       - German credit risk (UCI): EDA + Chi-squared

[ feature_engineering_and_modeling_homework.ipynb ]
       - Restaurant tips dataset: encoding, ratio engineering, 4-classifier comparison
       - Breast cancer (Wisconsin): full workflow transfer
```

---

## Step-by-Step Walkthrough

### Notebook 1: `01_eda_and_hypothesis_testing.ipynb`

### Part 1 - Data Overview

Load the dataset and call `.info()`, `.describe()`, `.isnull().sum()`. The goal is to understand the shape of the problem before touching any data. Note that `Credit Score` and `Annual Income` each have nearly 20,000 missing values - around 20% of rows. Months since last delinquent is missing in over half the rows, which changes the imputation strategy (it likely means "no delinquency", so filling with 0 is defensible).

### Part 2 - Pre-Formulation Analysis

Before formulating any hypothesis, clean the data. Rows missing `Loan ID`, `Customer ID`, or `Loan Status` are unusable and dropped. For numeric columns, median imputation is preferred over mean because financial data tends to be skewed by outliers. After imputation, an IQR-based outlier scan reveals that `Credit Score` contains values far outside the valid 300-850 range - these are capped by filtering rows to that range before any modeling.

### Part 3 - Exploratory Data Analysis

Three visualizations are chosen to cover different feature types:
- A boxplot of credit score by loan status (continuous vs categorical) to surface distributional differences
- A count plot of loan purpose by loan status (categorical vs categorical) to reveal category-level risk variation
- A count plot of home ownership by loan status (categorical vs categorical) to test a financial-stability proxy

Each visualization closes with an explicit hypothesis statement and a "Next Steps" note identifying the right statistical test. This discipline - visualization then hypothesis then test - is what interviewers want to see; it prevents p-hacking by committing to a test before running it.

### Part 4 - Hypothesis Formulation

Three hypotheses, one per visualization:
1. Higher credit scores are associated with a greater likelihood of full loan repayment.
2. Loans for debt consolidation are more likely to be charged off.
3. Homeowners are more likely to fully repay loans than renters or mortgage holders.

Each hypothesis is falsifiable and directly maps to a feature available in the dataset.

### Part 5 - Inferential Analysis

- **Hypothesis 1** uses the Mann-Whitney U test because credit scores are not normally distributed. The test compares rank-based medians between the two loan-status groups, making it robust to the heavy tails and outliers common in credit data.
- **Hypotheses 2 and 3** use the Chi-squared test because both features are categorical. The contingency table captures how the observed distribution of loan outcomes deviates from what would be expected under independence.

A large Chi-squared statistic (248 for home ownership) signals strong association - but association is not causation. Interviewers will probe this distinction.

### Notebook 2: `02_feature_engineering_and_modeling.ipynb`

### Part 1 - Preprocessing and Feature Engineering

Several transformations are applied before modeling:
- Ordinal encoding for "Years in current job" (< 1 year through 10+ years) preserves the natural ordering that one-hot encoding would destroy
- `Debt to Income Ratio` is created from `Monthly Debt / Annual Income` because raw debt and raw income are individually less predictive than their ratio
- Log transforms on income and debt compress right skew without losing the ordinal structure
- Min-Max normalization is applied to `Current Loan Amount` and `Years of Credit History` specifically because KNN and SVM are sensitive to feature scale
- A Random Forest feature importance pass and a correlation heatmap guide which columns to drop before fitting the final models

### Part 2 - Model Building

All six classifiers are trained on the same train/test split (80/20, `random_state=42`) to allow fair comparison. The feature matrix is standardized with `StandardScaler` before fitting SVM, KNN, and Perceptron, which require zero-mean, unit-variance inputs. Tree-based models (Random Forest, XGBoost) do not require scaling but receive the same preprocessed features for consistency. After comparing accuracy, feature importances from the Random Forest reveal which engineered features drove predictive power.

### Homework Notebooks

The two homework notebooks follow the same five-part structure as the lesson notebooks but swap in different datasets. The EDA homework targets Titanic survival data and then a German credit risk dataset - both well-known benchmarks with enough quirks (missing `age`, skewed `fare`, imbalanced `class`) to surface edge cases the lesson glossed over. The modeling homework uses a restaurant tips dataset for its compact size and clean numeric structure, then pivots to breast cancer classification to demonstrate that the same encoding, ratio-engineering, and multi-classifier comparison workflow applies in a completely different domain. Working through both confirms that the pattern transfers and is not just dataset-specific memorization.

---

## How to Run

Prerequisites: [Nix](https://nixos.org/download) with flakes enabled.

This repo's Python environment is fully project-local - a `flake.nix` devShell provides Python and `uv`, and `uv` installs every dependency pinned in `pyproject.toml`/`uv.lock` into a `.venv` inside this directory. Nothing is installed system-wide, and nothing here needs to be added to `home.nix` or `configuration.nix`.

```bash
# 1. Clone the repository
git clone https://github.com/ehcastroh-teach/Hypothesis_Based_E2E_Interview_Prep
cd Hypothesis_Based_E2E_Interview_Prep

# 2. Enter the project's dev shell - this also runs `uv sync` automatically
# the first time, creating .venv with every pinned dependency installed
nix develop

# 3. Launch Notebook 1 (EDA + Hypothesis Testing)
uv run jupyter notebook 01_eda_and_hypothesis_testing.ipynb

# Run all cells top-to-bottom. The last cell exports filtered_data_for_modeling.csv.

# 4. Launch Notebook 2 (Feature Engineering + Modeling)
uv run jupyter notebook 02_feature_engineering_and_modeling.ipynb

# 5. (Optional) Work through the homework notebooks in any order
uv run jupyter notebook eda_and_hypothesis_testing_homework.ipynb
uv run jupyter notebook feature_engineering_and_modeling_homework.ipynb
```

If you don't use Nix, any Python 3.12+ environment with `uv` installed works the same way: run `uv sync` in place of `nix develop` and use the `uv run ...` commands above unchanged.

Run Notebooks 1 and 2 in order - Notebook 2 depends on `filtered_data_for_modeling.csv` exported by Notebook 1. The homework notebooks are self-contained and can be run independently. All plots are saved automatically to `images/`.

---

## Key Concepts Glossary

| Term | Definition |
|------|------------|
| **Imputation** | Replacing missing values with a substitute (median, mode, or a domain-informed constant) rather than discarding the row |
| **IQR (Interquartile Range)** | The range between the 25th and 75th percentiles; values more than 1.5x the IQR below Q1 or above Q3 are flagged as outliers |
| **Hypothesis testing** | A statistical procedure for deciding whether observed data provide enough evidence to reject a null hypothesis |
| **Null hypothesis** | The default claim that there is no relationship between two variables (e.g., credit score has no effect on loan outcome) |
| **p-value** | The probability of observing the data - or something more extreme - if the null hypothesis were true; typically compared against a threshold of 0.05 |
| **Mann-Whitney U test** | A non-parametric test for comparing two independent groups when the data cannot be assumed to be normally distributed |
| **Chi-squared test** | A statistical test for independence between two categorical variables using a contingency table |
| **Feature engineering** | Creating new input features from existing ones (e.g., a debt-to-income ratio) to expose patterns that raw columns do not reveal |
| **Ordinal encoding** | Mapping ordered categories to integers that preserve their natural ranking |
| **Min-Max normalization** | Scaling a feature to the range [0, 1] by subtracting the minimum and dividing by the range |
| **Feature importance** | A score assigned to each input feature by a tree-based model indicating how much it contributed to reducing prediction error |
| **Confusion matrix** | A table comparing predicted labels to true labels, broken down by true positives, false positives, true negatives, and false negatives |
| **Train/test split** | Dividing data into a training set (used to fit the model) and a test set (held out to evaluate generalization) |

---

## Further Reading

- "The Elements of Statistical Learning"
- "An Introduction to Statistical Learning"
- "Nonparametric Statistics for the Behavioral Sciences"
- "XGBoost: A Scalable Tree Boosting System" (2016)
- scikit-learn User Guide: Preprocessing and feature extraction

---

## Credits and Acknowledgements

- Loan dataset structure inspired by common public credit risk benchmarks used in applied scientist and data scientist interview exercises
- Statistical testing methodology draws from Siegel and Castellan's nonparametric statistics framework
- Machine learning pipeline design informed by Hastie, Tibshirani, and Friedman's treatment of model selection and evaluation

---

## Contact and feedback

These materials are actively maintained. Bug reports and suggestions belong on the relevant repository's issue tracker. For anything about the organization itself - new topics, collaboration, general feedback - reach out via contact@ehcastroh.me

<div align="center">
  <img src="images/thumbnails/ehcastroh_teach_banner_flower.png" alt="ehcastroh" width="90" style="border-radius: 50%;" />

  <a href="https://www.ehcastroh.me">ehcastroh.me</a> · <a href="https://www.linkedin.com/in/ehcastroh/">LinkedIn</a>
</div>

<br>

<sub>Last updated: 2026-12-03</sub>
