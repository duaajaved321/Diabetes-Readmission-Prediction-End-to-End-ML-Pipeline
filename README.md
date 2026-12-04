# Diabetes Hospital Readmission Prediction

An end-to-end machine-learning notebook that estimates whether a hospital encounter involving a patient with diabetes will be followed by a **readmission within 30 days**. The project focuses on leakage-aware evaluation, preprocessing pipelines, class imbalance, and interpretable baseline modelling.

[![Open in Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/duaajaved321/Diabetes-Readmission-Prediction-End-to-End-ML-Pipeline/blob/main/Diabetes_Readmission_End_to_End_Reviewed.ipynb)
[View the notebook on GitHub](Diabetes_Readmission_End_to_End_Reviewed.ipynb)

> **Project type:** Offline machine-learning project. There is no hosted prediction API or live demo.

## Project objective

Hospital readmission is an important healthcare quality and resource-planning measure. This project uses historical hospital encounter data to build a binary classifier for readmission within 30 days.

The original UCI target contains three values. For this project, it is converted as follows:

| Original value | Meaning | Binary target |
|---|---|---:|
| `<30` | Readmitted within 30 days | 1 |
| `>30` | Readmitted after 30 days | 0 |
| `NO` | No readmission recorded | 0 |

This is a **retrospective, near-discharge prediction exercise**. It is not designed to predict risk before admission.

## Dataset

**UCI Diabetes 130-US Hospitals for Years 1999–2008**

- 101,766 hospital encounters
- Data collected across 130 US hospitals and integrated delivery networks
- 1999–2008 observation period
- Demographic, admission, diagnosis, laboratory, and medication information
- Original readmission outcome: `<30`, `>30`, or `NO`

The notebook downloads the dataset from the UCI repository when it is run. The raw dataset is not committed to this repository.

**Source:** [UCI Machine Learning Repository — Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008)

## Workflow

The pipeline is organized into four stages: prepare the encounter data, split by patient, train the full preprocessing/model pipeline, and evaluate on patients held out from training.

```mermaid
flowchart TD
    A([UCI Diabetes<br/>130-US Hospitals dataset]) --> B[Inspect data<br/>Handle missing values]
    B --> C[Create 30-day target<br/>Engineer medication-count feature]
    C --> D[Exclude death and hospice<br/>Remove identifiers from features]
    D --> E[Patient-disjoint split<br/>StratifiedGroupKFold]

    E --> F[Training patients]
    E --> G[Held-out patients]

    F --> H[Numeric features<br/>Median imputation + scaling]
    F --> I[Categorical features<br/>Mode imputation + one-hot encoding]
    H --> J[ColumnTransformer<br/>+ Logistic Regression]
    I --> J

    J --> K[5-fold patient-aware<br/>cross-validation on training data]
    K --> L[Evaluate on held-out patients]
    G --> L

    L --> M[Metrics + confusion matrix<br/>ROC and precision-recall curves]
    L --> N[Compare with majority-class<br/>baseline]
    L --> O([Save complete<br/>preprocessing + model pipeline])

    classDef source fill:#e8f1ff,stroke:#5278b8,color:#183153,stroke-width:1.5px
    classDef prep fill:#edf7ef,stroke:#5b9670,color:#193d25,stroke-width:1.2px
    classDef split fill:#fff4df,stroke:#c28a36,color:#56390b,stroke-width:1.2px
    classDef model fill:#f1eaff,stroke:#8665b5,color:#35204f,stroke-width:1.2px
    classDef evaluate fill:#e8f6f6,stroke:#4e9292,color:#173d3d,stroke-width:1.2px
    classDef output fill:#fcecf1,stroke:#b56b84,color:#4d2332,stroke-width:1.5px

    class A source
    class B,C,D prep
    class E,F,G split
    class H,I,J,K model
    class L,M,N evaluate
    class O output
```

## Data preparation and leakage prevention

The notebook performs the following steps:

1. Replaces the source dataset's `?` missing-value marker with `NaN`.
2. Creates `number_of_medications` by counting diabetes-medication columns with a known value other than `No`.
3. Creates the binary `readmitted_30` target.
4. Excludes encounters with discharge disposition codes associated with death or hospice (11, 13, and 14).
5. Removes identifiers and selected administrative fields from the model inputs.
6. Keeps `patient_nbr` separately for grouping, but does not use it as a predictive feature.

A patient can have more than one encounter in the source data. To reduce patient-level leakage, the notebook uses `StratifiedGroupKFold` so encounters belonging to the same patient are assigned to the same split.

## Model and preprocessing

**Classifier:** `LogisticRegression` from scikit-learn.

| Component | Configuration |
|---|---|
| Model | Logistic Regression |
| Class imbalance | `class_weight="balanced"` |
| Maximum iterations | 2,000 |
| Random state | 42 |
| Numeric preprocessing | Median imputation, then `StandardScaler` |
| Categorical preprocessing | Most-frequent imputation, then `OneHotEncoder(handle_unknown="ignore")` |
| Pipeline | scikit-learn `Pipeline` + `ColumnTransformer` |

The preprocessing steps are part of the model pipeline. This means imputers, scaling parameters, and category encodings are fitted on training data rather than on the complete dataset.

The project uses class weights rather than synthetic oversampling. The complete fitted pipeline is saved as `diabetes_readmission_pipeline.joblib` when the notebook is run. Model files are excluded from Git by `.gitignore`.

## Evaluation

The notebook is designed to evaluate the model from more than one angle:

| Evaluation | Purpose |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | How many predicted 30-day readmissions are correct |
| Recall | How many actual 30-day readmissions are detected |
| F1-score | Balance between precision and recall |
| ROC-AUC | Ranking ability across classification thresholds |
| Average Precision | Precision-recall performance for the minority class |
| Confusion matrix | Counts of true/false positives and negatives |
| Classification report | Per-class precision, recall, and F1 |
| Majority-class baseline | Checks whether the model improves on a simple prior-based predictor |

A five-fold `StratifiedGroupKFold` cross-validation is run on the training portion only. A separate held-out group of patients is used for the final test evaluation. The notebook also compares the classifier with scikit-learn's `DummyClassifier(strategy="prior")`.

### Results status — no unverified scores

The notebook contains the evaluation code, but **the current GitHub repository does not contain a recorded full-dataset run or saved test metrics**. For that reason, numerical scores are intentionally not displayed here. Publishing plausible-looking values without running this exact pipeline on the real dataset would be misleading.

To produce the results, open the notebook in Google Colab and select **Runtime → Run all**. The notebook prints the cross-validation and held-out test metrics and displays the confusion matrix, ROC curve, and precision-recall curve. The held-out test results should be copied into this section only after that run is completed.

For an imbalanced target, interpret recall, precision, F1, ROC-AUC, and Average Precision alongside the positive-class prevalence; do not judge the model by accuracy alone.

## Run the project

### Option 1: Google Colab

1. Open the notebook using the **Open in Google Colab** badge above.
2. Select **Runtime → Run all**.
3. The notebook downloads and extracts the public UCI dataset.
4. Review the printed evaluation metrics and plots.
5. The complete fitted pipeline is saved as `diabetes_readmission_pipeline.joblib`.

The first run requires internet access to download the dataset.

### Option 2: Run locally

Clone the repository and install the dependencies:

```bash
git clone https://github.com/duaajaved321/Diabetes-Readmission-Prediction-End-to-End-ML-Pipeline.git
cd Diabetes-Readmission-Prediction-End-to-End-ML-Pipeline

pip install -r requirements.txt
jupyter notebook
```

Open `Diabetes_Readmission_End_to_End_Reviewed.ipynb` and run the cells from top to bottom. The notebook downloads the UCI dataset automatically; no manual dataset upload is required.

## Repository structure

```text
.
├── Diabetes_Readmission_End_to_End_Reviewed.ipynb  # Complete analysis and ML workflow
├── README.md                                       # Project documentation
├── requirements.txt                               # Python dependencies
└── .gitignore                                     # Excludes generated data and model files
```

## Key learning outcomes

- Building a complete preprocessing and modelling pipeline with scikit-learn
- Handling missing values and mixed numerical/categorical features
- Engineering features from medication records
- Defining a binary target from a multi-class outcome
- Using patient-grouped splitting and cross-validation
- Evaluating an imbalanced classifier against a simple baseline
- Inspecting logistic-regression coefficients
- Saving preprocessing and the estimator together for reuse

## Limitations and responsible use

- **Historical data:** the encounters are from 1999–2008 and may not represent current hospital practices or patient populations.
- **Retrospective prediction:** features are collected during the hospital encounter; this is not an admission-time risk model.
- **No external validation:** the notebook uses a held-out patient group from the same dataset. It does not establish generalization to other hospitals or time periods.
- **No clinical validation:** the model is an educational machine-learning exercise, not a medical device or clinical decision-support system.
- **No fairness audit:** the source includes demographic attributes such as age, gender, and race. Subgroup performance and potential bias have not been comprehensively evaluated.
- **Threshold and calibration:** the notebook uses the classifier's default prediction threshold and does not perform a dedicated probability-calibration study or clinical threshold analysis.

Predictions must not be used to make decisions about real patients.

## Dataset citation

Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999–2008*. UCI Machine Learning Repository. [https://doi.org/10.24432/C5230J](https://doi.org/10.24432/C5230J).

The dataset is distributed under the Creative Commons Attribution 4.0 International (CC BY 4.0) licence. Please retain attribution to the original dataset authors.
