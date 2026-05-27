# 🏥 Predicting 30-Day Hospital Readmission in Diabetic Patients

A machine learning project using real clinical data to identify diabetic patients 
at high risk of readmission within 30 days of discharge.

---

## 📌 Project Overview

Hospital readmission within 30 days is a key quality indicator in healthcare systems 
across the EU and US. For diabetic patients, it is associated with poor glycaemic 
management, inadequate discharge planning, and insufficient post-discharge support.

This project builds and evaluates two binary classification models to predict whether 
a diabetic patient will be readmitted within 30 days — using only data available at 
the point of discharge.

**Key question:** Can we identify high-risk patients before they leave the hospital, 
using routine clinical data?

---

## 📂 Repository Structure

```
hospital_readmission/
├── data/
│   ├── diabetic_data.csv          # Raw dataset (not uploaded — see source below)
│   └── cleaned_data.csv           # Cleaned dataset after preprocessing
├── notebooks/
│   ├── 01_setup_and_first_look.ipynb
│   ├── 02_eda.ipynb
│   └── 03_modelling_v2.ipynb
├── outputs/
│   ├── 01_class_distribution.png
│   ├── 02_readmission_by_age.png
│   ├── 03_readmission_by_time.png
│   ├── 04_readmission_by_inpatient.png
│   ├── 05_correlation_heatmap.png
│   ├── 06_confusion_matrices_v2.png
│   ├── 07_roc_pr_curves_v2.png
│   └── 08_feature_importance_v2.png
└── README.md
```

---

## 📊 Dataset

**Source:** [UCI Machine Learning Repository — Diabetes 130-US Hospitals (1999–2008)](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)

- 101,766 patient encounters across 130 US hospitals
- 50 features including demographics, diagnoses, medications, and lab results
- Target variable: readmission within 30 days (`<30`), after 30 days (`>30`), or none (`NO`)

The dataset is publicly available and requires no registration to download.

---

## 🔍 Key Findings from EDA

- Only **11.4%** of patients were readmitted within 30 days — a significant class imbalance
- Patients readmitted within 30 days had on average **1.22 prior inpatient visits**, 
  versus **0.55** for non-readmitted patients — more than double
- Readmitted patients spent on average **4.8 days** in hospital versus **4.3 days**
- Three columns had over 80% missing values (`weight`: 97%, `max_glu_serum`: 95%, 
  `A1Cresult`: 83%) — notably, the absence of routine glucose and HbA1c testing 
  is itself a gap in diabetes care
- Two medication columns (`examide`, `citoglipton`) were constant across all patients 
  and were dropped

---

## 🛠️ Methods

### Preprocessing
- Removed columns with >80% missing values and zero-variance columns
- Replaced `?` placeholders with `NaN` and imputed or dropped accordingly
- Removed patients discharged to hospice or deceased (cannot be readmitted)
- Mapped ICD-9 diagnosis codes to 8 broad clinical categories
- Age brackets encoded as ordinal integers; remaining categorical columns one-hot encoded

### Modelling
- **Binary target:** 1 = readmitted within 30 days, 0 = all other outcomes
- **Imbalance handling:** `RandomOverSampler` applied inside each cross-validation fold 
  to prevent data leakage
- **Pipelines:** all preprocessing steps (oversampling, scaling) encapsulated in 
  `imblearn.Pipeline` to ensure correct data flow
- **Model selection:** 5-fold stratified cross-validation on training data
- **Threshold tuning:** default 0.5 threshold adjusted to optimise recall ≥ 0.50 
  while maximising precision

### Models compared
| Model | CV ROC-AUC | CV Recall |
|---|---|---|
| Logistic Regression | 0.646 ± 0.010 | 0.526 ± 0.010 |
| Random Forest | 0.640 ± 0.008 | 0.014 ± 0.002 |

Logistic Regression was selected as the final model based on superior and more 
consistent cross-validation performance, particularly on recall.

---

## 📈 Final Model Performance (Test Set)

**Model:** Logistic Regression with RandomOverSampler  
**Decision threshold:** 0.509

| Metric | Not Readmitted | Readmitted <30d |
|---|---|---|
| Precision | 0.92 | 0.18 |
| Recall | 0.70 | 0.51 |
| F1-score | 0.79 | 0.26 |

**ROC-AUC: 0.649 | Average Precision: 0.209**

### Confusion matrix interpretation
Of 2,263 truly high-risk patients in the test set:
- **1,144 correctly flagged** (true positives) → would receive intervention
- **1,119 missed** (false negatives) → discharged without flag
- **5,276 low-risk patients incorrectly flagged** (false positives) → unnecessary follow-up

In a clinical deployment, the tradeoff between false positives (staff workload) and 
false negatives (missed high-risk patients) would be set by the clinical team, 
not by a fixed threshold.

---

## ⚠️ Limitations and Honest Reflection

A ROC-AUC of ~0.65 is consistent with published academic results on this exact dataset 
(Strack et al., 2014). This is not a modelling failure — it reflects a genuine ceiling 
in the data.

30-day readmission is driven heavily by factors **not recorded in hospital data**: 
social support at home, housing stability, patient health literacy, GP quality, 
and adherence to post-discharge medication. No model trained on routine clinical 
encounter data alone can reliably predict it, and acknowledging this is essential 
for responsible deployment.

This project demonstrates that even a modest predictive model can add value as a 
**screening tool** — flagging the highest-risk patients for follow-up — rather than 
as a definitive diagnostic.

---

## 🧰 Tools and Libraries

- Python 3.11
- pandas, numpy
- scikit-learn
- imbalanced-learn
- matplotlib, seaborn

---

## 🚀 How to Run

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/hospital_readmission.git
cd hospital_readmission

# Install dependencies
pip install pandas scikit-learn imbalanced-learn matplotlib seaborn jupyter

# Download the dataset from UCI (link above) and place in data/

# Run notebooks in order
jupyter notebook notebooks/01_setup_and_first_look.ipynb
jupyter notebook notebooks/02_eda.ipynb
jupyter notebook notebooks/03_modelling_v2.ipynb
```

---

## 📚 Reference

Strack, B. et al. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates: 
Analysis of 70,000 Clinical Database Patient Records. *BioMed Research International.*
