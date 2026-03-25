# KonnYoeung-ML — Disease Prediction from Symptoms

A machine learning project that predicts diseases based on patient symptoms using multi-source dataset preprocessing, exploratory data analysis (EDA), and feature selection techniques.

---

## 📌 Project Overview

This project builds a disease classification model trained on symptom data. It targets **15 diseases** (e.g., dengue, malaria, diabetes, tuberculosis, pneumonia, etc.) using binary symptom features (0 = absent, 1 = present). The pipeline covers everything from raw data cleaning to feature selection, ready for model training.

---

## 🗂️ Project Structure

```
KonnYoeung-ML/
├── data/
│   ├── raw/                         # Original unprocessed datasets
│   ├── preprocessed/                # Cleaned individual datasets (dataset_1.csv – dataset_4.csv)
│   └── EDA/                         # Dataset after EDA filtering
│
├── notebooks/
│   ├── 1-1_d1_preprocessed.ipynb    # Preprocess Dataset 1 (Structured Bangla Disease-Symptom)
│   ├── 1-2_d2_preprocessed.ipynb    # Preprocess Dataset 2 (Disease and Symptoms)
│   ├── 1-3_d3_preprocessed.ipynb    # Preprocess Dataset 3 (Improved Disease Dataset)
│   ├── 1-4_d4_preprocessed.ipynb    # Preprocess Dataset 4 (SymbiPredict 2022)
│   ├── 1-5_combine_preprocessed.ipynb  # Merge all 4 datasets into one
│   ├── 2-1_EDA_before_feature_engin.ipynb  # Exploratory Data Analysis
│   └── 3-1_features_selection.ipynb        # Feature Selection
│
└── README.md
```

---

## 🔄 Pipeline

### Step 1 — Data Preprocessing (Notebooks 1-1 to 1-4)

Each of the 4 raw datasets goes through the same cleaning process:

- Load raw CSV file
- Rename and normalize column headers (lowercase, English only)
- Standardize the target column to `prognosis`
- Filter rows to a predefined list of **34 target diseases**
- Convert symptom columns to binary integers (0/1)
- Fill missing values with 0
- Drop all-zero columns
- Merge duplicate-named columns (row-wise max)
- Remove duplicate rows
- Save cleaned output to `data/preprocessed/`

### Step 2 — Dataset Combination (Notebook 1-5)

- Load all 4 preprocessed datasets
- Normalize column names (strip whitespace, lowercase, replace spaces with `_`)
- Concatenate all datasets with a union of columns, filling missing values with 0
- Map synonymous symptom columns into standardized names (e.g., `chills`, `shivering`, `cold` → `feel_cold`), reducing columns from **~140 to ~95**
- Save the combined dataset to `data/preprocessed/combined_dataset.csv`

### Step 3 — Exploratory Data Analysis (Notebook 2-1)

- Load the combined dataset (95 columns: 94 symptoms + 1 target)
- Analyze class distribution and filter to **15 diseases** with ≥ 47 cases each
- Drop any remaining all-zero symptom columns
- Visualize:
  - Disease class distribution
  - Top 20 most common symptoms
  - Symptom count per patient (most patients show ~5 symptoms)
  - Symptom-symptom correlation heatmap
  - Mean symptom presence per disease (heatmap)
- Save the filtered dataset to `data/EDA/dataset.csv`

### Step 4 — Feature Selection (Notebook 3-1)

Three statistical/ML methods are applied and combined via consensus:

| Method | Technique |
|--------|-----------|
| Filter | Chi-Square Test (`SelectKBest`) |
| Wrapper | Recursive Feature Elimination (RFE) with Random Forest |
| Embedded | Random Forest Feature Importance |

Features selected by **at least 2 out of 3 methods** are kept. Additional features are manually added based on per-disease symptom frequency analysis.

**Final selected features include:** `cough`, `fever`, `headache`, `joint_pain`, `nausea`, `rash`, `vomiting`, `weakness`, `weight_loss`, `yellow_eyes`, `frequent_urination`, `excessive_hunger`, `numbness`, `shortness_of_breath`, `skin_abnormality`, `blisters`, `chest_pain`, `sore_throat`, `wheezing`, and more.

---

## 🎯 Target Diseases

The model targets the following 15 diseases (filtered from an original list of 34):

| | | |
|---|---|---|
| Allergy | Pneumonia | Common Cold |
| Kidney Failure | Tuberculosis | Meningitis |
| Dengue | Typhoid | Malaria |
| Diabetes | Hepatitis B | Gastroenteritis |
| Anemia | Chickenpox | Jaundice |

---

## 🛠️ Tech Stack

- **Language:** Python 3
- **Environment:** Jupyter Notebook
- **Libraries:**
  - `pandas` — data loading and manipulation
  - `numpy` — numerical operations
  - `scikit-learn` — feature selection (Chi-Square, RFE, Random Forest)
  - `matplotlib` & `seaborn` — data visualization

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install -r requirements.txt
```

### Running the Notebooks

Run the notebooks in order:

```bash
jupyter notebook
```

1. `1-1_d1_preprocessed.ipynb` through `1-4_d4_preprocessed.ipynb` — preprocess each dataset
2. `1-5_combine_preprocessed.ipynb` — combine all datasets
3. `2-1_EDA_before_feature_engin.ipynb` — exploratory data analysis
4. `3-1_features_selection.ipynb` — feature selection

---

## 📊 Data Sources

The project uses 4 raw datasets placed in `data/raw/`:

| File | Description |
|------|-------------|
| `cleaned_dataset_with_english_translation.csv` | Structured Bangla Disease-Symptom dataset (with English translations) |
| `Disease_and_symptoms_dataset.csv` | General disease and symptoms dataset |
| `improved_disease_dataset.csv` | Improved disease classification dataset |
| `symbipredict_2022.csv` | SymbiPredict 2022 symptom-disease dataset |

---

## 👤 Author

| Name | GitHub |
|------|--------|
| Pichsereyvathanak KHY | [@PichSereyVathanak](https://github.com/PichSereyVathanak) |
| Phalla CHUM | [@kronos-optimize](https://github.com/kronos-optimize) |
| Sokchetra SOEUN | [@Sokchetra](https://github.com/Sokchetra) |
| Seaklang PHON | [@Seaklang](https://github.com/Seaklang) |
