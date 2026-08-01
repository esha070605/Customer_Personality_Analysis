# Round 3: Source Code Submission Guide

**Project Title:** Customer Personality Analysis with Python  
**Environment:** Python 3.x (VS Code / Google Colab)  
**Submission Artifact Generated:** `Round_3_Customer_Personality_Analysis_Code.pdf`

---

## 1. Overview of Generated PDF Submission

In accordance with the **Round 3 Evaluation Rubric and Guidelines**, the source code for the **Customer Personality Analysis** project has been organized module-by-module into a formatted PDF document: **`Round_3_Customer_Personality_Analysis_Code.pdf`**.

### Quick Checklist Verification

| Requirement | Status | Description |
|---|---|---|
| **Title & Brief Note** | Completed | States project title and execution environment (*Python 3.x, VS Code / Colab*). |
| **Imports / Libraries** | Completed | Lists all dependencies (`pandas`, `numpy`, `matplotlib`, `seaborn`, `sklearn`) at the beginning. |
| **Module-by-Module Structure** | Completed | Follows the exact sub-modules defined in Round 1 and Round 2 step-by-step procedure. |
| **Plain-English Explanations** | Completed | 1–2 lines of clear explanation placed above each code block. |
| **Main / Driver Logic** | Completed | Includes `main()` driver function executing the pipeline end-to-end. |
| **Inline Comments & Docstrings** | Completed | Non-obvious decisions (median imputation, label encoding, F1 score metric, scaling) are commented. |
| **Formatting & PDF Export** | Completed | Formatted in Courier monospace font and exported directly as a single **PDF**. |

---

## 2. Structure of the Source Code Submission

Below is the complete breakdown of the code blocks and plain-English explanations included in the submission document:

### 1. Title & Brief Note
* **Project Title:** Customer Personality Analysis with Python
* **Environment Note:** Written and run in Python 3.x on VS Code / Google Colab using Scikit-Learn, Pandas, NumPy, Seaborn, and Matplotlib.

### 2. Imports / Libraries
```python
import os
import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
```

---

### 3. Code Organized Module-by-Module

#### Module 1 — Data Collection & Synthetic Data Generator
> **Logic & Explanation:** Checks if `marketing_campaign.csv` exists locally. If absent, automatically generates a realistic 600-row synthetic dataset matching Kaggle's schema to ensure the pipeline is 100% executable out-of-the-box.

```python
def generate_synthetic_data(file_path="marketing_campaign.csv"):
    """Generates synthetic dataset if original CSV/TSV file is not found."""
    np.random.seed(42)
    n_samples = 600
    ids = np.arange(1000, 1000 + n_samples)
    year_birth = np.random.randint(1950, 1998, size=n_samples)
    education = np.random.choice(['Graduation', 'PhD', 'Master', 'Basic', '2n Cycle'], size=n_samples)
    marital_status = np.random.choice(['Married', 'Together', 'Single', 'Divorced', 'Widow'], size=n_samples)
    base_income = 30000 + (2026 - year_birth) * 400
    income = np.clip(base_income + np.random.normal(0, 10000, size=n_samples), 10000, 150000)
    income[np.random.choice(n_samples, size=int(n_samples * 0.02), replace=False)] = np.nan # 2% missing

    # Generate spending, channel, campaign acceptances, and target response
    ...
```

#### Module 2 — Data Loading & Preprocessing
> **Logic & Explanation:** Reads the tab-separated dataset into Pandas, inspects missing value counts, imputes missing `Income` entries using the median (robust against skewed salary distribution), and parses `Dt_Customer` into standard datetime objects.

```python
def load_and_preprocess_data(file_path="marketing_campaign.csv"):
    """Load raw dataset, handle missing values, and convert datatypes."""
    if not os.path.exists(file_path):
        generate_synthetic_data(file_path)
    df = pd.read_csv(file_path, sep='\t' if '\t' in open(file_path).read(100) else ',')
    
    # Impute missing Income values using Median (robust against outliers)
    if df['Income'].isnull().any():
        df['Income'] = df['Income'].fillna(df['Income'].median())

    df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'], format='%d-%m-%Y', errors='coerce').ffill()
    return df
```

#### Module 3 — Feature Engineering
> **Logic & Explanation:** Derives high-level behavioral attributes: `Age` (CurrentYear - Year_Birth), `TotalChildren` (Kidhome + Teenhome), `FamilySize` (1 + Partner + Children), `TotalSpending` (sum across 6 categories), and `TotalPurchases` (sum across 4 channels), while filtering severe outliers.

```python
def perform_feature_engineering(df):
    """Calculate derived behavioral features and filter severe outliers."""
    current_year = datetime.datetime.now().year
    df['Age'] = current_year - df['Year_Birth']
    df['TotalChildren'] = df['Kidhome'] + df['Teenhome']
    partner_map = {'Married': 1, 'Together': 1, 'Single': 0, 'Divorced': 0, 'Widow': 0}
    df['FamilySize'] = 1 + df['Marital_Status'].map(partner_map).fillna(0).astype(int) + df['TotalChildren']
    df['TotalSpending'] = df['MntWines'] + df['MntFruits'] + df['MntMeatProducts'] + df['MntFishProducts'] + df['MntSweetProducts'] + df['MntGoldProds']
    df['TotalPurchases'] = df['NumDealsPurchases'] + df['NumWebPurchases'] + df['NumCatalogPurchases'] + df['NumStorePurchases']
    
    # Outlier removal (Age >= 100 or Income >= $150,000)
    df = df[(df['Age'] < 100) & (df['Income'] < 150000)].copy()
    return df
```

#### Module 4 — Exploratory Data Analysis (EDA)
> **Logic & Explanation:** Automatically generates and exports 10 statistical graphics (distributions, boxplots, heatmaps, scatter plots, pairplots) to a dedicated `plots/` directory.

```python
def perform_eda(df, output_dir="plots"):
    """Generate and save 10 exploratory visualization plots."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    sns.set_theme(style="whitegrid")
    
    # Export plots (Age distribution, Income distribution, Heatmap, Scatter plot, etc.)
    ...
```

#### Module 5 — Encoding & Data Preparation
> **Logic & Explanation:** Label-encodes categorical variables (`Education`, `Marital_Status`), drops uninformative columns (`ID`, `Dt_Customer`, constant columns), splits features $X$ and target $y$ into an 80/20 train/test split, and fits `StandardScaler`.

```python
def prepare_data(df):
    """Encode categories, split into X and y, apply stratified split, and scale numerical values."""
    df_ml = df.drop(columns=['ID', 'Dt_Customer', 'Z_CostContact', 'Z_Revenue'], errors='ignore')
    
    label_encoders = {}
    for col in ['Education', 'Marital_Status']:
        le = LabelEncoder()
        df_ml[col] = le.fit_transform(df_ml[col].astype(str))
        label_encoders[col] = le

    X = df_ml.drop(columns=['Response'])
    y = df_ml['Response']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler, label_encoders, X.columns.tolist()
```

#### Module 6 — Model Training & Evaluation
> **Logic & Explanation:** Fits Logistic Regression, Decision Tree, and Random Forest models. Evaluates models on holdout test data across Accuracy, Precision, Recall, and F1 Score, prints confusion matrices, selects the top model based on F1 Score, and outputs Feature Importances.

```python
def train_and_evaluate_models(X_train, X_test, X_tr_scaled, X_te_scaled, y_train, y_test, feature_names):
    """Fit 3 classifiers, evaluate on test set, and identify the best algorithm."""
    models_dict = {
        'Logistic Regression': (LogisticRegression(max_iter=1000, random_state=42), X_tr_scaled, X_te_scaled),
        'Decision Tree': (DecisionTreeClassifier(max_depth=5, random_state=42), X_train, X_test),
        'Random Forest': (RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42), X_train, X_test)
    }
    
    # Train, predict, evaluate, and extract feature importances
    ...
```

#### Module 7 — Single Customer Prediction Engine
> **Logic & Explanation:** Accepts custom customer profile input, applies identical feature engineering/scaling transformations, predicts response using the best model, and outputs a formatted diagnostic summary sentence.

```python
def predict_new_customer(trained_models, best_model_name, scaler, label_encoders, feature_names):
    """Predict campaign response for a new customer sample."""
    sample_cust = {'Year_Birth': 1982, 'Education': 'PhD', 'Marital_Status': 'Married', 'Income': 78000.0, ...}
    # Preprocess & predict
    ...
```

#### Module 8 — Strategic Conclusions
> **Logic & Explanation:** Summarizes key empirical findings regarding customer behavior, top spending indicators, and actionable marketing recommendations derived from the predictive model.

---

### 4. Main / Driver Code
```python
def main():
    """Main entry point orchestrating full customer personality analysis."""
    df_raw = load_and_preprocess_data("marketing_campaign.csv")
    df_clean = perform_feature_engineering(df_raw)
    perform_eda(df_clean, output_dir="plots")
    X_tr, X_te, X_tr_s, X_te_s, y_tr, y_te, scaler, encoders, feature_names = prepare_data(df_clean)
    trained_models, best_name = train_and_evaluate_models(X_tr, X_te, X_tr_s, X_te_s, y_tr, y_te, feature_names)
    predict_new_customer(trained_models, best_name, scaler, encoders, feature_names)
    display_conclusions(best_name)

if __name__ == "__main__":
    main()
```

---

## 3. PDF File Location

The output file **`Round_3_Customer_Personality_Analysis_Code.pdf`** is saved directly in your project root folder:  
`c:\Users\esha1\Desktop\Customer_Personality_Analysis\Round_3_Customer_Personality_Analysis_Code.pdf`

You can submit this PDF directly as your **Round 3 submission**!
