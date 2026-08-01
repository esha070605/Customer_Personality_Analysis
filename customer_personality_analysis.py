"""
================================================================================
PROJECT TITLE: Customer Personality Analysis with Python
================================================================================
Environment: Python 3.x, VS Code / Google Colab

1. PROJECT DESCRIPTION
----------------------
Customer Personality Analysis is a detailed analysis of a company's ideal
customers. It helps a business to better understand its customers and makes it
easier for them to modify products according to the specific needs, behaviors,
and lifestyles of different customer segments.

This project implements an end-to-end Data Science and Machine Learning pipeline
to analyze customer demographics and purchasing behaviors, perform feature
engineering to extract meaningful insights, and train classification models to
predict whether a customer will respond positively to a marketing campaign.

2. OBJECTIVE
------------
- To analyze customer demographic and purchasing behavior data.
- To build and compare Machine Learning classifiers (Logistic Regression, Decision
  Tree, and Random Forest) to predict customer campaign response.
- To provide a clean, single-purpose, modular Python codebase.

3. ALGORITHM (STEP-BY-STEP EXPLANATION)
---------------------------------------
Step 1: Import required libraries for data manipulation, visualization, and machine learning.
Step 2: Load the dataset (marketing_campaign.csv) into Pandas.
Step 3: Clean data by handling missing values via median imputation and date parsing.
Step 4: Perform Feature Engineering (Age, TotalChildren, FamilySize, TotalSpending, TotalPurchases).
Step 5: Perform Exploratory Data Analysis (EDA) and save visual plots.
Step 6: Encode categorical features using Label Encoding.
Step 7: Separate into feature matrix (X) and target variable (y).
Step 8: Split data into training (80%) and testing (20%) sets and scale features.
Step 9: Train Machine Learning models (Logistic Regression, Decision Tree, Random Forest).
Step 10: Evaluate and compare model performance using Accuracy, Precision, Recall, and F1 Score.
Step 11: Predict campaign response for a new sample customer.
Step 12: Display project conclusions and strategic recommendations.

================================================================================
"""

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
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Plot styling configuration
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16,
    'figure.figsize': (10, 6)
})
PRIMARY_COLOR = "#2A4B7C"
ACCENT_COLOR = "#E06666"


# ==============================================================================
# MODULE 1 — DATA COLLECTION AND SYNTHETIC DATA GENERATOR
# ==============================================================================
def generate_synthetic_data(file_path="marketing_campaign.csv"):
    """
    Generates a realistic synthetic dataset mimicking 'marketing_campaign.csv'
    if the original file is missing from the directory.
    """
    print(f"\n[!] Dataset '{file_path}' not found.")
    print("    Generating a realistic synthetic dataset for execution...")
    
    np.random.seed(42)
    n_samples = 600
    
    ids = np.arange(1000, 1000 + n_samples)
    year_birth = np.random.randint(1950, 1998, size=n_samples)
    education = np.random.choice(['Graduation', 'PhD', 'Master', 'Basic', '2n Cycle'], 
                                size=n_samples, p=[0.5, 0.2, 0.15, 0.05, 0.1])
    marital_status = np.random.choice(['Married', 'Together', 'Single', 'Divorced', 'Widow'], 
                                      size=n_samples, p=[0.4, 0.25, 0.2, 0.1, 0.05])
    
    base_income = 30000 + (2026 - year_birth) * 400
    income = np.clip(base_income + np.random.normal(0, 10000, size=n_samples), 10000, 150000)
    income[np.random.choice(n_samples, size=int(n_samples * 0.02), replace=False)] = np.nan
    
    kidhome = np.random.choice([0, 1, 2], size=n_samples, p=[0.6, 0.35, 0.05])
    teenhome = np.random.choice([0, 1, 2], size=n_samples, p=[0.55, 0.4, 0.05])
    recency = np.random.randint(0, 100, size=n_samples)
    
    clean_inc = np.nan_to_num(income, nan=50000)
    mnt_wines = np.clip((clean_inc * 0.008 + np.random.normal(150, 50, n_samples)), 0, 1500).astype(int)
    mnt_fruits = np.clip((clean_inc * 0.0006 + np.random.normal(20, 10, n_samples)), 0, 200).astype(int)
    mnt_meat = np.clip((clean_inc * 0.0035 + np.random.normal(100, 40, n_samples)), 0, 1000).astype(int)
    mnt_fish = np.clip((clean_inc * 0.0008 + np.random.normal(30, 10, n_samples)), 0, 250).astype(int)
    mnt_sweets = np.clip((clean_inc * 0.0007 + np.random.normal(25, 10, n_samples)), 0, 250).astype(int)
    mnt_gold = np.clip((clean_inc * 0.0009 + np.random.normal(40, 15, n_samples)), 0, 250).astype(int)
    
    num_deals = np.random.randint(0, 15, size=n_samples)
    num_web = np.random.randint(0, 15, size=n_samples)
    num_catalog = np.random.randint(0, 15, size=n_samples)
    num_store = np.random.randint(0, 15, size=n_samples)
    num_visits = np.random.randint(0, 11, size=n_samples)
    
    acc1 = np.random.choice([0, 1], size=n_samples, p=[0.93, 0.07])
    acc2 = np.random.choice([0, 1], size=n_samples, p=[0.98, 0.02])
    acc3 = np.random.choice([0, 1], size=n_samples, p=[0.93, 0.07])
    acc4 = np.random.choice([0, 1], size=n_samples, p=[0.92, 0.08])
    acc5 = np.random.choice([0, 1], size=n_samples, p=[0.94, 0.06])
    complain = np.random.choice([0, 1], size=n_samples, p=[0.99, 0.01])
    
    score = (0.00003 * clean_inc + 0.001 * (mnt_wines + mnt_meat) + 1.5 * acc1 - 0.5 * (kidhome + teenhome) - 2.0)
    prob_resp = 1 / (1 + np.exp(-score))
    response = np.array([1 if np.random.rand() < p else 0 for p in prob_resp])
    
    df_synth = pd.DataFrame({
        'ID': ids, 'Year_Birth': year_birth, 'Education': education, 'Marital_Status': marital_status,
        'Income': income, 'Kidhome': kidhome, 'Teenhome': teenhome, 'Dt_Customer': '01-01-2013',
        'Recency': recency, 'MntWines': mnt_wines, 'MntFruits': mnt_fruits, 'MntMeatProducts': mnt_meat,
        'MntFishProducts': mnt_fish, 'MntSweetProducts': mnt_sweets, 'MntGoldProds': mnt_gold,
        'NumDealsPurchases': num_deals, 'NumWebPurchases': num_web, 'NumCatalogPurchases': num_catalog,
        'NumStorePurchases': num_store, 'NumWebVisitsMonth': num_visits, 'AcceptedCmp3': acc3,
        'AcceptedCmp4': acc4, 'AcceptedCmp5': acc5, 'AcceptedCmp1': acc1, 'AcceptedCmp2': acc2,
        'Complain': complain, 'Z_CostContact': 3, 'Z_Revenue': 11, 'Response': response
    })
    df_synth.to_csv(file_path, sep='\t', index=False)
    print(f"[OK] Synthetic dataset generated and saved to '{file_path}'.\n")


def load_data(filepath="marketing_campaign.csv"):
    """Load the customer marketing dataset into a Pandas DataFrame."""
    if not os.path.exists(filepath):
        generate_synthetic_data(filepath)
    try:
        df = pd.read_csv(filepath, sep='\t')
        if len(df.columns) <= 1:
            df = pd.read_csv(filepath, sep=',')
    except Exception as e:
        print(f"Error loading dataset: {e}")
        raise e
    print(f"[+] Loaded Dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


# ==============================================================================
# MODULE 2 — DATA CLEANING & IMPUTATION
# ==============================================================================
def clean_data(df):
    """
    Drop or impute missing values and standardize date data types.
    Median imputation is used for Income to protect against salary outliers.
    """
    df_clean = df.copy()
    if df_clean['Income'].isnull().any():
        median_income = df_clean['Income'].median()
        df_clean['Income'] = df_clean['Income'].fillna(median_income)
        print(f"[OK] Imputed missing 'Income' values with median: ${median_income:.2f}")
    
    df_clean['Dt_Customer'] = pd.to_datetime(df_clean['Dt_Customer'], format='%d-%m-%Y', errors='coerce').ffill()
    print("[OK] Standardized 'Dt_Customer' to datetime format.")
    return df_clean


# ==============================================================================
# MODULE 3 — FEATURE ENGINEERING
# ==============================================================================
def derive_features(df):
    """
    Creates informative aggregate behavioral features:
    Age, TotalChildren, FamilySize, TotalSpending, and TotalPurchases.
    """
    current_year = datetime.datetime.now().year
    df['Age'] = current_year - df['Year_Birth']
    df['TotalChildren'] = df['Kidhome'] + df['Teenhome']
    
    partner_map = {'Married': 1, 'Together': 1, 'Single': 0, 'Divorced': 0, 'Widow': 0}
    partner_count = df['Marital_Status'].map(partner_map).fillna(0).astype(int)
    df['FamilySize'] = 1 + partner_count + df['TotalChildren']
    
    df['TotalSpending'] = (
        df['MntWines'] + df['MntFruits'] + df['MntMeatProducts'] +
        df['MntFishProducts'] + df['MntSweetProducts'] + df['MntGoldProds']
    )
    
    df['TotalPurchases'] = (
        df['NumDealsPurchases'] + df['NumWebPurchases'] +
        df['NumCatalogPurchases'] + df['NumStorePurchases']
    )
    return df


def remove_outliers(df):
    """Drop rows containing unrealistic data anomalies (Age >= 100 or Income >= 150k)."""
    initial_len = len(df)
    df_filtered = df[(df['Age'] < 100) & (df['Income'] < 150000)].copy()
    removed = initial_len - len(df_filtered)
    if removed > 0:
        print(f"[OK] Removed {removed} extreme outlier rows.")
    return df_filtered


# ==============================================================================
# MODULE 4 — EXPLORATORY DATA ANALYSIS (EDA)
# ==============================================================================
def perform_eda(df, output_dir="plots"):
    """Generates and exports publication-grade exploratory plots into a plots/ directory."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # Plot 1: Age Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df['Age'], kde=True, color=PRIMARY_COLOR)
    plt.title('Distribution of Customer Age')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/1_age_distribution.png', dpi=300)
    plt.close()
    
    # Plot 2: Income Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df['Income'], kde=True, color='forestgreen')
    plt.title('Distribution of Customer Income')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/2_income_distribution.png', dpi=300)
    plt.close()

    # Plot 3: Income vs Spending Scatter plot
    plt.figure(figsize=(8, 5))
    sns.scatterplot(x='Income', y='TotalSpending', hue='Response', data=df, 
                    palette={0: PRIMARY_COLOR, 1: ACCENT_COLOR})
    plt.title('Income vs Total Spending by Campaign Response')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/7_income_vs_spending.png', dpi=300)
    plt.close()

    # Plot 4: Correlation Heatmap
    plt.figure(figsize=(10, 8))
    num_cols = ['Age', 'Income', 'TotalChildren', 'FamilySize', 'TotalSpending', 'TotalPurchases', 'Response']
    sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap of Important Numerical Features')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/4_correlation_heatmap.png', dpi=300)
    plt.close()
    
    print(f"[OK] Visualizations saved to '{output_dir}/' directory.")


# ==============================================================================
# MODULE 5 — ENCODING & DATA PREPARATION
# ==============================================================================
def encode_features(df):
    """Convert categorical text features into numerical form using Label Encoding."""
    encoders = {}
    for col in ['Education', 'Marital_Status']:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    return df, encoders


def prepare_data(df):
    """Separate into feature matrix X and target y, dropping non-predictive columns."""
    df_ml = df.copy()
    cols_to_drop = ['ID', 'Dt_Customer', 'Z_CostContact', 'Z_Revenue', 'Response']
    X = df_ml.drop(columns=[c for c in cols_to_drop if c in df_ml.columns])
    y = df_ml['Response']
    return X, y


def split_and_scale_data(X, y):
    """Perform stratified 80-20 train-test split and apply StandardScaler to inputs."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler


# ==============================================================================
# MODULE 6 — MODEL TRAINING AND EVALUATION
# ==============================================================================
def train_models(X_train, y_train, X_train_scaled):
    """Fit Logistic Regression, Decision Tree, and Random Forest models."""
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train_scaled, y_train)

    dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
    dt_model.fit(X_train, y_train)

    rf_model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
    rf_model.fit(X_train, y_train)

    return {
        'Logistic Regression': (lr_model, True),   # (model, requires_scaling)
        'Decision Tree': (dt_model, False),
        'Random Forest': (rf_model, False)
    }


def evaluate_models(trained_models, X_test, y_test, X_test_scaled, feature_names):
    """Evaluate models on test set, select best algorithm on F1 Score, and print metrics."""
    results = []
    model_objects = {}

    print("\n" + "="*50)
    print(" MODEL PERFORMANCE EVALUATION DETAILS ")
    print("="*50)

    for name, (model, requires_scaling) in trained_models.items():
        X_eval = X_test_scaled if requires_scaling else X_test
        y_pred = model.predict(X_eval)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        model_objects[name] = model
        results.append({'Model': name, 'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1 Score': f1})

        print(f"\n>>> Model: {name} <<<")
        print(f"Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1 Score: {f1:.4f}")
        print("Confusion Matrix:")
        print(cm)

    df_results = pd.DataFrame(results)
    best_row = df_results.loc[df_results['F1 Score'].idxmax()]
    best_model_name = best_row['Model']
    print(f"\n[BEST MODEL]: '{best_model_name}' selected with highest F1 Score ({best_row['F1 Score']:.4f}).")

    return model_objects, best_model_name


# ==============================================================================
# MODULE 7 — SINGLE CUSTOMER PREDICTION ENGINE
# ==============================================================================
def predict_sample_customer(model_objects, best_model_name, scaler, encoders, feature_names):
    """Predict marketing campaign acceptance for a single customer profile."""
    sample = {
        'Year_Birth': 1982, 'Education': 'PhD', 'Marital_Status': 'Married',
        'Income': 78000.0, 'Kidhome': 0, 'Teenhome': 1, 'Dt_Customer': '12-08-2013',
        'Recency': 24, 'MntWines': 640, 'MntFruits': 45, 'MntMeatProducts': 320,
        'MntFishProducts': 80, 'MntSweetProducts': 40, 'MntGoldProds': 90,
        'NumDealsPurchases': 1, 'NumWebPurchases': 6, 'NumCatalogPurchases': 5,
        'NumStorePurchases': 8, 'NumWebVisitsMonth': 3, 'AcceptedCmp3': 0,
        'AcceptedCmp4': 1, 'AcceptedCmp5': 0, 'AcceptedCmp1': 1, 'AcceptedCmp2': 0, 'Complain': 0
    }

    cust_df = pd.DataFrame([sample])
    current_year = datetime.datetime.now().year
    cust_df['Age'] = current_year - cust_df['Year_Birth']
    cust_df['TotalChildren'] = cust_df['Kidhome'] + cust_df['Teenhome']
    partner_map = {'Married': 1, 'Together': 1, 'Single': 0, 'Divorced': 0, 'Widow': 0}
    cust_df['FamilySize'] = 1 + partner_map.get(sample['Marital_Status'], 0) + cust_df['TotalChildren']

    cust_df['TotalSpending'] = (sample['MntWines'] + sample['MntFruits'] + sample['MntMeatProducts'] +
                                sample['MntFishProducts'] + sample['MntSweetProducts'] + sample['MntGoldProds'])
    cust_df['TotalPurchases'] = (sample['NumDealsPurchases'] + sample['NumWebPurchases'] +
                                 sample['NumCatalogPurchases'] + sample['NumStorePurchases'])

    for col in ['Education', 'Marital_Status']:
        le = encoders[col]
        cust_df[col] = le.transform([sample[col]])

    cust_X = cust_df[feature_names]
    cust_X_scaled = scaler.transform(cust_X)

    best_model = model_objects[best_model_name]
    if best_model_name == 'Logistic Regression':
        pred = best_model.predict(cust_X_scaled)[0]
        prob = best_model.predict_proba(cust_X_scaled)[0][1]
    else:
        pred = best_model.predict(cust_X)[0]
        prob = best_model.predict_proba(cust_X)[0][1]

    outcome = "WILL RESPOND (Positive)" if pred == 1 else "WILL NOT RESPOND (Negative)"
    print(f"\n[Prediction]: Customer {outcome} with confidence {prob*100:.1f}%.")


# ==============================================================================
# MODULE 8 — STRATEGIC CONCLUSIONS
# ==============================================================================
def display_conclusions(best_model_name):
    """Display final empirical findings and business conclusions."""
    print("\n" + "="*50)
    print(" PROJECT CONCLUSIONS ")
    print("="*50)
    print("1. Demographics (Age, Income, Family Size) are critical segment markers.")
    print("2. Total Spending across Wine and Meat product categories correlates strongly with positive response.")
    print("3. Feature engineering significantly enhances classifier discriminatory power.")
    print(f"4. The '{best_model_name}' algorithm achieved superior classification performance.")
    print("5. Businesses can leverage these predictions to optimize marketing ROI.")


# ==============================================================================
# MAIN / DRIVER CODE
# ==============================================================================
def main():
    """Ties every module together into a single, reproducible pipeline."""
    print("="*70)
    print(" CUSTOMER PERSONALITY ANALYSIS PIPELINE ")
    print("="*70)

    # 1. Load Data
    df_raw = load_data("marketing_campaign.csv")

    # 2. Clean Data
    df_clean = clean_data(df_raw)

    # 3. Feature Engineering
    df_engineered = derive_features(df_clean)
    df_engineered = remove_outliers(df_engineered)

    # 4. Exploratory Data Analysis
    perform_eda(df_engineered, output_dir="plots")

    # 5. Encoding & Data Preparation
    df_encoded, encoders = encode_features(df_engineered)
    X, y = prepare_data(df_encoded)
    feature_names = X.columns.tolist()

    # 6. Train-Test Split and Scaling
    X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler = split_and_scale_data(X, y)

    # 7. Model Training & Evaluation
    trained_models = train_models(X_train, y_train, X_train_scaled)
    model_objects, best_model_name = evaluate_models(
        trained_models, X_test, y_test, X_test_scaled, feature_names
    )

    # 8. Sample Customer Prediction
    predict_sample_customer(model_objects, best_model_name, scaler, encoders, feature_names)

    # 9. Display Conclusions
    display_conclusions(best_model_name)


if __name__ == "__main__":
    main()
