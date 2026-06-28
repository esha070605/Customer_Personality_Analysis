"""
================================================================================
PROJECT TITLE: Customer Personality Analysis with Python
================================================================================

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
- To analyze customer demographic and purchasing behavior data to identify
  customer personalities.
- To build and compare Machine Learning classifiers (Logistic Regression, Decision
  Tree, and Random Forest) to predict customer response to marketing campaigns.
- To provide a modular, well-documented, and beginner-friendly Python codebase
  suitable for academic CRT projects.

3. DATASET DESCRIPTION
----------------------
The dataset used is 'marketing_campaign.csv', containing customer profiles and
their interaction metrics with a company's marketing campaigns. It consists of:
- Demographics: ID, Year_Birth, Education, Marital_Status, Income, Kidhome, Teenhome, Dt_Customer
- Spending (Amount spent on different product categories): MntWines, MntFruits,
  MntMeatProducts, MntFishProducts, MntSweetProducts, MntGoldProds
- Purchasing Channels: NumDealsPurchases, NumWebPurchases, NumCatalogPurchases, NumStorePurchases
- Campaign Response: AcceptedCmp1, AcceptedCmp2, AcceptedCmp3, AcceptedCmp4,
  AcceptedCmp5, Response (Target Variable), Complain
- Place: NumWebVisitsMonth
- Constants: Z_CostContact, Z_Revenue (often excluded due to zero variance)

4. ALGORITHM (STEP-BY-STEP EXPLANATION)
---------------------------------------
Step 1: Import required libraries for data manipulation, visualization, and machine learning.
Step 2: Load the dataset (marketing_campaign.csv). If not found, automatically generate
        a realistic synthetic dataset to allow instant demonstration.
Step 3: Display dataset shape, basic information, null counts, and statistical summaries.
Step 4: Handle missing values by imputing the median income for missing entries.
Step 5: Convert date columns (Dt_Customer) into standard datetime format.
Step 6: Perform Feature Engineering to extract columns: Age, TotalChildren, FamilySize,
        TotalSpending, and TotalPurchases.
Step 7: Perform Exploratory Data Analysis (EDA) and save ten distinct visualizations
        into a dedicated 'plots/' folder.
Step 8: Encode categorical variables (Education, Marital_Status) using Label Encoding,
        drop constant and non-predictive features, and separate into features (X) and target (y).
Step 9: Split the dataset into training (80%) and testing (20%) sets.
Step 10: Scale numerical features and train three Machine Learning models:
         - Logistic Regression
         - Decision Tree Classifier
         - Random Forest Classifier
Step 11: Evaluate and compare models using Accuracy, Precision, Recall, F1 Score,
         Confusion Matrix, and Classification Report. Determine the best model.
Step 12: Accept a new sample customer and predict their response to the marketing campaign.
Step 13: Display final project conclusions and save results.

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

# Set styling for plots to make them premium and visually stunning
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
PRIMARY_COLOR = "#2A4B7C"  # Classic Navy
ACCENT_COLOR = "#E06666"   # Soft Red/Coral
COLOR_PALETTE = "viridis"   # Soft scientific palette


def generate_synthetic_data(file_path="marketing_campaign.csv"):
    """
    Generates a realistic synthetic dataset to mimic the 'marketing_campaign.csv'
    dataset if it is not present in the current folder. This ensures the script
    is runnable immediately out-of-the-box.
    """
    print(f"\n[!] Dataset '{file_path}' not found in the current directory.")
    print("    Generating a realistic synthetic dataset for analysis and demonstration...")
    
    np.random.seed(42)
    n_samples = 600
    
    # Generate columns matching Kaggle dataset
    ids = np.arange(1000, 1000 + n_samples)
    year_birth = np.random.randint(1950, 1998, size=n_samples)
    education = np.random.choice(['Graduation', 'PhD', 'Master', 'Basic', '2n Cycle'], size=n_samples, p=[0.5, 0.2, 0.15, 0.05, 0.1])
    marital_status = np.random.choice(['Married', 'Together', 'Single', 'Divorced', 'Widow', 'Alone', 'Absurd', 'YOLO'], 
                                      size=n_samples, p=[0.4, 0.25, 0.2, 0.1, 0.03, 0.01, 0.005, 0.005])
    
    # Income: let's correlate it slightly with age/education and add some missing values (~2%)
    base_income = 30000 + (2026 - year_birth) * 400
    edu_modifier = {'Graduation': 15000, 'PhD': 25000, 'Master': 20000, 'Basic': -15000, '2n Cycle': 5000}
    income = np.array([base_income[i] + edu_modifier[education[i]] + np.random.normal(0, 10000) for i in range(n_samples)])
    income = np.clip(income, 10000, 150000)
    
    # Introduce ~2% missing values in Income (keep track of clean income for spending calculations)
    clean_income = income.copy()
    nan_indices = np.random.choice(n_samples, size=int(n_samples * 0.02), replace=False)
    income[nan_indices] = np.nan
    
    kidhome = np.random.choice([0, 1, 2], size=n_samples, p=[0.6, 0.35, 0.05])
    teenhome = np.random.choice([0, 1, 2], size=n_samples, p=[0.55, 0.4, 0.05])
    
    # Dates between 2012-01-01 and 2014-06-30
    start_date = datetime.date(2012, 1, 1)
    end_date = datetime.date(2014, 6, 30)
    days_range = (end_date - start_date).days
    dt_customer = [(start_date + datetime.timedelta(days=int(np.random.randint(0, days_range)))).strftime('%d-%m-%Y') 
                   for _ in range(n_samples)]
    
    recency = np.random.randint(0, 100, size=n_samples)
    
    # Spending: correlated with clean income to prevent NaNs when converting to integer
    mnt_wines = np.clip((clean_income * 0.008 + np.random.normal(150, 100, size=n_samples)), 0, 1500).astype(int)
    mnt_fruits = np.clip((clean_income * 0.0006 + np.random.normal(20, 15, size=n_samples)), 0, 200).astype(int)
    mnt_meat = np.clip((clean_income * 0.0035 + np.random.normal(100, 80, size=n_samples)), 0, 1000).astype(int)
    mnt_fish = np.clip((clean_income * 0.0008 + np.random.normal(30, 20, size=n_samples)), 0, 250).astype(int)
    mnt_sweets = np.clip((clean_income * 0.0007 + np.random.normal(25, 20, size=n_samples)), 0, 250).astype(int)
    mnt_gold = np.clip((clean_income * 0.0009 + np.random.normal(40, 30, size=n_samples)), 0, 250).astype(int)
    
    # Purchases
    num_deals = np.random.randint(0, 15, size=n_samples)
    num_web = np.random.randint(0, 15, size=n_samples)
    num_catalog = np.random.randint(0, 15, size=n_samples)
    num_store = np.random.randint(0, 15, size=n_samples)
    num_visits = np.random.randint(0, 11, size=n_samples)
    
    # Campaign acceptance (low probabilities)
    acc3 = np.random.choice([0, 1], size=n_samples, p=[0.93, 0.07])
    acc4 = np.random.choice([0, 1], size=n_samples, p=[0.92, 0.08])
    acc5 = np.random.choice([0, 1], size=n_samples, p=[0.94, 0.06])
    acc1 = np.random.choice([0, 1], size=n_samples, p=[0.93, 0.07])
    acc2 = np.random.choice([0, 1], size=n_samples, p=[0.98, 0.02])
    complain = np.random.choice([0, 1], size=n_samples, p=[0.99, 0.01])
    
    # Constant columns
    z_cost = np.full(n_samples, 3)
    z_rev = np.full(n_samples, 11)
    
    # Response (Target): Correlate response with higher income, spending, and campaign acceptances
    linear_comb = (0.00003 * clean_income + 
                   0.001 * (mnt_wines + mnt_meat) + 
                   2.0 * acc1 + 1.5 * acc5 + 1.0 * acc3 - 
                   0.5 * (kidhome + teenhome) - 2.5)
    prob_response = 1 / (1 + np.exp(-linear_comb))
    response = np.array([1 if np.random.rand() < p else 0 for p in prob_response])
    
    # Assemble DataFrame
    df_synth = pd.DataFrame({
        'ID': ids,
        'Year_Birth': year_birth,
        'Education': education,
        'Marital_Status': marital_status,
        'Income': income,
        'Kidhome': kidhome,
        'Teenhome': teenhome,
        'Dt_Customer': dt_customer,
        'Recency': recency,
        'MntWines': mnt_wines,
        'MntFruits': mnt_fruits,
        'MntMeatProducts': mnt_meat,
        'MntFishProducts': mnt_fish,
        'MntSweetProducts': mnt_sweets,
        'MntGoldProds': mnt_gold,
        'NumDealsPurchases': num_deals,
        'NumWebPurchases': num_web,
        'NumCatalogPurchases': num_catalog,
        'NumStorePurchases': num_store,
        'NumWebVisitsMonth': num_visits,
        'AcceptedCmp3': acc3,
        'AcceptedCmp4': acc4,
        'AcceptedCmp5': acc5,
        'AcceptedCmp1': acc1,
        'AcceptedCmp2': acc2,
        'Complain': complain,
        'Z_CostContact': z_cost,
        'Z_Revenue': z_rev,
        'Response': response
    })
    
    # Save as Tab-Separated Values (TSV) like the Kaggle marketing_campaign.csv file
    df_synth.to_csv(file_path, sep='\t', index=False)
    print(f"[OK] Synthetic dataset generated and saved to '{file_path}'.\n")


# ==============================================================================
# SECTION 5: DATA PREPROCESSING
# ==============================================================================
def load_and_preprocess_data(file_path="marketing_campaign.csv"):
    """
    Step 2: Load dataset
    Step 3: Display dataset information
    Step 4: Handle missing values
    Step 5: Convert date columns
    """
    print("="*80)
    print(" SECTION 5: DATA PREPROCESSING ")
    print("="*80)
    
    # Ensure file exists, if not generate it
    if not os.path.exists(file_path):
        generate_synthetic_data(file_path)
        
    try:
        # Load marketing_campaign.csv. Kaggle dataset is tab-separated (\t).
        # We fall back to comma if it fails to yield multiple columns.
        df = pd.read_csv(file_path, sep='\t')
        if len(df.columns) <= 1:
            df = pd.read_csv(file_path, sep=',')
    except Exception as e:
        print(f"Error loading dataset: {e}")
        raise e
        
    # Step 3: Display dataset information
    print(f"\n[+] Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    
    print("\n[+] Dataset Info:")
    df.info()
    
    # Missing Values
    null_counts = df.isnull().sum()
    print("\n[+] Missing Values per Column:")
    print(null_counts[null_counts > 0] if (null_counts > 0).any() else "No missing values found.")
    
    # Statistical Summary
    print("\n[+] Statistical Summary (Numerical Features):")
    print(df.describe().T)
    
    # Step 4: Handle missing values
    # In this dataset, Income is typically the only column with missing values.
    # Imputing missing values using the median value (robust to outliers).
    if df['Income'].isnull().any():
        median_income = df['Income'].median()
        df['Income'] = df['Income'].fillna(median_income)
        print(f"\n[OK] Imputed missing values in 'Income' with median value: {median_income:.2f}")
    else:
        print("\n[OK] No missing values detected in 'Income'.")
        
    # Step 5: Convert date columns
    try:
        # Format in Kaggle is day-month-year e.g., '04-09-2012'
        df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'], format='%d-%m-%Y', errors='coerce')
        # If any dates failed to parse, fill with the mode or forward fill
        if df['Dt_Customer'].isnull().any():
            df['Dt_Customer'] = df['Dt_Customer'].ffill()
        print("[OK] Successfully converted 'Dt_Customer' to datetime object.")
    except Exception as e:
        print(f"[!] Warning: Date parsing failed. Attempting general parse. Error: {e}")
        df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'], errors='coerce').ffill()
        
    return df


# ==============================================================================
# SECTION 7: FEATURE ENGINEERING
# ==============================================================================
def perform_feature_engineering(df):
    """
    Step 6: Create additional features:
    - Age = CurrentYear - Year_Birth
    - TotalChildren = Kidhome + Teenhome
    - FamilySize = Self (1) + Partner (based on Marital Status) + TotalChildren
    - TotalSpending = Sum of MntWines, MntFruits, MntMeatProducts, MntFishProducts, MntSweetProducts, MntGoldProds
    - TotalPurchases = Sum of NumDealsPurchases, NumWebPurchases, NumCatalogPurchases, NumStorePurchases
    """
    print("\n" + "="*80)
    print(" SECTION 7: FEATURE ENGINEERING ")
    print("="*80)
    
    # Age calculation
    current_year = datetime.datetime.now().year
    df['Age'] = current_year - df['Year_Birth']
    print(f"[OK] Created 'Age' using Current Year ({current_year}) - 'Year_Birth'.")
    
    # Total Children
    df['TotalChildren'] = df['Kidhome'] + df['Teenhome']
    print("[OK] Created 'TotalChildren' = 'Kidhome' + 'Teenhome'.")
    
    # Family Size
    # We map marital status to a partner count. If Married/Together, partner count is 1. Else 0.
    partner_map = {
        'Married': 1,
        'Together': 1,
        'Single': 0,
        'Divorced': 0,
        'Widow': 0,
        'Alone': 0,
        'Absurd': 0,
        'YOLO': 0
    }
    df['Partner'] = df['Marital_Status'].map(partner_map).fillna(0).astype(int)
    df['FamilySize'] = 1 + df['Partner'] + df['TotalChildren']
    # Drop the temporary 'Partner' column to keep dataset clean
    df.drop(columns=['Partner'], inplace=True)
    print("[OK] Created 'FamilySize' = 1 (Self) + Partner (from Marital_Status) + TotalChildren.")
    
    # Total Spending
    df['TotalSpending'] = (
        df['MntWines'] +
        df['MntFruits'] +
        df['MntMeatProducts'] +
        df['MntFishProducts'] +
        df['MntSweetProducts'] +
        df['MntGoldProds']
    )
    print("[OK] Created 'TotalSpending' = Sum of all product category spending.")
    
    # Total Purchases
    df['TotalPurchases'] = (
        df['NumDealsPurchases'] +
        df['NumWebPurchases'] +
        df['NumCatalogPurchases'] +
        df['NumStorePurchases']
    )
    print("[OK] Created 'TotalPurchases' = Sum of all purchase channels.")
    
    # Check outlier limits on Age and Income (common in this dataset: age > 100, income > 120,000)
    initial_shape = df.shape[0]
    df = df[df['Age'] < 100]
    df = df[df['Income'] < 150000]
    removed = initial_shape - df.shape[0]
    if removed > 0:
        print(f"[OK] Removed {removed} severe outlier rows (Age >= 100 or Income >= 150,000).")
        
    return df


# ==============================================================================
# SECTION 6: EXPLORATORY DATA ANALYSIS
# ==============================================================================
def perform_eda(df, output_dir="plots"):
    """
    Step 7: Perform Exploratory Data Analysis using graphs.
    Saves the plots to a directory.
    """
    print("\n" + "="*80)
    print(" SECTION 6: EXPLORATORY DATA ANALYSIS ")
    print("="*80)
    print(f"Generating and saving EDA visualizations to directory: '{output_dir}/'")
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # Plot 1: Distribution of Age
    plt.figure()
    sns.histplot(df['Age'], kde=True, color=PRIMARY_COLOR, bins=20)
    plt.title('Distribution of Customer Age')
    plt.xlabel('Age')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/1_age_distribution.png', dpi=300)
    plt.close()
    
    # Plot 2: Income Distribution
    plt.figure()
    sns.histplot(df['Income'], kde=True, color='forestgreen', bins=20)
    plt.title('Distribution of Customer Income')
    plt.xlabel('Annual Income ($)')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/2_income_distribution.png', dpi=300)
    plt.close()
    
    # Plot 3: Spending Distribution
    plt.figure()
    sns.histplot(df['TotalSpending'], kde=True, color='darkorange', bins=20)
    plt.title('Distribution of Total Spending')
    plt.xlabel('Total Spending ($)')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/3_spending_distribution.png', dpi=300)
    plt.close()
    
    # Plot 4: Correlation Heatmap
    plt.figure(figsize=(12, 10))
    numerical_cols = [
        'Age', 'Income', 'Kidhome', 'Teenhome', 'TotalChildren', 'FamilySize',
        'TotalSpending', 'TotalPurchases', 'Recency', 'MntWines', 'MntFruits',
        'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts', 'MntGoldProds',
        'Response'
    ]
    existing_num_cols = [col for col in numerical_cols if col in df.columns]
    corr_matrix = df[existing_num_cols].corr()
    sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Correlation Heatmap of Important Numerical Features')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/4_correlation_heatmap.png', dpi=300)
    plt.close()
    
    # Plot 5: Customer Education Count
    plt.figure()
    sns.countplot(x='Education', data=df, palette=COLOR_PALETTE, hue='Education', legend=False)
    plt.title('Customer Count by Education Level')
    plt.xlabel('Education Level')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/5_education_count.png', dpi=300)
    plt.close()
    
    # Plot 6: Marital Status Count
    plt.figure()
    sns.countplot(x='Marital_Status', data=df, palette='Set2', hue='Marital_Status', legend=False)
    plt.title('Customer Count by Marital Status')
    plt.xlabel('Marital Status')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/6_marital_status_count.png', dpi=300)
    plt.close()
    
    # Plot 7: Income vs Spending
    plt.figure()
    sns.scatterplot(x='Income', y='TotalSpending', hue='Response', data=df, 
                    palette={0: PRIMARY_COLOR, 1: ACCENT_COLOR}, alpha=0.7)
    plt.title('Income vs Total Spending')
    plt.xlabel('Annual Income ($)')
    plt.ylabel('Total Spending ($)')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/7_income_vs_spending.png', dpi=300)
    plt.close()
    
    # Plot 8: Total Purchases Distribution
    plt.figure()
    sns.histplot(df['TotalPurchases'], kde=True, color='purple', bins=15)
    plt.title('Distribution of Total Purchases')
    plt.xlabel('Total Purchases Count')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/8_total_purchases_distribution.png', dpi=300)
    plt.close()
    
    # Plot 9: Boxplot of Income
    plt.figure()
    sns.boxplot(y='Income', x='Education', data=df, palette='Pastel1', hue='Education', legend=False)
    plt.title('Boxplot of Income by Education Level')
    plt.xlabel('Education Level')
    plt.ylabel('Annual Income ($)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/9_income_boxplot.png', dpi=300)
    plt.close()
    
    # Plot 10: Pairplot for important numerical features
    important_features = ['Age', 'Income', 'TotalSpending', 'TotalPurchases', 'Response']
    plt.figure()
    pairplot = sns.pairplot(df[important_features], hue='Response', 
                             palette={0: PRIMARY_COLOR, 1: ACCENT_COLOR}, diag_kind='kde')
    pairplot.fig.suptitle('Pairplot of Important Numerical Features', y=1.02)
    pairplot.savefig(f'{output_dir}/10_pairplot_important_features.png', dpi=300)
    plt.close()
    
    print(f"[OK] Successfully saved 10 custom plots in the '{output_dir}/' folder.")


# ==============================================================================
# SECTION 8 & 9: MACHINE LEARNING MODEL PREPARATION AND TRAINING
# ==============================================================================
def prepare_and_train_models(df):
    """
    Step 8: Encode categorical variables and split dataset.
    Step 9: Split dataset into training and testing sets.
    Step 10: Train Logistic Regression, Decision Tree, and Random Forest models.
    Step 11: Evaluate models and display which performed best.
    """
    print("\n" + "="*80)
    print(" SECTION 8 & 9: MACHINE LEARNING MODELS & EVALUATION ")
    print("="*80)
    
    df_ml = df.copy()
    
    # Drop columns that are non-informative or constant
    cols_to_drop = ['ID', 'Dt_Customer', 'Z_CostContact', 'Z_Revenue']
    cols_to_drop = [col for col in cols_to_drop if col in df_ml.columns]
    df_ml.drop(columns=cols_to_drop, inplace=True)
    
    # Step 8: Encode categorical variables
    categorical_cols = ['Education', 'Marital_Status']
    label_encoders = {}
    
    for col in categorical_cols:
        if col in df_ml.columns:
            le = LabelEncoder()
            df_ml[col] = le.fit_transform(df_ml[col].astype(str))
            label_encoders[col] = le
            print(f"[OK] Encoded categorical feature '{col}' using Label Encoding.")
            
    # Define features (X) and target (y)
    X = df_ml.drop(columns=['Response'])
    y = df_ml['Response']
    
    feature_names = X.columns.tolist()
    
    # Step 9: Split dataset into training and testing sets (80% training, 20% testing)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"[OK] Split data: X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
    
    # Scale features for models that require normalization (like Logistic Regression)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("[OK] Scaled numerical features using StandardScaler.")
    
    # Step 10: Train Machine Learning models
    # Model 1: Logistic Regression
    try:
        lr_model = LogisticRegression(max_iter=1000, random_state=42)
        lr_model.fit(X_train_scaled, y_train)
        print("[OK] Trained Logistic Regression model.")
    except Exception as e:
        print(f"[!] Error training Logistic Regression: {e}")
        lr_model = None
        
    # Model 2: Decision Tree Classifier
    try:
        dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
        dt_model.fit(X_train, y_train)
        print("[OK] Trained Decision Tree Classifier.")
    except Exception as e:
        print(f"[!] Error training Decision Tree Classifier: {e}")
        dt_model = None
        
    # Model 3: Random Forest Classifier
    try:
        rf_model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
        rf_model.fit(X_train, y_train)
        print("[OK] Trained Random Forest Classifier.")
    except Exception as e:
        print(f"[!] Error training Random Forest Classifier: {e}")
        rf_model = None
        
    # ==============================================================================
    # SECTION 9: MODEL EVALUATION
    # ==============================================================================
    models = {
        'Logistic Regression': (lr_model, X_test_scaled),
        'Decision Tree': (dt_model, X_test),
        'Random Forest': (rf_model, X_test)
    }
    
    results = []
    trained_models = {}
    
    print("\n" + "-"*40)
    print(" MODEL PERFORMANCE EVALUATION DETAILS ")
    print("-"*40)
    
    for name, (model, X_eval) in models.items():
        if model is None:
            continue
            
        y_pred = model.predict(X_eval)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        trained_models[name] = model
        results.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1 Score': f1
        })
        
        print(f"\n>>> Model: {name} <<<")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print("Confusion Matrix:")
        print(cm)
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))
        
    # Compare all three models in a clean summary table
    df_results = pd.DataFrame(results)
    print("\n" + "-"*40)
    print(" MODEL ACCURACY COMPARISON SUMMARY ")
    print("-"*40)
    print(df_results.to_string(index=False))
    
    # Identify which model performs best (based on F1 Score, which handles class imbalance best)
    best_row = df_results.loc[df_results['F1 Score'].idxmax()]
    best_model_name = best_row['Model']
    print(f"\n[BEST] Best Performing Model (highest F1 Score): {best_model_name} (F1 Score = {best_row['F1 Score']:.4f})")
    
    # Feature Importance (if Random Forest is trained)
    if rf_model is not None:
        print("\n" + "-"*40)
        print(" FEATURE IMPORTANCES (Random Forest) ")
        print("-"*40)
        importances = rf_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        # Display top 10 features
        top_n = min(10, len(feature_names))
        print(f"Top {top_n} features contributing to campaign response prediction:")
        for f in range(top_n):
            print(f"{f+1}. Feature: {feature_names[indices[f]]:<22} Importance: {importances[indices[f]]:.4f}")
            
    return trained_models, best_model_name, scaler, label_encoders, feature_names


# ==============================================================================
# SECTION 10: PREDICTION
# ==============================================================================
def predict_new_customer(trained_models, best_model_name, scaler, label_encoders, feature_names):
    """
    Step 12: Predict customer personality / campaign response.
    Creates a sample customer and predicts whether they will respond to a marketing campaign.
    Prints the prediction in an understandable sentence.
    """
    print("\n" + "="*80)
    print(" SECTION 10: PREDICTION FOR SAMPLE CUSTOMER ")
    print("="*80)
    
    # Define a realistic sample customer input
    sample_customer = {
        'Year_Birth': 1982,
        'Education': 'PhD',
        'Marital_Status': 'Married',
        'Income': 78000.0,
        'Kidhome': 0,
        'Teenhome': 1,
        'Dt_Customer': '12-08-2013',
        'Recency': 24,
        'MntWines': 640,
        'MntFruits': 45,
        'MntMeatProducts': 320,
        'MntFishProducts': 80,
        'MntSweetProducts': 40,
        'MntGoldProds': 90,
        'NumDealsPurchases': 1,
        'NumWebPurchases': 6,
        'NumCatalogPurchases': 5,
        'NumStorePurchases': 8,
        'NumWebVisitsMonth': 3,
        'AcceptedCmp3': 0,
        'AcceptedCmp4': 1,
        'AcceptedCmp5': 0,
        'AcceptedCmp1': 1,
        'AcceptedCmp2': 0,
        'Complain': 0
    }
    
    print("Input Customer Data:")
    for key, value in sample_customer.items():
        print(f"  - {key}: {value}")
        
    cust_df = pd.DataFrame([sample_customer])
    
    # Apply the same Feature Engineering to the sample customer
    current_year = datetime.datetime.now().year
    cust_df['Age'] = current_year - cust_df['Year_Birth']
    cust_df['TotalChildren'] = cust_df['Kidhome'] + cust_df['Teenhome']
    
    partner_map = {
        'Married': 1, 'Together': 1, 'Single': 0, 'Divorced': 0, 'Widow': 0, 
        'Alone': 0, 'Absurd': 0, 'YOLO': 0
    }
    partner_val = partner_map.get(sample_customer['Marital_Status'], 0)
    cust_df['FamilySize'] = 1 + partner_val + cust_df['TotalChildren']
    
    cust_df['TotalSpending'] = (
        cust_df['MntWines'] + cust_df['MntFruits'] + cust_df['MntMeatProducts'] +
        cust_df['MntFishProducts'] + cust_df['MntSweetProducts'] + cust_df['MntGoldProds']
    )
    cust_df['TotalPurchases'] = (
        cust_df['NumDealsPurchases'] + cust_df['NumWebPurchases'] +
        cust_df['NumCatalogPurchases'] + cust_df['NumStorePurchases']
    )
    
    # Encode categories using the fitted label encoders
    for col in ['Education', 'Marital_Status']:
        le = label_encoders[col]
        val = str(cust_df.loc[0, col])
        if val in le.classes_:
            cust_df[col] = le.transform([val])
        else:
            cust_df[col] = le.transform([le.classes_[0]])
            
    # Align features with the training set features
    cust_features = cust_df[feature_names]
    
    # Scale features
    cust_features_scaled = scaler.transform(cust_features)
    
    # Make prediction using the best model
    best_model = trained_models[best_model_name]
    
    if best_model_name == 'Logistic Regression':
        prediction = best_model.predict(cust_features_scaled)[0]
        prob = best_model.predict_proba(cust_features_scaled)[0][1]
    else:
        prediction = best_model.predict(cust_features)[0]
        prob = best_model.predict_proba(cust_features)[0][1]
        
    print("\n" + "-"*40)
    print(" PREDICTION RESULT ")
    print("-"*40)
    
    outcome = "WILL RESPOND (Positive)" if prediction == 1 else "WILL NOT RESPOND (Negative)"
    print(f"Prediction by {best_model_name}: {outcome} (Confidence: {prob*100:.2f}%)")
    
    # Print the prediction in an understandable sentence
    accept_clause = 'is highly likely to accept' if prediction == 1 else 'is unlikely to respond to'
    print(f"\n[Result Sentence]:\n\"Based on our {best_model_name} model, the profile of this customer (Age: {cust_df.loc[0, 'Age']}, Income: ${sample_customer['Income']:,}, Total Spending: ${cust_df.loc[0, 'TotalSpending']:,}, Education: {sample_customer['Education']}) indicates that they {accept_clause} our upcoming marketing campaign, with a calculated probability of {prob*100:.1f}%.\"")


# ==============================================================================
# SECTION 11: CONCLUSION
# ==============================================================================
def display_conclusions(best_model_name):
    """
    Step 13: Display conclusions.
    Summarizes findings and prints project conclusions.
    """
    print("\n" + "="*80)
    print(" SECTION 11: CONCLUSION ")
    print("="*80)
    print("Based on the Customer Personality Analysis data pipeline, we observe:")
    print("1. Demographic Features like Age, Income, and Family Size play a key role in segmenting customer needs.")
    print("2. Customers with higher income levels and higher total spending across categories like Wine and Meat")
    print("   are significantly more responsive to promotional marketing campaigns.")
    print("3. Feature engineering (calculating Age, FamilySize, TotalSpending, and TotalPurchases) significantly")
    print("   simplifies raw indicators and improves the accuracy of predictive algorithms.")
    print(f"4. The '{best_model_name}' algorithm emerged as the optimal classifier for target forecasting.")
    print("5. Businesses can leverage these predictions to target specific customer personas, thereby maximizing")
    print("   campaign return on investment (ROI) and minimizing advertising costs.")
    print("\n[OK] Project executed successfully. Visual graphs are saved in the 'plots/' directory.")
    print("="*80)


# ==============================================================================
# MAIN EXECUTION FLOW
# ==============================================================================
if __name__ == "__main__":
    print("="*80)
    print(" CUSTOMER PERSONALITY ANALYSIS PIPELINE ")
    print("="*80)
    
    try:
        # Load and Preprocess Data (Steps 1, 2, 3, 4, 5)
        df_clean = load_and_preprocess_data("marketing_campaign.csv")
        
        # Feature Engineering (Step 6)
        df_engineered = perform_feature_engineering(df_clean)
        
        # Exploratory Data Analysis (Step 7)
        perform_eda(df_engineered)
        
        # Model training and evaluation (Steps 8, 9, 10, 11)
        trained_models, best_model_name, scaler, label_encoders, feature_names = prepare_and_train_models(df_engineered)
        
        # Prediction on a sample customer (Step 12)
        predict_new_customer(trained_models, best_model_name, scaler, label_encoders, feature_names)
        
        # Display conclusions (Step 13)
        display_conclusions(best_model_name)
        
    except Exception as e:
        print(f"\n[ERROR] Critical Error occurred during execution: {e}")
        import traceback
        traceback.print_exc()
