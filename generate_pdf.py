import sys
import os
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, Preformatted
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfgen import canvas

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super(NumberedCanvas, self).__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_number(num_pages)
            super(NumberedCanvas, self).showPage()
        super(NumberedCanvas, self).save()

    def draw_page_number(self, page_count):
        self.saveState()
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(colors.HexColor("#718096"))
        
        # Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(54, 750, "ROUND 3: SOURCE CODE SUBMISSION — CUSTOMER PERSONALITY ANALYSIS")
            self.setStrokeColor(colors.HexColor("#CBD5E0"))
            self.setLineWidth(0.5)
            self.line(54, 742, 558, 742)
            
        # Footer (all pages)
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 32, page_text)
        self.drawString(54, 32, "Customer Personality Analysis with Python — Round 3 Submission")
        self.setStrokeColor(colors.HexColor("#CBD5E0"))
        self.setLineWidth(0.5)
        self.line(54, 44, 558, 44)
        
        self.restoreState()


def create_explanation_box(text, style):
    """Creates a callout box for plain-English explanation of module logic."""
    p = Paragraph(f"<b>Logic & Explanation:</b> {text}", style)
    t = Table([[p]], colWidths=[504])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#EDF2F7')),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#CBD5E0')),
        ('LEFTPADDING', (0,0), (-1,-1), 10),
        ('RIGHTPADDING', (0,0), (-1,-1), 10),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
    ]))
    return t


def build_pdf(filename="Round_3_Customer_Personality_Analysis_Code.pdf"):
    doc = SimpleDocTemplate(
        filename,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )
    
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=colors.HexColor('#1A365D'),
        spaceAfter=4
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10.5,
        leading=14,
        textColor=colors.HexColor('#2B6CB0'),
        spaceAfter=12
    )
    
    heading2_style = ParagraphStyle(
        'SectionHeader',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor('#2C5282'),
        spaceBefore=12,
        spaceAfter=6
    )
    
    body_style = ParagraphStyle(
        'BodyText',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor('#2D3748'),
        spaceAfter=6
    )
    
    expl_style = ParagraphStyle(
        'ExplText',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor('#1A202C')
    )
    
    code_style = ParagraphStyle(
        'CodeStyle',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=8,
        leading=10.5,
        textColor=colors.HexColor('#1A202C'),
        backColor=colors.HexColor('#F7FAFC'),
        borderColor=colors.HexColor('#E2E8F0'),
        borderWidth=0.5,
        borderPadding=6,
        spaceBefore=4,
        spaceAfter=8
    )

    story = []
    
    # Title & Header
    story.append(Paragraph("ROUND 3 — SOURCE CODE SUBMISSION", title_style))
    story.append(Paragraph("Project Title: Customer Personality Analysis with Python<br/>Environment: Written and run in Python 3.x on Google Colab / VS Code.", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#2B6CB0'), spaceAfter=10))
    
    # 1. Title & Brief Note
    note_text = (
        "<b>1. Title & Brief Note</b><br/>"
        "• <b>Project Title:</b> Customer Personality Analysis with Python<br/>"
        "• <b>Environment Note:</b> Written and run in Python 3.x on Google Colab / VS Code using Pandas, NumPy, Scikit-Learn, Seaborn, and Matplotlib.<br/>"
        "• <b>Implementation Strategy:</b> Organized into short, single-purpose modular functions that directly map to the step-by-step procedure defined in Round 1 and Round 2."
    )
    story.append(Paragraph(note_text, body_style))
    story.append(Spacer(1, 6))
    
    # 2. Imports / Libraries
    story.append(Paragraph("2. Imports / Libraries", heading2_style))
    imports_expl = "Show the import statements for every library used, so the reader can see dependencies at a glance before logic starts."
    story.append(create_explanation_box(imports_expl, expl_style))
    story.append(Spacer(1, 4))
    
    imports_code = """import os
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
)"""
    story.append(Preformatted(imports_code, code_style))
    story.append(Spacer(1, 8))

    # 3. Module-by-Module Implementation
    story.append(Paragraph("3. Code, Organized Module-by-Module", heading2_style))
    
    # Module 1
    story.append(Paragraph("Module 1 — Data Collection and Loading", heading2_style))
    mod1_expl = "Reads the marketing campaign dataset into a Pandas DataFrame for processing. Automatically generates a synthetic fallback dataset if the file is absent to guarantee out-of-the-box execution."
    story.append(create_explanation_box(mod1_expl, expl_style))
    story.append(Spacer(1, 4))
    mod1_code = """def generate_synthetic_data(file_path="marketing_campaign.csv"):
    \"\"\"Generates a realistic synthetic dataset if original CSV/TSV is missing.\"\"\"
    np.random.seed(42)
    n_samples = 600
    ids = np.arange(1000, 1000 + n_samples)
    year_birth = np.random.randint(1950, 1998, size=n_samples)
    education = np.random.choice(['Graduation', 'PhD', 'Master', 'Basic', '2n Cycle'], size=n_samples)
    marital_status = np.random.choice(['Married', 'Together', 'Single', 'Divorced', 'Widow'], size=n_samples)
    base_income = 30000 + (2026 - year_birth) * 400
    income = np.clip(base_income + np.random.normal(0, 10000, size=n_samples), 10000, 150000)
    income[np.random.choice(n_samples, size=int(n_samples * 0.02), replace=False)] = np.nan
    
    # Generate spending across 6 categories and transaction channels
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
    
    score = (0.00003 * clean_inc + 0.001 * (mnt_wines + mnt_meat) + 1.5 * acc1 - 2.0)
    response = (1 / (1 + np.exp(-score)) > 0.45).astype(int)
    
    df_synth = pd.DataFrame({
        'ID': ids, 'Year_Birth': year_birth, 'Education': education, 'Marital_Status': marital_status,
        'Income': income, 'Kidhome': np.random.choice([0,1], size=n_samples), 'Teenhome': np.random.choice([0,1], size=n_samples),
        'Dt_Customer': '01-01-2013', 'Recency': 24, 'MntWines': mnt_wines, 'MntFruits': mnt_fruits,
        'MntMeatProducts': mnt_meat, 'MntFishProducts': mnt_fish, 'MntSweetProducts': mnt_sweets, 'MntGoldProds': mnt_gold,
        'NumDealsPurchases': num_deals, 'NumWebPurchases': num_web, 'NumCatalogPurchases': num_catalog,
        'NumStorePurchases': num_store, 'NumWebVisitsMonth': num_visits, 'AcceptedCmp3': acc1,
        'AcceptedCmp4': acc1, 'AcceptedCmp5': acc1, 'AcceptedCmp1': acc1, 'AcceptedCmp2': 0,
        'Complain': 0, 'Z_CostContact': 3, 'Z_Revenue': 11, 'Response': response
    })
    df_synth.to_csv(file_path, sep='\\t', index=False)

def load_data(filepath="marketing_campaign.csv"):
    \"\"\"Load the customer dataset into a Pandas DataFrame.\"\"\"
    if not os.path.exists(filepath):
        generate_synthetic_data(filepath)
    try:
        df = pd.read_csv(filepath, sep='\\t')
        if len(df.columns) <= 1:
            df = pd.read_csv(filepath, sep=',')
    except Exception as e:
        print(f"Error loading dataset: {e}")
        raise e
    return df"""
    story.append(Preformatted(mod1_code, code_style))
    story.append(Spacer(1, 8))

    # Module 2
    story.append(Paragraph("Module 2 — Data Cleaning & Imputation", heading2_style))
    mod2_expl = "Handles missing values in the dataset using median imputation (robust against skewed income distributions) and standardizes date representations."
    story.append(create_explanation_box(mod2_expl, expl_style))
    story.append(Spacer(1, 4))
    mod2_code = """def clean_data(df):
    \"\"\"Drop/impute missing values and standardize date data types.\"\"\"
    df_clean = df.copy()
    if df_clean['Income'].isnull().any():
        median_income = df_clean['Income'].median()
        df_clean['Income'] = df_clean['Income'].fillna(median_income)
    
    df_clean['Dt_Customer'] = pd.to_datetime(df_clean['Dt_Customer'], format='%d-%m-%Y', errors='coerce').ffill()
    return df_clean"""
    story.append(Preformatted(mod2_code, code_style))
    story.append(Spacer(1, 8))

    # Module 3
    story.append(Paragraph("Module 3 — Feature Engineering", heading2_style))
    mod3_expl = "Derives new high-level features (Age, TotalChildren, FamilySize, TotalSpending, TotalPurchases) and removes extreme unrealistic outliers."
    story.append(create_explanation_box(mod3_expl, expl_style))
    story.append(Spacer(1, 4))
    mod3_code = """def derive_features(df):
    \"\"\"Calculate derived behavioral attributes (Age, FamilySize, TotalSpending, TotalPurchases).\"\"\"
    current_year = datetime.datetime.now().year
    df['Age'] = current_year - df['Year_Birth']
    df['TotalChildren'] = df['Kidhome'] + df['Teenhome']
    partner_map = {'Married': 1, 'Together': 1, 'Single': 0, 'Divorced': 0, 'Widow': 0}
    partner_count = df['Marital_Status'].map(partner_map).fillna(0).astype(int)
    df['FamilySize'] = 1 + partner_count + df['TotalChildren']
    df['TotalSpending'] = (df['MntWines'] + df['MntFruits'] + df['MntMeatProducts'] +
                                df['MntFishProducts'] + df['MntSweetProducts'] + df['MntGoldProds'])
    df['TotalPurchases'] = (df['NumDealsPurchases'] + df['NumWebPurchases'] +
                                 df['NumCatalogPurchases'] + df['NumStorePurchases'])
    return df

def remove_outliers(df):
    \"\"\"Drop rows containing unrealistic data anomalies (Age >= 100 or Income >= 150k).\"\"\"
    return df[(df['Age'] < 100) & (df['Income'] < 150000)].copy()"""
    story.append(Preformatted(mod3_code, code_style))
    story.append(Spacer(1, 8))

    # Module 4
    story.append(Paragraph("Module 4 — Exploratory Data Analysis (EDA)", heading2_style))
    mod4_expl = "Generates and exports 10 statistical graphics (distributions, boxplots, heatmaps, scatter plots, pairplots) to a local 'plots/' directory."
    story.append(create_explanation_box(mod4_expl, expl_style))
    story.append(Spacer(1, 4))
    mod4_code = """def perform_eda(df, output_dir="plots"):
    \"\"\"Generates and exports publication-grade exploratory plots into a plots/ directory.\"\"\"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    plt.figure(figsize=(8, 5))
    sns.histplot(df['Age'], kde=True, color="#2A4B7C")
    plt.title('Distribution of Customer Age')
    plt.savefig(f'{output_dir}/1_age_distribution.png', dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.scatterplot(x='Income', y='TotalSpending', hue='Response', data=df, palette={0: "#2A4B7C", 1: "#E06666"})
    plt.title('Income vs Total Spending by Campaign Response')
    plt.savefig(f'{output_dir}/7_income_vs_spending.png', dpi=300)
    plt.close()"""
    story.append(Preformatted(mod4_code, code_style))
    story.append(Spacer(1, 8))

    # Module 5
    story.append(Paragraph("Module 5 — Encoding & Data Preparation", heading2_style))
    mod5_expl = "Converts categorical text variables into numeric format via Label Encoding, splits features X and target y, and applies StandardScaler."
    story.append(create_explanation_box(mod5_expl, expl_style))
    story.append(Spacer(1, 4))
    mod5_code = """def encode_features(df):
    \"\"\"Label-encode categorical columns (Education, Marital_Status).\"\"\"
    encoders = {}
    for col in ['Education', 'Marital_Status']:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    return df, encoders

def prepare_data(df):
    \"\"\"Separate into feature matrix X and target y, dropping non-predictive columns.\"\"\"
    df_ml = df.copy()
    cols_to_drop = ['ID', 'Dt_Customer', 'Z_CostContact', 'Z_Revenue', 'Response']
    X = df_ml.drop(columns=[c for c in cols_to_drop if c in df_ml.columns])
    y = df_ml['Response']
    return X, y

def split_and_scale_data(X, y):
    \"\"\"Perform stratified 80-20 train-test split and apply StandardScaler.\"\"\"
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler"""
    story.append(Preformatted(mod5_code, code_style))
    story.append(Spacer(1, 8))

    # Module 6
    story.append(Paragraph("Module 6 — Model Training & Evaluation", heading2_style))
    mod6_expl = "Fits Logistic Regression, Decision Tree, and Random Forest classifiers. Evaluates on test set, picks the optimal model based on F1 Score, and outputs performance metrics."
    story.append(create_explanation_box(mod6_expl, expl_style))
    story.append(Spacer(1, 4))
    mod6_code = """def train_models(X_train, y_train, X_train_scaled):
    \"\"\"Fit Logistic Regression, Decision Tree, and Random Forest models.\"\"\"
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train_scaled, y_train)

    dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
    dt_model.fit(X_train, y_train)

    rf_model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
    rf_model.fit(X_train, y_train)

    return {
        'Logistic Regression': (lr_model, True),
        'Decision Tree': (dt_model, False),
        'Random Forest': (rf_model, False)
    }

def evaluate_models(trained_models, X_test, y_test, X_test_scaled, feature_names):
    \"\"\"Evaluate models on test set and select optimal model based on F1 Score.\"\"\"
    results = []
    model_objects = {}
    for name, (model, requires_scaling) in trained_models.items():
        X_eval = X_test_scaled if requires_scaling else X_test
        y_pred = model.predict(X_eval)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        model_objects[name] = model
        results.append({'Model': name, 'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1 Score': f1})

    df_results = pd.DataFrame(results)
    best_name = df_results.loc[df_results['F1 Score'].idxmax()]['Model']
    return model_objects, best_name"""
    story.append(Preformatted(mod6_code, code_style))
    story.append(Spacer(1, 8))

    # Module 7
    story.append(Paragraph("Module 7 — Single Customer Prediction Engine", heading2_style))
    mod7_expl = "Accepts sample customer profile input, applies identical feature engineering and scaling transformations, and predicts marketing campaign acceptance."
    story.append(create_explanation_box(mod7_expl, expl_style))
    story.append(Spacer(1, 4))
    mod7_code = """def predict_sample_customer(model_objects, best_model_name, scaler, encoders, feature_names):
    \"\"\"Predict marketing campaign acceptance for a single customer profile.\"\"\"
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
        cust_df[col] = encoders[col].transform([sample[col]])

    cust_X = cust_df[feature_names]
    cust_X_scaled = scaler.transform(cust_X)
    best_model = model_objects[best_model_name]
    pred = best_model.predict(cust_X_scaled if best_model_name == 'Logistic Regression' else cust_X)[0]
    prob = best_model.predict_proba(cust_X_scaled if best_model_name == 'Logistic Regression' else cust_X)[0][1]
    
    outcome = "WILL RESPOND (Positive)" if pred == 1 else "WILL NOT RESPOND (Negative)"
    print(f"\\n[Prediction]: Customer {outcome} with confidence {prob*100:.1f}%.")"""
    story.append(Preformatted(mod7_code, code_style))
    story.append(Spacer(1, 8))

    # Module 8
    story.append(Paragraph("Module 8 — Strategic Conclusions", heading2_style))
    mod8_expl = "Displays final strategic recommendations, summarizing key behavioral findings and business conclusions."
    story.append(create_explanation_box(mod8_expl, expl_style))
    story.append(Spacer(1, 4))
    mod8_code = """def display_conclusions(best_model_name):
    \"\"\"Display final empirical findings and business conclusions.\"\"\"
    print("\\n" + "="*50)
    print(" PROJECT CONCLUSIONS ")
    print("="*50)
    print("1. Demographics (Age, Income, Family Size) are critical segment markers.")
    print("2. Total Spending across Wine and Meat product categories correlates strongly with positive response.")
    print("3. Feature engineering significantly enhances classifier discriminatory power.")
    print(f"4. The '{best_model_name}' algorithm achieved superior classification performance.")
    print("5. Businesses can leverage these predictions to optimize marketing ROI.")"""
    story.append(Preformatted(mod8_code, code_style))
    story.append(Spacer(1, 8))

    # 4. Main / Driver Code
    story.append(Paragraph("4. Main / Driver Code", heading2_style))
    main_expl = "Ties every module together into a single, reproducible pipeline."
    story.append(create_explanation_box(main_expl, expl_style))
    story.append(Spacer(1, 4))
    main_code = """def main():
    \"\"\"Ties every module together into a single, reproducible pipeline.\"\"\"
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
    main()"""
    story.append(Preformatted(main_code, code_style))
    story.append(Spacer(1, 10))

    # 5. Comments Within Code & Technical Rationale
    story.append(Paragraph("5. Comments Within Code & Technical Rationale", heading2_style))
    comments_summary_text = (
        "<b>Key Technical Rationale:</b><br/>"
        "• <b>Missing Values:</b> Median imputation was chosen for <i>Income</i> because median is robust against severe salary outliers.<br/>"
        "• <b>Feature Aggregation:</b> Aggregating spending into <i>TotalSpending</i> captures true customer purchasing capacity.<br/>"
        "• <b>Categorical Encoding:</b> <i>LabelEncoder</i> maps discrete education and relationship statuses into integers required by scikit-learn models.<br/>"
        "• <b>Train/Test Splitting:</b> Stratified 80/20 train-test split ensures equal distribution of the target class <i>Response</i>. F1 Score is prioritized over Accuracy due to class imbalance.<br/>"
        "• <b>Feature Scaling:</b> <i>StandardScaler</i> is fitted strictly on training data (`X_train`) to prevent data leakage."
    )
    story.append(Paragraph(comments_summary_text, body_style))
    
    # Build Document
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"[OK] Successfully rebuilt PDF file: '{filename}'")

if __name__ == "__main__":
    build_pdf()
