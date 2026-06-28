import os
import datetime
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ==============================================================================
# PAGE CONFIGURATION & THEME STYLING
# ==============================================================================
st.set_page_config(
    page_title="Customer Personality & Response Analyzer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a premium dark-mode-friendly / glassmorphism look
st.markdown("""
<style>
    /* Main container background adjustments */
    .stApp {
        background-color: #0F172A;
        color: #F8FAFC;
    }
    /* Section titles */
    h1, h2, h3 {
        color: #38BDF8 !important;
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 700;
    }
    /* Metric Cards Styling */
    div[data-testid="stMetricValue"] {
        font-size: 2rem !important;
        font-weight: bold;
        color: #38BDF8 !important;
    }
    div[data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
    }
    /* Cards and divs */
    .card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
        backdrop-filter: blur(10px);
    }
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #1E293B !important;
    }
    /* Custom buttons */
    .stButton>button {
        background-color: #0284C7 !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 24px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #0369A1 !important;
        box-shadow: 0 4px 12px rgba(56, 189, 248, 0.3);
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# DATA PIPELINE METHODS (WITH CACHING FOR OPTIMAL SPEED)
# ==============================================================================
def create_synthetic_data(file_path="marketing_campaign.csv"):
    """
    Generates a realistic synthetic dataset to mimic the 'marketing_campaign.csv'
    dataset if it is not present in the current folder.
    """
    np.random.seed(42)
    n_samples = 600
    
    ids = np.arange(1000, 1000 + n_samples)
    year_birth = np.random.randint(1950, 1998, size=n_samples)
    education = np.random.choice(['Graduation', 'PhD', 'Master', 'Basic', '2n Cycle'], size=n_samples, p=[0.5, 0.2, 0.15, 0.05, 0.1])
    marital_status = np.random.choice(['Married', 'Together', 'Single', 'Divorced', 'Widow', 'Alone', 'Absurd', 'YOLO'], 
                                      size=n_samples, p=[0.4, 0.25, 0.2, 0.1, 0.03, 0.01, 0.005, 0.005])
    
    base_income = 30000 + (2026 - year_birth) * 400
    edu_modifier = {'Graduation': 15000, 'PhD': 25000, 'Master': 20000, 'Basic': -15000, '2n Cycle': 5000}
    income = np.array([base_income[i] + edu_modifier[education[i]] + np.random.normal(0, 10000) for i in range(n_samples)])
    income = np.clip(income, 10000, 150000)
    
    # Introduce ~2% missing values in Income
    clean_income = income.copy()
    nan_indices = np.random.choice(n_samples, size=int(n_samples * 0.02), replace=False)
    income[nan_indices] = np.nan
    
    kidhome = np.random.choice([0, 1, 2], size=n_samples, p=[0.6, 0.35, 0.05])
    teenhome = np.random.choice([0, 1, 2], size=n_samples, p=[0.55, 0.4, 0.05])
    
    start_date = datetime.date(2012, 1, 1)
    end_date = datetime.date(2014, 6, 30)
    days_range = (end_date - start_date).days
    dt_customer = [(start_date + datetime.timedelta(days=int(np.random.randint(0, days_range)))).strftime('%d-%m-%Y') 
                   for _ in range(n_samples)]
    
    recency = np.random.randint(0, 100, size=n_samples)
    
    mnt_wines = np.clip((clean_income * 0.008 + np.random.normal(150, 100, size=n_samples)), 0, 1500).astype(int)
    mnt_fruits = np.clip((clean_income * 0.0006 + np.random.normal(20, 15, size=n_samples)), 0, 200).astype(int)
    mnt_meat = np.clip((clean_income * 0.0035 + np.random.normal(100, 80, size=n_samples)), 0, 1000).astype(int)
    mnt_fish = np.clip((clean_income * 0.0008 + np.random.normal(30, 20, size=n_samples)), 0, 250).astype(int)
    mnt_sweets = np.clip((clean_income * 0.0007 + np.random.normal(25, 20, size=n_samples)), 0, 250).astype(int)
    mnt_gold = np.clip((clean_income * 0.0009 + np.random.normal(40, 30, size=n_samples)), 0, 250).astype(int)
    
    num_deals = np.random.randint(0, 15, size=n_samples)
    num_web = np.random.randint(0, 15, size=n_samples)
    num_catalog = np.random.randint(0, 15, size=n_samples)
    num_store = np.random.randint(0, 15, size=n_samples)
    num_visits = np.random.randint(0, 11, size=n_samples)
    
    acc3 = np.random.choice([0, 1], size=n_samples, p=[0.93, 0.07])
    acc4 = np.random.choice([0, 1], size=n_samples, p=[0.92, 0.08])
    acc5 = np.random.choice([0, 1], size=n_samples, p=[0.94, 0.06])
    acc1 = np.random.choice([0, 1], size=n_samples, p=[0.93, 0.07])
    acc2 = np.random.choice([0, 1], size=n_samples, p=[0.98, 0.02])
    complain = np.random.choice([0, 1], size=n_samples, p=[0.99, 0.01])
    
    z_cost = np.full(n_samples, 3)
    z_rev = np.full(n_samples, 11)
    
    linear_comb = (0.00003 * clean_income + 
                   0.001 * (mnt_wines + mnt_meat) + 
                   2.0 * acc1 + 1.5 * acc5 + 1.0 * acc3 - 
                   0.5 * (kidhome + teenhome) - 2.5)
    prob_response = 1 / (1 + np.exp(-linear_comb))
    response = np.array([1 if np.random.rand() < p else 0 for p in prob_response])
    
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
    df_synth.to_csv(file_path, sep='\t', index=False)


@st.cache_data
def load_and_preprocess_data(file_path="marketing_campaign.csv"):
    if not os.path.exists(file_path):
        create_synthetic_data(file_path)
        
    try:
        df = pd.read_csv(file_path, sep='\t')
        if len(df.columns) <= 1:
            df = pd.read_csv(file_path, sep=',')
    except Exception as e:
        st.error(f"Error loading CSV file: {e}")
        return pd.DataFrame()
        
    # Impute missing income values
    if df['Income'].isnull().any():
        df['Income'] = df['Income'].fillna(df['Income'].median())
        
    # Convert date columns
    df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'], format='%d-%m-%Y', errors='coerce')
    if df['Dt_Customer'].isnull().any():
        df['Dt_Customer'] = df['Dt_Customer'].ffill()
        
    return df


@st.cache_data
def engineer_features(df):
    df_eng = df.copy()
    current_year = datetime.datetime.now().year
    
    df_eng['Age'] = current_year - df_eng['Year_Birth']
    df_eng['TotalChildren'] = df_eng['Kidhome'] + df_eng['Teenhome']
    
    partner_map = {
        'Married': 1, 'Together': 1, 'Single': 0, 'Divorced': 0, 'Widow': 0, 
        'Alone': 0, 'Absurd': 0, 'YOLO': 0
    }
    df_eng['Partner'] = df_eng['Marital_Status'].map(partner_map).fillna(0).astype(int)
    df_eng['FamilySize'] = 1 + df_eng['Partner'] + df_eng['TotalChildren']
    df_eng.drop(columns=['Partner'], inplace=True)
    
    df_eng['TotalSpending'] = (
        df_eng['MntWines'] + df_eng['MntFruits'] + df_eng['MntMeatProducts'] +
        df_eng['MntFishProducts'] + df_eng['MntSweetProducts'] + df_eng['MntGoldProds']
    )
    df_eng['TotalPurchases'] = (
        df_eng['NumDealsPurchases'] + df_eng['NumWebPurchases'] +
        df_eng['NumCatalogPurchases'] + df_eng['NumStorePurchases']
    )
    
    # Filter severe outliers
    df_eng = df_eng[df_eng['Age'] < 100]
    df_eng = df_eng[df_eng['Income'] < 150000]
    return df_eng


@st.cache_resource
def train_and_evaluate_models(df):
    df_ml = df.copy()
    
    # Drop non-informative / constant features
    cols_to_drop = ['ID', 'Dt_Customer', 'Z_CostContact', 'Z_Revenue']
    cols_to_drop = [col for col in cols_to_drop if col in df_ml.columns]
    df_ml.drop(columns=cols_to_drop, inplace=True)
    
    # Encode categorical variables
    categorical_cols = ['Education', 'Marital_Status']
    label_encoders = {}
    
    for col in categorical_cols:
        if col in df_ml.columns:
            le = LabelEncoder()
            df_ml[col] = le.fit_transform(df_ml[col].astype(str))
            label_encoders[col] = le
            
    # Define features (X) and target (y)
    X = df_ml.drop(columns=['Response'])
    y = df_ml['Response']
    feature_names = X.columns.tolist()
    
    # Split data (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    # Fit scaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_scaled, y_train)
    
    # Train Decision Tree
    dt = DecisionTreeClassifier(max_depth=5, random_state=42)
    dt.fit(X_train, y_train)
    
    # Train Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
    rf.fit(X_train, y_train)
    
    # Evaluate models
    model_objects = {'Logistic Regression': lr, 'Decision Tree': dt, 'Random Forest': rf}
    metrics = []
    confusion_matrices = {}
    
    for name, model in model_objects.items():
        X_eval = X_test_scaled if name == 'Logistic Regression' else X_test
        y_pred = model.predict(X_eval)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        metrics.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1 Score': f1
        })
        confusion_matrices[name] = confusion_matrix(y_test, y_pred)
        
    df_metrics = pd.DataFrame(metrics)
    
    # Feature Importance for Random Forest
    importances = rf.feature_importances_
    df_fi = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    
    return model_objects, scaler, label_encoders, feature_names, df_metrics, confusion_matrices, df_fi


# ==============================================================================
# STREAMLIT USER INTERFACE
# ==============================================================================
# Load data and run pipelines
raw_df = load_and_preprocess_data()
eng_df = engineer_features(raw_df)
models, scaler, label_encoders, feature_names, df_metrics, conf_matrices, df_fi = train_and_evaluate_models(eng_df)

# Sidebar info
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3222/3222625.png", width=80)
    st.title("Settings")
    st.write("Configuring the Customer Personality Engine.")
    
    st.subheader("Data Check")
    if not raw_df.empty:
        st.success(f"Dataset active: {raw_df.shape[0]} rows loaded")
    else:
        st.error("No dataset found.")
        
    best_idx = df_metrics['F1 Score'].idxmax()
    best_model_name = df_metrics.loc[best_idx, 'Model']
    st.info(f"Optimal Model: **{best_model_name}**")
    
    st.subheader("Project Sections")
    st.markdown("""
    1. **Project Description**
    2. **Objective**
    3. **Dataset Description**
    4. **Algorithm**
    5. **Data Preprocessing**
    6. **Exploratory Data Analysis**
    7. **Feature Engineering**
    8. **Machine Learning Model**
    9. **Model Evaluation**
    10. **Prediction**
    11. **Conclusion**
    """)

# Header
st.title("🎯 Customer Personality Analysis & Prediction Portal")
st.write("An academic computer science CRT project analyzing customer personas and predicting marketing campaign response.")

# Navigation Tabs
tab_eda, tab_model, tab_prediction = st.tabs([
    "📊 Customer Insights (EDA)", 
    "🤖 Machine Learning Models", 
    "🔮 Response Predictor"
])

# ==============================================================================
# TAB 1: EXPLORATORY DATA ANALYSIS (EDA)
# ==============================================================================
with tab_eda:
    st.header("1. Dataset Overview & Key Analytics")
    
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    with col_m1:
        st.metric("Total Customers Evaluated", f"{eng_df.shape[0]}")
    with col_m2:
        st.metric("Average Annual Income", f"${eng_df['Income'].mean():,.2f}")
    with col_m3:
        st.metric("Average Customer Age", f"{int(eng_df['Age'].mean())} Years")
    with col_m4:
        st.metric("Campaign Response Rate", f"{(eng_df['Response'].mean() * 100):.1f}%")
        
    st.write("### Data Sample Preview")
    st.dataframe(eng_df.head(10), use_container_width=True)
    
    st.write("### Visual Data Exploration")
    eda_option = st.selectbox("Select Visual Plot to Analyze", [
        "Age Distribution",
        "Income vs Spending Correlation",
        "Total Spending by Category",
        "Education & Marital Status Counts",
        "Numerical Correlations Heatmap"
    ])
    
    fig, ax = plt.subplots(figsize=(10, 5.5))
    fig.patch.set_facecolor('#0F172A')
    ax.set_facecolor('#1E293B')
    ax.tick_params(colors='white')
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')
    ax.title.set_color('#38BDF8')
    
    if eda_option == "Age Distribution":
        sns.histplot(eng_df['Age'], kde=True, color='#0284C7', bins=20, ax=ax)
        ax.set_title("Customer Age Profile Distribution")
        ax.set_xlabel("Age")
        ax.set_ylabel("Count")
        st.pyplot(fig)
        
    elif eda_option == "Income vs Spending Correlation":
        sns.scatterplot(x='Income', y='TotalSpending', hue='Response', data=eng_df, 
                        palette={0: '#64748B', 1: '#38BDF8'}, alpha=0.8, ax=ax)
        ax.set_title("Annual Income vs Total Spending Relationship")
        ax.set_xlabel("Income ($)")
        ax.set_ylabel("Total Spending ($)")
        st.pyplot(fig)
        
    elif eda_option == "Total Spending by Category":
        spending_cols = ['MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']
        categories = ['Wine', 'Fruits', 'Meat', 'Fish', 'Sweets', 'Gold']
        totals = eng_df[spending_cols].sum()
        
        sns.barplot(x=categories, y=totals.values, palette="viridis", ax=ax)
        ax.set_title("Aggregated Customer Spending Across Product Lines")
        ax.set_xlabel("Product Category")
        ax.set_ylabel("Cumulative Spending ($)")
        st.pyplot(fig)
        
    elif eda_option == "Education & Marital Status Counts":
        fig_double, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        for f_ax in (ax1, ax2):
            fig_double.patch.set_facecolor('#0F172A')
            f_ax.set_facecolor('#1E293B')
            f_ax.tick_params(colors='white')
            f_ax.xaxis.label.set_color('white')
            f_ax.yaxis.label.set_color('white')
            f_ax.title.set_color('#38BDF8')
            
        sns.countplot(x='Education', data=eng_df, palette="crest", hue='Education', legend=False, ax=ax1)
        ax1.set_title("Education Level Distribution")
        ax1.tick_params(axis='x', rotation=30)
        
        sns.countplot(x='Marital_Status', data=eng_df, palette="magma", hue='Marital_Status', legend=False, ax=ax2)
        ax2.set_title("Marital Status Distribution")
        ax2.tick_params(axis='x', rotation=30)
        st.pyplot(fig_double)
        
    elif eda_option == "Numerical Correlations Heatmap":
        plt.figure(figsize=(10, 8))
        num_cols = ['Age', 'Income', 'TotalChildren', 'FamilySize', 'TotalSpending', 'TotalPurchases', 'Recency', 'Response']
        corr = eng_df[num_cols].corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5, cbar=True)
        plt.title('Correlation Matrix of Core Numerical Metrics', color='#38BDF8', fontsize=14)
        st.pyplot(plt.gcf())
        plt.close()


# ==============================================================================
# TAB 2: MACHINE LEARNING MODELS & EVALUATION
# ==============================================================================
with tab_model:
    st.header("2. Classifier Comparison & Model Intelligence")
    st.write("We evaluated three distinct classification models to predict user actions. Logistic Regression (scaled), Decision Tree (depth=5), and Random Forest Classifier (estimators=100).")
    
    st.write("### Model Performance Benchmark Matrix")
    st.dataframe(
        df_metrics.style.highlight_max(axis=0, subset=['Accuracy', 'Precision', 'Recall', 'F1 Score'], color='#1E3A8A'),
        use_container_width=True
    )
    
    col_bench1, col_bench2 = st.columns(2)
    with col_bench1:
        st.write("### Feature Importance (Random Forest)")
        fig_fi, ax_fi = plt.subplots(figsize=(8, 6.5))
        fig_fi.patch.set_facecolor('#0F172A')
        ax_fi.set_facecolor('#1E293B')
        ax_fi.tick_params(colors='white')
        ax_fi.xaxis.label.set_color('white')
        ax_fi.yaxis.label.set_color('white')
        ax_fi.title.set_color('#38BDF8')
        
        # Plot top 10 features
        sns.barplot(x='Importance', y='Feature', data=df_fi.head(10), palette="viridis", ax=ax_fi)
        ax_fi.set_title("Top 10 Feature Importances (Random Forest Classifier)")
        ax_fi.set_xlabel("Relative Importance Score")
        st.pyplot(fig_fi)
        
    with col_bench2:
        st.write("### Confusion Matrix Breakdown")
        matrix_model = st.selectbox("Select Model to View Confusion Matrix", list(models.keys()))
        cm = conf_matrices[matrix_model]
        
        fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
        fig_cm.patch.set_facecolor('#0F172A')
        ax_cm.set_facecolor('#1E293B')
        ax_cm.tick_params(colors='white')
        ax_cm.xaxis.label.set_color('white')
        ax_cm.yaxis.label.set_color('white')
        ax_cm.title.set_color('#38BDF8')
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                    xticklabels=['Negative (0)', 'Positive (1)'],
                    yticklabels=['Negative (0)', 'Positive (1)'], ax=ax_cm)
        ax_cm.set_title(f"{matrix_model} Confusion Matrix")
        ax_cm.set_xlabel("Predicted Label")
        ax_cm.set_ylabel("True Label")
        st.pyplot(fig_cm)


# ==============================================================================
# TAB 3: CUSTOMER RESPONSE PREDICTOR
# ==============================================================================
with tab_prediction:
    st.header("3. Campaign Response Predictor Form")
    st.write("Input a new customer profile below to dynamically predict if they will accept our upcoming marketing campaign.")
    
    col_in1, col_in2, col_in3 = st.columns(3)
    
    with col_in1:
        st.markdown("##### 👤 Demographic Profile")
        birth_year = st.slider("Year of Birth", 1940, 2010, 1980)
        education_val = st.selectbox("Education Level", label_encoders['Education'].classes_)
        marital_val = st.selectbox("Marital Status", label_encoders['Marital_Status'].classes_)
        income_val = st.number_input("Annual Income ($)", 5000, 150000, 55000, step=1000)
        kid_val = st.selectbox("Kids at Home", [0, 1, 2], index=0)
        teen_val = st.selectbox("Teens at Home", [0, 1, 2], index=0)
        
    with col_in2:
        st.markdown("##### 🛒 Buying Habits (Amount Spent)")
        mnt_wine = st.slider("Wine Purchases ($)", 0, 1500, 200)
        mnt_fruit = st.slider("Fruit Purchases ($)", 0, 200, 20)
        mnt_meat = st.slider("Meat Purchases ($)", 0, 1000, 150)
        mnt_fish = st.slider("Fish Purchases ($)", 0, 250, 30)
        mnt_sweet = st.slider("Sweet Purchases ($)", 0, 250, 25)
        mnt_gold = st.slider("Gold Purchases ($)", 0, 250, 40)
        
    with col_in3:
        st.markdown("##### 📡 Channel Usage & Campaigns")
        recency_val = st.slider("Recency (Days since last purchase)", 0, 100, 30)
        num_deals_val = st.slider("Deals Purchases Count", 0, 15, 2)
        num_web_val = st.slider("Web Purchases Count", 0, 15, 4)
        num_catalog_val = st.slider("Catalog Purchases Count", 0, 15, 3)
        st_purchases = st.slider("Store Purchases Count", 0, 15, 5)
        web_visits = st.slider("Monthly Web Visits Count", 0, 15, 5)
        
        # Campaigns
        accepted_cmp1 = st.checkbox("Accepted Campaign 1", value=False)
        accepted_cmp2 = st.checkbox("Accepted Campaign 2", value=False)
        accepted_cmp3 = st.checkbox("Accepted Campaign 3", value=False)
        accepted_cmp4 = st.checkbox("Accepted Campaign 4", value=False)
        accepted_cmp5 = st.checkbox("Accepted Campaign 5", value=False)
        complain_val = st.checkbox("Has Complained in last 2 years", value=False)
        
    st.write("---")
    
    # Model Selection for Prediction
    predicting_model = st.selectbox("Select Model to use for Prediction", list(models.keys()), index=2)
    
    # Execution Button
    if st.button("🔮 Calculate Response Probability"):
        
        # Build Customer DataFrame Row
        sample_dict = {
            'Year_Birth': birth_year,
            'Education': education_val,
            'Marital_Status': marital_val,
            'Income': float(income_val),
            'Kidhome': kid_val,
            'Teenhome': teen_val,
            'Dt_Customer': '01-01-2013', # dummy date for schema alignment
            'Recency': recency_val,
            'MntWines': mnt_wine,
            'MntFruits': mnt_fruit,
            'MntMeatProducts': mnt_meat,
            'MntFishProducts': mnt_fish,
            'MntSweetProducts': mnt_sweet,
            'MntGoldProds': mnt_gold,
            'NumDealsPurchases': num_deals_val,
            'NumWebPurchases': num_web_val,
            'NumCatalogPurchases': num_catalog_val,
            'NumStorePurchases': st_purchases,
            'NumWebVisitsMonth': web_visits,
            'AcceptedCmp3': 1 if accepted_cmp3 else 0,
            'AcceptedCmp4': 1 if accepted_cmp4 else 0,
            'AcceptedCmp5': 1 if accepted_cmp5 else 0,
            'AcceptedCmp1': 1 if accepted_cmp1 else 0,
            'AcceptedCmp2': 1 if accepted_cmp2 else 0,
            'Complain': 1 if complain_val else 0
        }
        
        cust_df = pd.DataFrame([sample_dict])
        
        # Apply Feature Engineering
        current_year_calc = datetime.datetime.now().year
        cust_df['Age'] = current_year_calc - cust_df['Year_Birth']
        cust_df['TotalChildren'] = cust_df['Kidhome'] + cust_df['Teenhome']
        
        partner_map = {
            'Married': 1, 'Together': 1, 'Single': 0, 'Divorced': 0, 'Widow': 0, 
            'Alone': 0, 'Absurd': 0, 'YOLO': 0
        }
        partner_val = partner_map.get(marital_val, 0)
        cust_df['FamilySize'] = 1 + partner_val + cust_df['TotalChildren']
        
        cust_df['TotalSpending'] = (
            cust_df['MntWines'] + cust_df['MntFruits'] + cust_df['MntMeatProducts'] +
            cust_df['MntFishProducts'] + cust_df['MntSweetProducts'] + cust_df['MntGoldProds']
        )
        cust_df['TotalPurchases'] = (
            cust_df['NumDealsPurchases'] + cust_df['NumWebPurchases'] +
            cust_df['NumCatalogPurchases'] + cust_df['NumStorePurchases']
        )
        
        # Encode
        for col in ['Education', 'Marital_Status']:
            le = label_encoders[col]
            val = str(cust_df.loc[0, col])
            if val in le.classes_:
                cust_df[col] = le.transform([val])
            else:
                cust_df[col] = le.transform([le.classes_[0]])
                
        # Align features
        cust_features = cust_df[feature_names]
        
        # Scale for Logistic Regression
        cust_features_scaled = scaler.transform(cust_features)
        
        # Predict
        sel_model = models[predicting_model]
        
        if predicting_model == 'Logistic Regression':
            prediction = sel_model.predict(cust_features_scaled)[0]
            prob = sel_model.predict_proba(cust_features_scaled)[0][1]
        else:
            prediction = sel_model.predict(cust_features)[0]
            prob = sel_model.predict_proba(cust_features)[0][1]
            
        # Display Results in a Beautiful Card
        st.write("### Prediction Analysis")
        
        col_res1, col_res2 = st.columns([1, 2])
        
        with col_res1:
            if prediction == 1:
                st.markdown(f"""
                <div style="background-color:rgba(16, 185, 129, 0.2); border: 2px solid #10B981; border-radius: 10px; padding: 25px; text-align: center;">
                    <h2 style="color: #10B981 !important; margin: 0;">POSITIVE RESPONSE</h2>
                    <h1 style="color: #F8FAFC !important; font-size: 3.5rem; margin: 15px 0;">{prob*100:.1f}%</h1>
                    <p style="color: #A7F3D0; font-weight: 500;">Probability of campaign acceptance</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style="background-color:rgba(239, 68, 68, 0.2); border: 2px solid #EF4444; border-radius: 10px; padding: 25px; text-align: center;">
                    <h2 style="color: #EF4444 !important; margin: 0;">NEGATIVE RESPONSE</h2>
                    <h1 style="color: #F8FAFC !important; font-size: 3.5rem; margin: 15px 0;">{prob*100:.1f}%</h1>
                    <p style="color: #FCA5A5; font-weight: 500;">Probability of campaign acceptance</p>
                </div>
                """, unsafe_allow_html=True)
                
        with col_res2:
            st.markdown(f"""
            <div class="card" style="height: 100%;">
                <h4>Explaining the Result</h4>
                <p style="font-size: 1.15rem; line-height: 1.6; color: #E2E8F0; margin-top: 15px;">
                    "Based on our <b>{predicting_model}</b> model, the profile of this customer (Age: {cust_df.loc[0, 'Age']}, 
                    Income: ${income_val:,.2f}, Total Spending: ${cust_df.loc[0, 'TotalSpending']:,}, Education: {education_val}) 
                    indicates that they <b>{'is highly likely to accept' if prediction == 1 else 'is unlikely to respond to'}</b> 
                    our upcoming marketing campaign, with a calculated probability of <b>{prob*100:.1f}%</b>."
                </p>
                <p style="color: #94A3B8; font-size: 0.9rem; margin-top: 20px;">
                    <i>Note: The classification model evaluates this probability against a threshold of 50%. A probability greater than 50% classifies the customer as a positive response target.</i>
                </p>
            </div>
            """, unsafe_allow_html=True)
