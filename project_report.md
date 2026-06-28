# Academic Report: Customer Personality Analysis with Python

This document serves as the comprehensive academic report and documentation for the **Customer Personality Analysis** computer science project. The accompanying Python implementation (`customer_personality_analysis.py`) contains a modular, end-to-end data science pipeline that automatically loads the dataset, cleans it, performs feature engineering, generates exploratory visualizations, trains multiple classification algorithms, evaluates their performance, and makes sample predictions.

---

## 1. Project Overview & Flow

The goal of this project is to perform customer segmentation and predict whether a customer will respond positively to a marketing campaign. By analyzing various demographic features and buying habits, the system learns pattern characteristics of high-value responsive customers.

### Project Pipeline Architecture

```mermaid
graph TD
    A[Start: marketing_campaign.csv] --> B{File Exist?}
    B -- No --> C[Generate Synthetic TSV Data]
    B -- Yes --> D[Load Data with Pandas]
    C --> D
    D --> E[Data Preprocessing & Imputation]
    E --> F[Feature Engineering: Age, FamilySize, Spending, Purchases]
    F --> G[Exploratory Data Analysis: Save 10 Plots]
    G --> H[Encoding & Feature Selection]
    H --> I[Feature Scaling & Train-Test Split]
    I --> J[Train Models: Logistic Regression, Decision Tree, Random Forest]
    J --> K[Evaluate & Compare Models on F1 Score]
    K --> L[Select Best Model & Plot Feature Importance]
    L --> M[Predict Sample Customer Campaign Response]
    M --> N[Conclusion & End]
```

---

## 2. Logic & Feature Engineering Formulas

Raw marketing data contains primitive records. Feature engineering combines these records into aggregated, highly informative indicators that capture underlying customer behaviors more effectively:

1. **Age ($Age$)**:
   Calculated dynamically relative to the current year (e.g., 2026):
   $$Age = CurrentYear - Year\_Birth$$

2. **Total Children ($TotalChildren$)**:
   Aggregates kids and teenagers living in the household:
   $$TotalChildren = Kidhome + Teenhome$$

3. **Family Size ($FamilySize$)**:
   Calculates total household size by accounting for the customer, a partner (if married or cohabiting), and children:
   $$FamilySize = 1 + PartnerStatus + TotalChildren$$
   Where $PartnerStatus = 1$ if `Marital_Status` is *Married* or *Together*, and $0$ otherwise.

4. **Total Spending ($TotalSpending$)**:
   Sums the amount spent on all product categories over the last two years:
   $$TotalSpending = MntWines + MntFruits + MntMeatProducts + MntFishProducts + MntSweetProducts + MntGoldProds$$

5. **Total Purchases ($TotalPurchases$)**:
   Aggregates the number of transactions across all shopping channels:
   $$TotalPurchases = NumDealsPurchases + NumWebPurchases + NumCatalogPurchases + NumStorePurchases$$

---

## 3. Machine Learning Techniques Used

Three different classification algorithms are implemented and compared:

### A. Logistic Regression
* **Technique**: Linear classifier that models the probability of a binary response ($Y \in \{0, 1\}$) using a logistic sigmoid function.
* **Why Used**: Serves as a strong statistical baseline. It offers high interpretability where model coefficients directly represent log-odds multipliers.
* **Requirements**: Highly sensitive to feature scales, making pre-scaling via `StandardScaler` crucial.

### B. Decision Tree Classifier
* **Technique**: Non-parametric supervised learning method that splits data recursively based on feature thresholds that maximize Information Gain (using Gini impurity).
* **Why Used**: Provides clear rule-based logic that is intuitive for business stakeholders. It requires minimal data preprocessing and naturally handles non-linear relationships.

### C. Random Forest Classifier
* **Technique**: Ensemble learning method that constructs a multitude of decision trees at training time (Bagging) and outputs the mode of classes.
* **Why Used**: Reduces overfitting relative to single decision trees, offers high prediction accuracy, handles high-dimensional interactions gracefully, and outputs native feature importance scores.

---

## 4. Dataset Description & Columns

The pipeline works with the following feature subsets:

| Feature Group | Column Names | DataType | Description |
|---|---|---|---|
| **Demographics** | `Year_Birth`, `Education`, `Marital_Status`, `Income` | Numeric / Categorical | Annual income, birth year, academic degree, and relationship status. |
| **Household** | `Kidhome`, `Teenhome` | Integer | Count of children and teens in the household. |
| **Product Spending** | `MntWines`, `MntFruits`, `MntMeatProducts`, `MntFishProducts`, `MntSweetProducts`, `MntGoldProds` | Integer | Expense amounts on various product lines. |
| **Channels** | `NumDealsPurchases`, `NumWebPurchases`, `NumCatalogPurchases`, `NumStorePurchases` | Integer | Transactions count per channel. |
| **Target Variable** | `Response` | Binary (0 / 1) | Whether the customer accepted the marketing offer ($1$) or not ($0$). |

---

## 5. Experimental Results (Synthetic Data Benchmark)

Below is the output performance log when evaluated on the synthetic dataset generated by the pipeline ($N=600$ samples, 80-20 split):

### Model Accuracy & Metrics Comparison

| Model | Test Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| **Logistic Regression** | 65.83% | 70.77% | 67.65% | 0.6917 |
| **Decision Tree** | 57.50% | 60.24% | 73.53% | 0.6623 |
| **Random Forest** | **66.67%** | **68.92%** | **75.00%** | **0.7183** |

> [!NOTE]
> In marketing campaigns, the target class `Response` is typically imbalanced (fewer customers buy). In these cases, **F1 Score** (harmonic mean of Precision and Recall) is the primary evaluation metric. In our benchmark, **Random Forest** outperformed the other classifiers with an F1 Score of **0.7183**.

### Feature Importances (Random Forest)

1. **MntWines** (8.01% contribution)
2. **TotalSpending** (7.56% contribution)
3. **MntMeatProducts** (7.21% contribution)
4. **Income** (6.01% contribution)
5. **MntFruits** (5.97% contribution)

This indicates that past spending patterns (especially in Wines and Meats) and annual income are the strongest predictors of whether a customer will respond to a new campaign.

---

## 6. Sample Customer Prediction Demonstration

A new sample customer profile was supplied to the trained Random Forest model:
* **Profile**: A married PhD holder earning \$78,000, with no kids, 1 teen, who spent \$1,215 total (\$640 on wine, \$320 on meat, etc.) and made 20 total purchases.
* **Prediction Result**: **WILL RESPOND (Positive)**
* **Confidence Level**: **56.45%**

**System Output Sentence:**
> *"Based on our Random Forest model, the profile of this customer (Age: 44, Income: $78,000.0, Total Spending: $1,215, Education: PhD) indicates that they is highly likely to accept our upcoming marketing campaign, with a calculated probability of 56.4%."*

---

## 7. Conclusions & Strategic Recommendations

1. **Strategic Targeting**: Instead of running blanket promotions, companies should focus marketing budgets on high-spending segments (particularly those buying premium products like wine and meat).
2. **Data-Driven Feature Engineering**: Condensing spending and family dynamics into simple engineered features like `TotalSpending` and `FamilySize` provides highly correlated features for models to separate classes.
3. **Random Forest Superiority**: Because tree-based ensembling naturally models high-order feature interactions, it is the recommended model for production marketing automation pipelines.

---

## 8. Streamlit Interactive Web Application Portal

To provide an intuitive interface for business analysts, we built a beautiful, fully functional **Streamlit Web Portal** (`app.py`).

### Key Features of the Portal:
* **Interactive Dashboard (EDA)**: Browse total customer counts, average income, response rate, and visualize key distributions (Age, Income vs Spending, Spending by Product Category, Education/Marital counts, and Correlation Heatmaps) dynamically.
* **Machine Learning Intelligence**: Compare Accuracy, Precision, Recall, and F1 scores of the models in real-time, view confusion matrices, and review feature importance bar charts.
* **Real-Time Campaign Predictor**: Input custom customer metrics (demographics, spending across product lines, transaction counts, and previous campaign responses) and trigger predictions instantly to identify high-value leads.

### How to Run the Web Application:
Open your terminal inside the project directory and execute:
```bash
python -m streamlit run app.py
```
The application will automatically launch in your default web browser at `http://localhost:8501`.

