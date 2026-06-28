# Customer Personality Analysis with Python

An end-to-end Machine Learning and Data Science project to analyze customer demographic profiles, shopping behaviors, and past campaign responses to predict whether a customer will accept a new marketing campaign. This project is structured for academic Computer Science CRT evaluation and includes both a CLI-based automated pipeline and an interactive Streamlit Web Portal.

---

## 🚀 Key Features

* **Complete Data Pipeline**: Automated data loading, median imputation for missing values, and conversion of registration dates.
* **Feature Engineering**: Derives high-correlation features:
  * `Age` (computed dynamically relative to current year)
  * `TotalChildren` (`Kidhome` + `Teenhome`)
  * `FamilySize` (counts customer, partner status, and children)
  * `TotalSpending` (sums expenses across all product divisions)
  * `TotalPurchases` (sums transactions across store, web, catalog, and deals)
* **Exploratory Data Analysis (EDA)**: Automatic generation of 10 customized plots (saved in `/plots` folder) showing distributions, correlations, count plots, boxplots, and pairplots.
* **ML Model Training & Evaluation**: Compares three classification models:
  * Logistic Regression (with standardized feature scaling)
  * Decision Tree Classifier
  * Random Forest Classifier (with feature importance rankings)
* **Streamlit Interactive Portal**: A dashboard to review data, visualize charts dynamically, compare model confusion matrices, and run real-time predictions with custom sliders.

---

## 📁 Project Structure

```text
Customer_Personality_Analysis/
├── customer_personality_analysis.py  # CLI ML Pipeline (11 academic sections)
├── app.py                            # Streamlit Web Portal
├── project_report.md                 # Detailed academic report & formulas
├── README.md                         # Project documentation & execution guide
├── .gitignore                        # Standard exclusions list
├── marketing_campaign.csv            # Customer dataset (auto-generated if missing)
└── plots/                            # 10 pre-saved static analysis plots
```

---

## 🛠️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/esha070605/Customer_Personality_Analysis.git
   cd Customer_Personality_Analysis
   ```

2. **Install dependencies**:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn streamlit
   ```

3. **Run the CLI ML Pipeline**:
   ```bash
   python customer_personality_analysis.py
   ```
   *This outputs shape, information, statistical summaries, trains the models, performs a sample customer prediction, and saves 10 plots to the `plots/` folder.*

4. **Run the Interactive Streamlit Web Portal**:
   ```bash
   python -m streamlit run app.py
   ```
   *Launches the interactive dashboard in your browser at `http://localhost:8501`.*

---

## 📊 Evaluation Summary (Synthetic Benchmark)

| Model | Test Accuracy | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 65.83% | 70.77% | 67.65% | 0.6917 |
| **Decision Tree** | 57.50% | 60.24% | 73.53% | 0.6623 |
| **Random Forest** | **66.67%** | **68.92%** | **75.00%** | **0.7183** |

*Note: Since the dataset target class (`Response`) is typically imbalanced, **F1 Score** is chosen as the primary selection metric, highlighting **Random Forest** as the optimal classifier for this task.*
