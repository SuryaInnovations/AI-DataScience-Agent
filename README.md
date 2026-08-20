# 🤖 AI Data Scientist Agent — Autonomous Data Science & AutoML Platform

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost-EB6440.svg)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/ML-LightGBM-497174.svg)](https://lightgbm.readthedocs.io/)
[![Plotly 3D](https://img.shields.io/badge/Visualization-Plotly%203D-3F83F8.svg)](https://plotly.com/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-00C896.svg)](https://shap.readthedocs.io/)

An enterprise-grade, end-to-end autonomous Data Science assistant and web application. Upload any CSV/Excel dataset and the AI agent automatically analyzes data quality, discovers patterns, engineers features, trains and benchmarks multiple machine learning models, generates 3D visual manifolds, explains predictions via SHAP, and creates executive natural-language reports.

---

## 🌟 Architecture & Core Capabilities

```text
                    USER
                      │
                      ↓
                Upload Dataset (CSV / Excel)
                      │
                      ↓
                AI DATA AGENT
                      │
        ┌─────────────┼─────────────┐
        ↓             ↓             ↓
   Data Profiler     EDA       Data Quality
        │             │             │
        └─────────────┼─────────────┘
                      ↓
               Feature Engineering
                      ↓
                Feature Selection
                      ↓
               Model Selection (AutoML)
                      ↓
                 Model Training
                      ↓
                  Evaluation
                      ↓
                Visualization (2D / 3D)
                      ↓
                 AI Analysis (GenAI)
                      ↓
              Natural Language Report
```

---

## 🚀 Key Features

### 1. 🔍 Automated Data Profiling & Quality Audit
- Identifies dataset scale, memory usage, and granular column classifications (Numerical, Categorical, Datetime, Boolean, Text/ID).
- Calculates data quality score (0 to 100) and flags critical hygiene issues (high missingness %, duplicate records, small sample size).
- Detects domain-specific invalid bounds (negative age, negative salary/price, abnormal percentage ratios).

### 2. 🧹 Smart Data Cleaning Studio
- Imputation strategies: Median, Mean, Mode, Zero/Constant.
- Automated duplicate row removal with before/after audit tracking.
- Outlier mitigation: Interquartile Range (IQR Clipping & Filtering), Z-score, and Multi-dimensional Isolation Forest anomaly detection.

### 3. 📈 Automated EDA & Interactive 3D Manifolds
- **Univariate Analysis**: Histograms with KDE overlays, boxplots, and categorical frequency bar charts.
- **Bivariate Analysis**: Feature vs Target interactions (Stacked proportion bars, box/violin distributions, scatter plots with OLS trendlines).
- **Correlation & Collinearity**: Pearson and Spearman interactive heatmaps with high-collinearity flag tables.
- **3D PCA Manifold**: Projects high-dimensional feature spaces into an interactive 3D WebGL rotation space.

### 4. ⚙️ Feature Engineering & Importance Selection
- Decomposes datetimes into `Year`, `Month`, `Day`, `DayOfWeek`, `IsWeekend`, and `Quarter`.
- Extracts NLP text metadata (Character Length, Word Count, Digit Count).
- Performs continuous variable binning (`Age_Group`, `Income_Quartiles`).
- Ranks feature importance using Mutual Information and Random Forest Tree Gini Gain.

### 5. 🤖 AutoML Tournament Arena
- **Automatic Target Candidate Detection**: Heuristic keyword & cardinality matching.
- **Automatic Problem Classification**: Binary Classification, Multi-class Classification, Regression, or Unsupervised Clustering.
- **Classification Candidates**: Logistic Regression, Random Forest, XGBoost, LightGBM, Gradient Boosting, Extra Trees, Decision Trees, KNN, SVM.
- **Regression Candidates**: Linear Regression, Ridge, Lasso, Random Forest Regressor, XGBoost Regressor, LightGBM Regressor, Gradient Boosting Regressor, Extra Trees Regressor.
- **Automated Hyperparameter Optimization**: Randomized grid search tuning for top champion model.

### 6. 🔍 Explainable AI (XAI) & SHAP
- SHAP (SHapley Additive exPlanations) global feature attribution plots.
- Permutation feature importance rankings.
- Interactive Confusion Matrices, ROC-AUC curves, and Residual Error distributions.

### 7. 🔮 Interactive What-If Prediction Sandbox
- Real-time parameter sliders and dropdowns with instant inference calculation.
- Dynamic Prediction Confidence Probability Gauge.
- Batch CSV scoring with 1-click downloadable predictions file.
- Production-ready `model_pipeline.pkl` package export.

### 8. 💬 GenAI Natural Language Agent & Executive Reports
- Multi-provider support: Google Gemini, OpenAI, Ollama (Local LLM), or Built-in Statistical Reasoning Engine (works 100% offline).
- Conversational chat interface for natural language dataset queries.
- Instant 1-click generation and download of publication-ready **HTML** and **PDF** Executive Reports.

---

## 📦 Installation & Quick Start

### 1. Clone or Navigate to Project
```bash
cd "AI-Data Scientist"
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch Streamlit Dashboard
```bash
streamlit run app.py
```

---

## 🧪 Running Automated Unit Tests
```bash
python -m unittest tests/test_pipeline.py
```
