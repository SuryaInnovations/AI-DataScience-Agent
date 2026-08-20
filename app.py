"""
🤖 AI Data Scientist Agent — Autonomous Machine Learning & Data Intelligence Platform
Built with Streamlit, Scikit-learn, XGBoost, LightGBM, Plotly, SHAP, and GenAI.
"""

import os
import sys
import io
import time
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# Append project root & user site-packages to sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import site
user_site = site.getusersitepackages()
if user_site and user_site not in sys.path and os.path.exists(user_site):
    sys.path.append(user_site)

from src.utils.config import (
    APP_NAME, APP_TAGLINE, APP_VERSION, SAMPLE_DATA_DIR, UPLOADS_DIR,
    SAVED_MODELS_DIR, REPORTS_DIR, CYBER_PALETTE
)
from src.utils.helpers import format_bytes, format_number
from src.utils.logger import logger

from src.data.loader import DataLoader
from src.data.profiler import DataProfiler
from src.data.cleaner import DataCleaner
from src.data.validator import DataValidator
from src.data.sample_generator import create_and_save_samples

from src.eda.univariate import UnivariateEDA
from src.eda.bivariate import BivariateEDA
from src.eda.correlation import CorrelationEDA
from src.eda.visualization import AdvancedVisualizer

from src.features.engineering import FeatureEngineer
from src.features.encoding import FeaturePreprocessor
from src.features.selection import FeatureSelector

from src.models.problem_detector import ProblemDetector
from src.models.classification import ClassificationArena
from src.models.regression import RegressionArena
from src.models.clustering import ClusteringArena
from src.models.tuning import HyperparameterTuner
from src.models.explainability import ModelExplainer
from src.models.prediction import PredictionEngine

from src.ai.agent import AIDataScientistAgent
from src.ai.insights import InsightsEngine
from src.ai.report import ExecutiveReportGenerator

# -------------------------------------------------------------
# Streamlit Page Setup & Custom CSS
# -------------------------------------------------------------
st.set_page_config(
    page_title="AI Data Scientist Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Cyber & Glassmorphic Custom Styling
st.markdown("""
<style>
    /* Global Background & Typography */
    .stApp {
        background-color: #080b12;
        color: #e2e8f0;
    }
    
    /* Neon glow 3D headers */
    h1, h2, h3 {
        color: #00f0ff !important;
        font-family: 'Inter', -apple-system, sans-serif;
        font-weight: 800;
        letter-spacing: -0.02em;
        text-shadow: 0 0 20px rgba(0, 240, 255, 0.4), 0 0 40px rgba(121, 40, 202, 0.2);
    }
    
    /* 3D Glassmorphism Card with Perspective Elevation */
    .metric-card {
        background: linear-gradient(135deg, rgba(17, 24, 39, 0.85), rgba(30, 41, 59, 0.75));
        border: 1px solid rgba(0, 240, 255, 0.35);
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5), 0 0 25px rgba(0, 240, 255, 0.12), inset 0 1px 1px rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(16px);
        transform: perspective(1000px) rotateX(1deg);
        transition: transform 0.3s cubic-bezier(0.175, 0.885, 0.32, 1.275), box-shadow 0.3s ease, border-color 0.3s ease;
    }
    .metric-card:hover {
        transform: perspective(1000px) translateY(-6px) translateZ(15px) rotateX(0deg);
        border-color: #00f0ff;
        box-shadow: 0 20px 45px rgba(0, 0, 0, 0.6), 0 0 35px rgba(0, 240, 255, 0.35);
    }
    .metric-val {
        font-size: 30px;
        font-weight: 800;
        color: #00ff88;
        margin-top: 4px;
        text-shadow: 0 0 12px rgba(0, 255, 136, 0.5);
    }
    .metric-title {
        font-size: 13px;
        font-weight: 700;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    
    /* 3D Badge styling */
    .status-badge {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 700;
        background: rgba(0, 240, 255, 0.15);
        color: #00f0ff;
        border: 1px solid #00f0ff;
        box-shadow: 0 0 15px rgba(0, 240, 255, 0.3);
    }
    .status-badge-green {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 700;
        background: rgba(0, 255, 136, 0.15);
        color: #00ff88;
        border: 1px solid #00ff88;
        box-shadow: 0 0 15px rgba(0, 255, 136, 0.3);
    }
    .status-badge-amber {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 700;
        background: rgba(255, 183, 3, 0.15);
        color: #ffb703;
        border: 1px solid #ffb703;
        box-shadow: 0 0 15px rgba(255, 183, 3, 0.3);
    }
    
    /* 3D Elevated Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #00f0ff 0%, #3b82f6 50%, #7928ca 100%);
        color: #ffffff;
        font-weight: 800;
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.2);
        padding: 10px 24px;
        box-shadow: 0 8px 20px rgba(0, 240, 255, 0.25);
        transition: all 0.25s ease;
    }
    .stButton>button:hover {
        transform: translateY(-3px) translateZ(8px);
        background: linear-gradient(135deg, #00ff88 0%, #00f0ff 50%, #3b82f6 100%);
        box-shadow: 0 12px 30px rgba(0, 255, 136, 0.4), 0 0 20px rgba(0, 240, 255, 0.6);
        color: #080b12;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# Initialize Session State
# -------------------------------------------------------------
if "df_raw" not in st.session_state:
    st.session_state.df_raw = None
if "df_cleaned" not in st.session_state:
    st.session_state.df_cleaned = None
if "metadata" not in st.session_state:
    st.session_state.metadata = {}
if "profile" not in st.session_state:
    st.session_state.profile = None
if "target_col" not in st.session_state:
    st.session_state.target_col = None
if "problem_info" not in st.session_state:
    st.session_state.problem_info = None
if "automl_results" not in st.session_state:
    st.session_state.automl_results = None
if "preprocessor" not in st.session_state:
    st.session_state.preprocessor = None
if "top_features_df" not in st.session_state:
    st.session_state.top_features_df = None
if "feature_fig" not in st.session_state:
    st.session_state.feature_fig = None
if "agent_chat" not in st.session_state:
    st.session_state.agent_chat = []
if "executive_summary" not in st.session_state:
    st.session_state.executive_summary = ""

# Ensure sample datasets exist
if not (SAMPLE_DATA_DIR / "customer_churn.csv").exists():
    try:
        create_and_save_samples()
    except Exception as e:
        logger.warning(f"Sample generation note: {e}")

# -------------------------------------------------------------
# Sidebar Navigation & Data Ingestion
# -------------------------------------------------------------
with st.sidebar:
    st.markdown(f"## {APP_NAME}")
    st.caption(f"v{APP_VERSION} • {APP_TAGLINE}")
    st.divider()

    st.markdown("### 📂 Data Source")
    if "current_source_mode" not in st.session_state:
        st.session_state.current_source_mode = None

    data_source_mode = st.radio(
        "Select Ingestion Mode:",
        ["📁 Upload Dataset (CSV/Excel)", "🏢 Sample: Telco Customer Churn", "🏡 Sample: California Housing Prices"],
        index=0,
        key="sidebar_data_mode"
    )

    df_loaded = None
    loaded_metadata = {}

    if data_source_mode == "📁 Upload Dataset (CSV/Excel)":
        uploaded_file = st.file_uploader(
            "Upload .csv, .xlsx, or .xls file:",
            type=["csv", "xlsx", "xls", "parquet"],
            help="Max size 100MB.",
            key="sidebar_uploader"
        )
        if uploaded_file is not None:
            try:
                df_loaded, loaded_metadata = DataLoader.load_file(uploaded_file, uploaded_file.name)
                st.session_state.current_source_mode = f"upload_{uploaded_file.name}"
            except Exception as e:
                st.error(f"Error loading file: {e}")
    elif data_source_mode == "🏢 Sample: Telco Customer Churn" and st.session_state.current_source_mode != "churn":
        sample_path = SAMPLE_DATA_DIR / "customer_churn.csv"
        if not sample_path.exists():
            create_and_save_samples()
        df_loaded, loaded_metadata = DataLoader.load_file(sample_path)
        st.session_state.current_source_mode = "churn"
    elif data_source_mode == "🏡 Sample: California Housing Prices" and st.session_state.current_source_mode != "housing":
        sample_path = SAMPLE_DATA_DIR / "housing_prices.csv"
        if not sample_path.exists():
            create_and_save_samples()
        df_loaded, loaded_metadata = DataLoader.load_file(sample_path)
        st.session_state.current_source_mode = "housing"

    # Process newly loaded dataset
    if df_loaded is not None and not df_loaded.empty:
        if st.session_state.df_raw is None or not st.session_state.df_raw.equals(df_loaded):
            st.session_state.df_raw = df_loaded.copy()
            st.session_state.df_cleaned = df_loaded.copy()
            st.session_state.metadata = loaded_metadata
            st.session_state.profile = DataProfiler.profile_dataset(df_loaded)
            
            # Auto-detect target
            cand, conf = ProblemDetector.detect_target_candidate(df_loaded)
            st.session_state.target_col = cand
            st.session_state.problem_info = ProblemDetector.classify_problem_type(df_loaded, cand)
            
            # Reset downstream states
            st.session_state.automl_results = None
            st.session_state.preprocessor = None
            st.session_state.top_features_df = None
            st.session_state.agent_chat = []
            st.session_state.executive_summary = ""

    st.divider()

    # Target & Problem Type Controller
    if st.session_state.df_raw is not None:
        st.markdown("### 🎯 Target & Task Setup")
        all_cols = list(st.session_state.df_raw.columns)
        
        # Target column selector
        current_idx = all_cols.index(st.session_state.target_col) if st.session_state.target_col in all_cols else len(all_cols) - 1
        chosen_target = st.selectbox("Designate Target Column:", all_cols, index=current_idx)
        
        if chosen_target != st.session_state.target_col:
            st.session_state.target_col = chosen_target
            st.session_state.problem_info = ProblemDetector.classify_problem_type(st.session_state.df_raw, chosen_target)
            st.session_state.automl_results = None
            
        p_info = st.session_state.problem_info
        if p_info:
            p_type = p_info["problem_type"]
            badge_cls = "status-badge-green" if "Classification" in p_type else "status-badge"
            st.markdown(f"Task: <span class='{badge_cls}'>{p_type}</span>", unsafe_allow_html=True)
            if p_info.get("is_imbalanced"):
                st.markdown("<span class='status-badge-amber'>⚠️ Class Imbalance Detected</span>", unsafe_allow_html=True)

    st.divider()
    
    # GenAI Settings in Sidebar
    st.markdown("### 🤖 GenAI Agent Config")
    ai_provider = st.selectbox("LLM Provider:", ["auto (Built-in + API)", "gemini", "openai", "ollama", "builtin"], index=0)
    api_key_input = st.text_input("API Key (Optional / Built-in Fallback Active):", type="password", placeholder="AIza... or sk-...")
    if api_key_input:
        if "AIza" in api_key_input:
            os.environ["GEMINI_API_KEY"] = api_key_input
        elif api_key_input.startswith("sk-"):
            os.environ["OPENAI_API_KEY"] = api_key_input

# -------------------------------------------------------------
# Main Dashboard Application Area
# -------------------------------------------------------------
st.title(f"{APP_NAME}")
st.caption(f"{APP_TAGLINE} — Pair programming with Surya Prakash")

if st.session_state.df_raw is None:
    # Empty State Welcome Hero & Central Upload Zone
    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(0,240,255,0.08), rgba(59,130,246,0.08)); border: 2px dashed #00f0ff; border-radius: 16px; padding: 30px; text-align: center; margin: 20px 0;">
        <h2 style="color:#00f0ff; margin-bottom:8px;">📂 Upload Your Dataset to Begin</h2>
        <p style="color:#94a3b8; font-size:15px;">Drag and drop your <b>CSV</b>, <b>Excel (.xlsx, .xls)</b>, or <b>Parquet</b> file below to start automatic analysis, EDA, AutoML, and GenAI reporting.</p>
    </div>
    """, unsafe_allow_html=True)
    
    main_uploaded_file = st.file_uploader(
        "Upload dataset (.csv, .xlsx, .xls):",
        type=["csv", "xlsx", "xls", "parquet"],
        key="main_file_uploader",
        help="Upload CSV or Excel dataset up to 100MB."
    )
    
    if main_uploaded_file is not None:
        try:
            df_loaded, loaded_metadata = DataLoader.load_file(main_uploaded_file, main_uploaded_file.name)
            st.session_state.df_raw = df_loaded.copy()
            st.session_state.df_cleaned = df_loaded.copy()
            st.session_state.metadata = loaded_metadata
            st.session_state.profile = DataProfiler.profile_dataset(df_loaded)
            
            cand, conf = ProblemDetector.detect_target_candidate(df_loaded)
            st.session_state.target_col = cand
            st.session_state.problem_info = ProblemDetector.classify_problem_type(df_loaded, cand)
            st.rerun()
        except Exception as e:
            st.error(f"Error loading uploaded file: {e}")
            
    st.markdown("#### ⚡ Or Quick-Start with a Built-in Sample Dataset:")
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        if st.button("🏢 Load Sample: Telco Customer Churn (Classification)"):
            sample_path = SAMPLE_DATA_DIR / "customer_churn.csv"
            if not sample_path.exists():
                create_and_save_samples()
            df_loaded, loaded_metadata = DataLoader.load_file(sample_path)
            st.session_state.df_raw = df_loaded.copy()
            st.session_state.df_cleaned = df_loaded.copy()
            st.session_state.metadata = loaded_metadata
            st.session_state.profile = DataProfiler.profile_dataset(df_loaded)
            
            cand, conf = ProblemDetector.detect_target_candidate(df_loaded)
            st.session_state.target_col = cand
            st.session_state.problem_info = ProblemDetector.classify_problem_type(df_loaded, cand)
            st.rerun()
            
    with col_s2:
        if st.button("🏡 Load Sample: California Housing Prices (Regression)"):
            sample_path = SAMPLE_DATA_DIR / "housing_prices.csv"
            if not sample_path.exists():
                create_and_save_samples()
            df_loaded, loaded_metadata = DataLoader.load_file(sample_path)
            st.session_state.df_raw = df_loaded.copy()
            st.session_state.df_cleaned = df_loaded.copy()
            st.session_state.metadata = loaded_metadata
            st.session_state.profile = DataProfiler.profile_dataset(df_loaded)
            
            cand, conf = ProblemDetector.detect_target_candidate(df_loaded)
            st.session_state.target_col = cand
            st.session_state.problem_info = ProblemDetector.classify_problem_type(df_loaded, cand)
            st.rerun()
            
    st.divider()
    
    col_demo1, col_demo2 = st.columns(2)
    with col_demo1:
        st.markdown("""
        ### 🌟 What this Autonomous Agent Does:
        - 🔍 **Instant Data Profiling & Quality Audit**: Missing values %, skewness, cardinalities, health score.
        - 🧹 **Smart Automated Data Cleaning**: Outlier handling (IQR, Z-Score, Isolation Forest), domain anomaly detection.
        - 📈 **Automated EDA & 3D Visualizer**: Distributions, bivariates, correlation heatmaps, 3D PCA manifold projection.
        - ⚙️ **Feature Engineering & Selection**: Datetime decomposition, binning, Mutual Info & Tree Gain rankings.
        """)
    with col_demo2:
        st.markdown("""
        ### 🤖 Intelligent Machine Learning & GenAI:
        - 🏆 **AutoML Model Arena**: Benchmarks Logistic Regression, Random Forest, XGBoost, LightGBM, Extra Trees, etc.
        - 🔍 **Explainable AI (XAI)**: SHAP summary plots, decision boundary impact, and feature weights.
        - 🔮 **What-If Prediction Sandbox**: Live sliders, prediction probability gauges, batch CSV scoring.
        - 💬 **Natural Language Chat**: Talk directly with your dataset and generate full executive PDF/HTML reports!
        """)
    st.stop()

# Data is loaded: Render High-Level KPI Header
df_current = st.session_state.df_cleaned if st.session_state.df_cleaned is not None else (st.session_state.df_raw if st.session_state.df_raw is not None else pd.DataFrame())
profile = st.session_state.profile or {
    "total_rows": 0, "total_columns": 0, "quality_score": 100,
    "memory_usage_formatted": "0 B", "quality_issues": [], "column_table": pd.DataFrame(),
    "numerical_summary": pd.DataFrame(), "categorical_summary": pd.DataFrame(),
    "missing_pct": 0, "duplicate_rows": 0
}
p_info = st.session_state.problem_info or {"problem_type": "AutoML Task"}

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
with kpi1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Observations</div>
        <div class="metric-val">{profile['total_rows']:,}</div>
    </div>
    """, unsafe_allow_html=True)
with kpi2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Total Features</div>
        <div class="metric-val">{profile['total_columns']}</div>
    </div>
    """, unsafe_allow_html=True)
with kpi3:
    q_score = profile['quality_score']
    q_color = "#00ff88" if q_score >= 80 else ("#ffb703" if q_score >= 60 else "#ff007f")
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Data Quality</div>
        <div class="metric-val" style="color:{q_color};">{q_score}/100</div>
    </div>
    """, unsafe_allow_html=True)
with kpi4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Memory Footprint</div>
        <div class="metric-val" style="font-size:22px;">{profile['memory_usage_formatted']}</div>
    </div>
    """, unsafe_allow_html=True)
with kpi5:
    p_type_short = p_info["problem_type"].split()[0] if p_info else "ML"
    target_display = st.session_state.target_col if st.session_state.target_col else "None"
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Target: {target_display}</div>
        <div class="metric-val" style="font-size:22px; color:#00f0ff;">{p_type_short}</div>
    </div>
    """, unsafe_allow_html=True)

# -------------------------------------------------------------
# Global Target Variable & Task Setup Bar
# -------------------------------------------------------------
with st.expander("🎯 **Target Variable & Task Configuration (Click to Enable / Switch Target)**", expanded=True):
    col_tb1, col_tb2, col_tb3 = st.columns([1.2, 2.5, 1.8])
    with col_tb1:
        target_enabled = st.checkbox("Enable Target Variable", value=(st.session_state.target_col is not None), key="global_target_enabled")
        
    with col_tb2:
        all_cols = list(df_current.columns) if not df_current.empty else []
        if target_enabled and all_cols:
            def_idx = all_cols.index(st.session_state.target_col) if st.session_state.target_col in all_cols else len(all_cols) - 1
            new_target = st.selectbox(
                "Choose Target Column to Predict / Analyze:",
                all_cols,
                index=def_idx,
                key="global_target_selector"
            )
            if new_target != st.session_state.target_col:
                st.session_state.target_col = new_target
                st.session_state.problem_info = ProblemDetector.classify_problem_type(df_current, new_target)
                st.session_state.automl_results = None
                st.session_state.top_features_df = None
                st.session_state.feature_fig = None
                st.rerun()
        else:
            if not target_enabled and st.session_state.target_col is not None:
                st.session_state.target_col = None
                st.session_state.problem_info = {"problem_type": "Unsupervised / Exploratory Analysis"}
                st.rerun()
            st.info("Unsupervised / EDA mode active (No target designated).")

    with col_tb3:
        if st.session_state.target_col:
            p_type_label = st.session_state.problem_info["problem_type"] if st.session_state.problem_info else "Supervised Learning"
            badge_type = "status-badge-green" if "Classification" in p_type_label else "status-badge"
            st.markdown(f"""
            <div style="padding-top:10px;">
                <span class="{badge_type}">{p_type_label}</span>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="padding-top:10px;">
                <span class="status-badge">Unsupervised Mode</span>
            </div>
            """, unsafe_allow_html=True)

st.write("")

# -------------------------------------------------------------
# Main Navigation Tabs (8 Feature Hubs)
# -------------------------------------------------------------
tab_profile, tab_clean, tab_eda, tab_features, tab_automl, tab_xai, tab_predict, tab_chat = st.tabs([
    "📊 Data Profile & Quality",
    "🧹 Data Cleaning & Preprocessing",
    "📈 Automated EDA & 3D Visuals",
    "⚙️ Feature Engineering & Selection",
    "🤖 AutoML Arena & Comparison",
    "🔍 Explainability & SHAP",
    "🔮 What-If Prediction Sandbox",
    "💬 AI Agent Chat & Executive Report"
])

# =============================================================
# TAB 1: DATA PROFILER & QUALITY AUDIT
# =============================================================
with tab_profile:
    st.subheader("🔍 Automated Dataset Profiling & Health Inspection")
    
    col_t1, col_t2 = st.columns([3, 2])
    with col_t1:
        st.markdown("#### 📋 Granular Feature Attribute Classification")
        st.dataframe(profile["column_table"], use_container_width=True, height=280)
        
    with col_t2:
        st.markdown("#### 🛡️ Data Quality & Hygiene Issues")
        if profile["quality_issues"]:
            for issue in profile["quality_issues"]:
                sev = issue["severity"]
                icon = "🚨" if sev == "CRITICAL" else ("⚠️" if sev == "WARNING" else "ℹ️")
                st.markdown(f"{icon} **[{sev}]**: {issue['message']}")
        else:
            st.success("🎉 No significant quality issues detected! Dataset is clean and balanced.")
            
        # Target Distribution Preview
        if st.session_state.target_col:
            st.markdown("#### 🎯 Target Variable Distribution")
            fig_target = AdvancedVisualizer.plot_target_distribution(df_current, st.session_state.target_col)
            st.plotly_chart(fig_target, use_container_width=True)

    st.divider()
    
    col_stat1, col_stat2 = st.columns(2)
    with col_stat1:
        st.markdown("#### 🔢 Numerical Statistics & Outliers Summary")
        if not profile["numerical_summary"].empty:
            st.dataframe(profile["numerical_summary"], use_container_width=True)
        else:
            st.info("No numerical columns found.")
            
    with col_stat2:
        st.markdown("#### 🔤 Categorical Frequency & Cardinality Summary")
        if not profile["categorical_summary"].empty:
            st.dataframe(profile["categorical_summary"], use_container_width=True)
        else:
            st.info("No categorical columns found.")

# =============================================================
# TAB 2: DATA CLEANING & PREPROCESSING
# =============================================================
with tab_clean:
    st.subheader("🧹 Automated & Interactive Data Cleaning Studio")
    
    col_c1, col_c2, col_c3 = st.columns(3)
    with col_c1:
        num_impute = st.selectbox("Numerical Imputation Strategy:", ["median", "mean", "zero", "mode"], index=0)
    with col_c2:
        cat_impute = st.selectbox("Categorical Imputation Strategy:", ["mode", "constant"], index=0)
    with col_c3:
        outlier_method = st.selectbox(
            "Outlier Mitigation Strategy:",
            ["none", "iqr_clip", "iqr_drop", "isolation_forest"],
            format_func=lambda x: {
                "none": "Keep all values (None)",
                "iqr_clip": "Clip at IQR bounds [Q1-1.5*IQR, Q3+1.5*IQR]",
                "iqr_drop": "Filter & drop IQR outliers",
                "isolation_forest": "Filter Isolation Forest multi-variate anomalies"
            }[x]
        )
        
    drop_dupes = st.checkbox("Automatically remove exact duplicate rows", value=True)
    
    if st.button("🚀 Apply Cleaning & Imputation Pipeline"):
        data_to_clean = st.session_state.df_raw if st.session_state.df_raw is not None else df_current
        if data_to_clean is not None and not data_to_clean.empty:
            cleaned_df, changelog, audit_stats = DataCleaner.clean_dataset(
                data_to_clean,
                num_impute_strategy=num_impute,
                cat_impute_strategy=cat_impute,
                drop_duplicates=drop_dupes,
                outlier_strategy=outlier_method
            )
            st.session_state.df_cleaned = cleaned_df
            st.session_state.profile = DataProfiler.profile_dataset(cleaned_df)
            st.success(f"Cleaned dataset updated: {audit_stats['cleaned_shape'][0]} rows, {audit_stats['cleaned_shape'][1]} columns remaining.")
            
            st.markdown("#### 📜 Cleaning Action Changelog")
            for log in changelog:
                st.markdown(f"- ✅ {log}")
        else:
            st.warning("⚠️ No dataset loaded to clean. Please upload or select a dataset.")

    st.divider()
    
    # Domain Invalid Bounds Check
    invalid_warnings = DataCleaner.detect_invalid_values(df_current)
    if invalid_warnings:
        st.markdown("#### ⚠️ Domain Bounds Flags")
        for w in invalid_warnings:
            st.warning(f"**{w['column']}**: {w['issue']}")
    else:
        st.info("No invalid negative bounds or abnormal percentage values found.")
        
    st.markdown("#### 👁️ Cleaned Dataset Preview")
    st.dataframe(df_current.head(10), use_container_width=True)

# =============================================================
# TAB 3: EXPLORATORY DATA ANALYSIS & 3D VISUALS
# =============================================================
with tab_eda:
    st.subheader("📈 Automated Exploratory Data Analysis & 3D Manifolds")
    
    eda_sub1, eda_sub2, eda_sub3, eda_sub4 = st.tabs([
        "📊 Univariate Distributions",
        "🔀 Bivariate & Target Interactions",
        "🔗 Correlation Heatmap & Collinearity",
        "🌐 Interactive 3D PCA Feature Space"
    ])
    
    with eda_sub1:
        col_u1, col_u2 = st.columns([1, 3])
        with col_u1:
            sel_feature = st.selectbox("Select Feature to Inspect:", df_current.columns) if not df_current.empty else None
        with col_u2:
            if sel_feature and sel_feature in df_current.columns:
                if pd.api.types.is_numeric_dtype(df_current[sel_feature]):
                    fig_uni = UnivariateEDA.plot_numerical_distribution(df_current, sel_feature)
                    st.plotly_chart(fig_uni, use_container_width=True)
                else:
                    fig_uni = UnivariateEDA.plot_categorical_frequency(df_current, sel_feature)
                    st.plotly_chart(fig_uni, use_container_width=True)

    with eda_sub2:
        if st.session_state.target_col:
            avail_feats = [c for c in df_current.columns if c != st.session_state.target_col]
            if avail_feats:
                sel_biv = st.selectbox("Select Feature vs Target:", avail_feats)
                is_target_cat = "Classification" in p_info["problem_type"]
                fig_biv = BivariateEDA.plot_feature_vs_target(
                    df_current, sel_biv, st.session_state.target_col, is_target_cat
                )
                st.plotly_chart(fig_biv, use_container_width=True)
        else:
            st.info("Please designate a target column in the sidebar.")

    with eda_sub3:
        corr_matrix, corr_pairs = CorrelationEDA.compute_correlations(df_current)
        if not corr_matrix.empty:
            col_cr1, col_cr2 = st.columns([3, 2])
            with col_cr1:
                fig_corr = CorrelationEDA.plot_correlation_heatmap(corr_matrix)
                st.plotly_chart(fig_corr, use_container_width=True)
            with col_cr2:
                st.markdown("#### 🔍 Highest Correlated Pairs")
                if corr_pairs:
                    st.dataframe(pd.DataFrame(corr_pairs).head(12), use_container_width=True)
                else:
                    st.info("No numerical feature pairs available.")
        else:
            st.info("Need at least two numerical columns for correlation analysis.")

    with eda_sub4:
        st.markdown("### 🌐 3D Interactive Manifold & Multi-Dimensional Visualizer Studio")
        st.caption("Rotate, zoom, and explore high-dimensional data topologies rendered in interactive WebGL 3D space.")
        
        mode_3d = st.radio(
            "Select 3D Visualization Engine:",
            [
                "🌐 3D PCA Manifold Projection",
                "🧬 3D t-SNE Non-Linear Embedding",
                "⚡ 3D Continuous Response Surface Mesh",
                "🔮 3D Custom Bubble / Scatter Matrix (5D)",
                "🪐 3D Topological Clustering & Centroids"
            ],
            horizontal=True,
            key="studio_3d_mode_select"
        )
        
        num_avail = df_current.select_dtypes(include=[np.number]).columns.tolist()
        all_avail = list(df_current.columns)
        
        if mode_3d == "🌐 3D PCA Manifold Projection":
            st.markdown("#### 🌐 3D Principal Component Analysis (PCA)")
            st.markdown("Decomposes high-dimensional feature variances into orthogonal 3D spatial axes.")
            fig_3d = AdvancedVisualizer.plot_3d_pca_projection(df_current, st.session_state.target_col)
            st.plotly_chart(fig_3d, use_container_width=True)
            
        elif mode_3d == "🧬 3D t-SNE Non-Linear Embedding":
            st.markdown("#### 🧬 3D t-Distributed Stochastic Neighbor Embedding (t-SNE)")
            st.markdown("Preserves local neighborhood topologies to unveil non-linear manifold clusters.")
            fig_tsne = AdvancedVisualizer.plot_3d_tsne_manifold(df_current, st.session_state.target_col)
            st.plotly_chart(fig_tsne, use_container_width=True)
            
        elif mode_3d == "⚡ 3D Continuous Response Surface Mesh":
            st.markdown("#### ⚡ 3D Interactive Polynomial Response Surface ($Z = f(X, Y)$)")
            st.markdown("Fits a smooth mathematical 3D mesh connecting two independent predictor variables with a response variable.")
            if len(num_avail) >= 3:
                col_sfc1, col_sfc2, col_sfc3 = st.columns(3)
                with col_sfc1:
                    sfc_x = st.selectbox("X-Axis Feature:", num_avail, index=0, key="sfc_x_sel")
                with col_sfc2:
                    sfc_y = st.selectbox("Y-Axis Feature:", num_avail, index=min(1, len(num_avail)-1), key="sfc_y_sel")
                with col_sfc3:
                    def_z = num_avail.index(st.session_state.target_col) if st.session_state.target_col in num_avail else len(num_avail)-1
                    sfc_z = st.selectbox("Z-Axis (Response / Target):", num_avail, index=def_z, key="sfc_z_sel")
                    
                fig_sfc = AdvancedVisualizer.plot_3d_surface_manifold(df_current, sfc_x, sfc_y, sfc_z)
                st.plotly_chart(fig_sfc, use_container_width=True)
            else:
                st.warning("⚠️ Need at least 3 numerical columns to render 3D Response Surface.")
                
        elif mode_3d == "🔮 3D Custom Bubble / Scatter Matrix (5D)":
            st.markdown("#### 🔮 5-Dimensional Cartesian Bubble Explorer ($X, Y, Z, \\text{Color}, \\text{Size}$)")
            st.markdown("Map any dataset attributes directly to 3D spatial coordinates, particle hues, and bubble volumes.")
            if len(num_avail) >= 3:
                col_cst1, col_cst2, col_cst3, col_cst4, col_cst5 = st.columns(5)
                with col_cst1:
                    cst_x = st.selectbox("X Coordinate:", num_avail, index=0, key="cst_x_sel")
                with col_cst2:
                    cst_y = st.selectbox("Y Coordinate:", num_avail, index=min(1, len(num_avail)-1), key="cst_y_sel")
                with col_cst3:
                    cst_z = st.selectbox("Z Coordinate:", num_avail, index=min(2, len(num_avail)-1), key="cst_z_sel")
                with col_cst4:
                    color_options = ["None"] + all_avail
                    def_col = color_options.index(st.session_state.target_col) if st.session_state.target_col in color_options else 0
                    cst_color = st.selectbox("Color Hue (4th Dim):", color_options, index=def_col, key="cst_color_sel")
                    cst_color_val = cst_color if cst_color != "None" else None
                with col_cst5:
                    size_options = ["None"] + num_avail
                    cst_size = st.selectbox("Bubble Size (5th Dim):", size_options, index=0, key="cst_size_sel")
                    cst_size_val = cst_size if cst_size != "None" else None
                    
                fig_cst = AdvancedVisualizer.plot_3d_custom_scatter(
                    df_current, cst_x, cst_y, cst_z, color_col=cst_color_val, size_col=cst_size_val
                )
                st.plotly_chart(fig_cst, use_container_width=True)
            else:
                st.warning("⚠️ Need at least 3 numerical features for 3D Custom Scatter.")
                
        elif mode_3d == "🪐 3D Topological Clustering & Centroids":
            st.markdown("#### 🪐 3D K-Means Spatial Clusters & Centroid Diamonds")
            st.markdown("Partitions multi-dimensional data into spatial clusters with computed 3D centroid vectors.")
            if len(num_avail) >= 3:
                k_val = st.slider("Select Number of Clusters (K):", min_value=2, max_value=8, value=3, key="k_3d_slider")
                fig_cls = AdvancedVisualizer.plot_3d_cluster_hulls(df_current, n_clusters=k_val)
                st.plotly_chart(fig_cls, use_container_width=True)
            else:
                st.warning("⚠️ Need at least 3 numerical features for 3D Cluster Geometry.")

# =============================================================
# TAB 4: FEATURE ENGINEERING & SELECTION
# =============================================================
with tab_features:
    st.subheader("⚙️ Automated Feature Engineering & Selection")
    
    col_f_tgt1, col_f_tgt2 = st.columns([2, 1])
    with col_f_tgt1:
        all_avail_cols = list(df_current.columns)
        def_idx = all_avail_cols.index(st.session_state.target_col) if st.session_state.target_col in all_avail_cols else (len(all_avail_cols) - 1 if all_avail_cols else 0)
        sel_feat_target = st.selectbox(
            "🎯 Target Variable to Rank Features Against:",
            all_avail_cols,
            index=def_idx,
            key="tab_features_target_select",
            help="Choose the target variable to compute feature importance rankings."
        ) if all_avail_cols else None
        if sel_feat_target and sel_feat_target != st.session_state.target_col:
            st.session_state.target_col = sel_feat_target
            st.session_state.problem_info = ProblemDetector.classify_problem_type(df_current, sel_feat_target)
            st.session_state.automl_results = None
            st.session_state.top_features_df = None
            st.session_state.feature_fig = None
            
    with col_f_tgt2:
        task_label = st.session_state.problem_info["problem_type"] if st.session_state.problem_info else "AutoML Task"
        st.markdown(f"""
        <div class="metric-card" style="padding:14px; margin-top:5px;">
            <div class="metric-title">Target Problem</div>
            <div class="metric-val" style="font-size:18px; color:#00f0ff;">{task_label}</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    
    col_fe1, col_fe2 = st.columns(2)
    with col_fe1:
        st.markdown("#### 🛠️ Automated Feature Synthesis")
        st.markdown("""
        - 📅 **Datetime Decomposition**: Automatically extracts Year, Month, Day, DayOfWeek, IsWeekend, Quarter.
        - 📝 **NLP / Text Heuristics**: Character lengths, word counts, and token counts for text columns.
        - 📊 **Numerical Binning**: Age groups, income quartiles.
        - 🧹 **Identifier Removal**: Automatic dropping of non-predictive CustomerID/UUID columns.
        """)
        
    with col_fe2:
        st.markdown("#### 🎯 Feature Importance Ranking Engine")
        st.markdown("""
        - 🧮 **Mutual Information**: Quantifies non-linear dependency with target variable.
        - 🌳 **Tree-Based Gini Gain Importance**: Measures split contribution across Random Forest ensembles.
        - ⚖️ **Composite Importance Ranking**: Normalized combined metric for maximum stability.
        """)

    if st.button("⚡ Run Feature Synthesis & Preprocessing Pipeline"):
        with st.spinner("Engineering features & encoding variables..."):
            df_eng, eng_logs = FeatureEngineer.auto_engineer_features(df_current, target_col=st.session_state.target_col)
            
            prep = FeaturePreprocessor(scaling_method="standard")
            X_trans, y_arr, feat_names = prep.fit_transform(df_eng, st.session_state.target_col)
            
            st.session_state.preprocessor = prep
            
            # Compute Feature Selection Ranking
            is_classif = "Classification" in p_info["problem_type"]
            ranking_df, feat_fig = FeatureSelector.rank_features(X_trans, y_arr, is_classif, top_k=15)
            
            st.session_state.top_features_df = ranking_df
            st.session_state.feature_fig = feat_fig
            
            st.success(f"Feature processing complete! Synthesized {len(feat_names)} model-ready features.")
            
    if st.session_state.feature_fig is not None and st.session_state.top_features_df is not None:
        st.divider()
        col_ff1, col_ff2 = st.columns([3, 2])
        with col_ff1:
            st.plotly_chart(st.session_state.feature_fig, use_container_width=True)
        with col_ff2:
            st.markdown("#### 🏆 Feature Importance Scorecard")
            if not st.session_state.top_features_df.empty:
                st.dataframe(st.session_state.top_features_df.head(15), use_container_width=True)

# =============================================================
# TAB 5: AUTOML ARENA & MODEL COMPARISON
# =============================================================
with tab_automl:
    st.subheader("🤖 AutoML Model Arena & Algorithm Tournament")
    
    col_tgt1, col_tgt2 = st.columns([2, 1])
    with col_tgt1:
        all_avail_cols = list(df_current.columns)
        def_idx = all_avail_cols.index(st.session_state.target_col) if st.session_state.target_col in all_avail_cols else (len(all_avail_cols) - 1 if all_avail_cols else 0)
        sel_automl_target = st.selectbox(
            "🎯 Target Variable to Predict:",
            all_avail_cols,
            index=def_idx,
            key="tab_automl_target_select",
            help="Choose the target variable to train and optimize machine learning models for."
        ) if all_avail_cols else None
        if sel_automl_target and sel_automl_target != st.session_state.target_col:
            st.session_state.target_col = sel_automl_target
            st.session_state.problem_info = ProblemDetector.classify_problem_type(df_current, sel_automl_target)
            st.session_state.automl_results = None
            st.session_state.top_features_df = None
            st.session_state.feature_fig = None
            
    with col_tgt2:
        task_label = st.session_state.problem_info["problem_type"] if st.session_state.problem_info else "AutoML Task"
        st.markdown(f"""
        <div class="metric-card" style="padding:14px; margin-top:5px;">
            <div class="metric-title">AutoML Task Type</div>
            <div class="metric-val" style="font-size:18px; color:#00f0ff;">{task_label}</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    
    col_am1, col_am2, col_am3 = st.columns(3)
    with col_am1:
        test_size = st.slider("Holdout Test Split Ratio:", 0.10, 0.40, 0.20, 0.05)
    with col_am2:
        cv_folds = st.slider("Cross-Validation Folds:", 2, 10, 5, 1)
    with col_am3:
        enable_tuning = st.checkbox("Auto-Tune Hyperparameters for Champion Model", value=True)
        
    if st.button("🔥 Launch AutoML Tournament"):
        with st.spinner("Training and comparing candidate models across cross-validation folds..."):
            # Ensure preprocessor is fitted
            df_eng, _ = FeatureEngineer.auto_engineer_features(df_current, target_col=st.session_state.target_col)
            prep = FeaturePreprocessor(scaling_method="standard")
            X_trans, y_arr, feat_names = prep.fit_transform(df_eng, st.session_state.target_col)
            
            if X_trans.empty or y_arr is None or len(y_arr) == 0:
                st.error("⚠️ Cannot train models: No valid feature samples or target values found. Please ensure the target column contains valid data.")
                st.stop()
                
            st.session_state.preprocessor = prep
            
            # Feature Selection
            is_classif = "Classification" in p_info["problem_type"]
            ranking_df, feat_fig = FeatureSelector.rank_features(X_trans, y_arr, is_classif)
            st.session_state.top_features_df = ranking_df
            st.session_state.feature_fig = feat_fig
            
            if is_classif:
                results = ClassificationArena.run_arena(
                    X_trans, y_arr, test_size=test_size, cv_folds=cv_folds
                )
            else:
                results = RegressionArena.run_arena(
                    X_trans, y_arr, test_size=test_size, cv_folds=cv_folds
                )
                
            # Optional Hyperparameter Tuning for Best Model
            if enable_tuning and results["best_model"] is not None:
                tuned_model, best_params, best_score = HyperparameterTuner.tune_model(
                    results["best_model_name"], results["best_model"],
                    results["X_train"], results["y_train"], is_classif
                )
                results["best_model"] = tuned_model
                results["best_params"] = best_params
                
            st.session_state.automl_results = results
            st.success(f"AutoML Tournament Complete! Winning Champion Model: **{results['best_model_name']}**")

    # Render Leaderboard
    if st.session_state.automl_results is not None:
        res = st.session_state.automl_results
        leaderboard = res["leaderboard"]
        
        st.markdown(f"### 🏆 Leaderboard Benchmark: Champion is **{res['best_model_name']}**")
        st.dataframe(
            leaderboard.style.highlight_max(subset=[c for c in leaderboard.columns if c in ["F1-Score", "Accuracy", "ROC-AUC", "R² Score", "CV F1 (Mean)", "CV R² (Mean)"]], color="#1e3a8a"),
            use_container_width=True
        )
        
        # Leaderboard Bar Chart
        metric_to_plot = "F1-Score" if "F1-Score" in leaderboard.columns else "R² Score"
        fig_lead = px.bar(
            leaderboard,
            x="Model",
            y=metric_to_plot,
            color=metric_to_plot,
            title=f"<b>Model Performance Comparison ({metric_to_plot})</b>",
            color_continuous_scale="Viridis",
            text=metric_to_plot
        )
        fig_lead.update_traces(texttemplate='%{text:.3f}', textposition='outside')
        fig_lead.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(11, 14, 20, 0.8)",
            plot_bgcolor="rgba(18, 24, 38, 0.5)",
            font=dict(family="Inter, sans-serif", color="#e2e8f0"),
            title_font=dict(size=16, color="#00f0ff")
        )
        st.plotly_chart(fig_lead, use_container_width=True)

# =============================================================
# TAB 6: MODEL EXPLAINABILITY & SHAP
# =============================================================
with tab_xai:
    st.subheader("🔍 Explainable AI (XAI) & Decision Interpretability")
    
    if st.session_state.automl_results is None:
        st.info("Please run the AutoML tournament in the 'AutoML Arena' tab first.")
    else:
        res = st.session_state.automl_results
        best_model = res["best_model"]
        best_name = res["best_model_name"]
        is_classif = "Classification" in p_info["problem_type"]
        
        col_x1, col_x2 = st.columns([3, 2])
        with col_x1:
            imp_df, fig_shap, narrative = ModelExplainer.explain_model(
                best_model, res["X_test"], res["y_test"], is_classif
            )
            st.plotly_chart(fig_shap, use_container_width=True)
            
        with col_x2:
            st.markdown("#### 🧠 Decision Logic Analysis")
            st.markdown(narrative, unsafe_allow_html=True)
            st.divider()
            
            # Confusion Matrix or Residuals
            if is_classif:
                cm = res["evaluation_details"][best_name]["confusion_matrix"]
                class_names = [str(c) for c in np.unique(res["y_test"])]
                fig_cm = ClassificationArena.plot_confusion_matrix(cm, class_names, best_name)
                st.plotly_chart(fig_cm, use_container_width=True)
            else:
                residuals = res["evaluation_details"][best_name]["residuals"]
                fig_res = RegressionArena.plot_residuals(residuals, best_name)
                st.plotly_chart(fig_res, use_container_width=True)

# =============================================================
# TAB 7: WHAT-IF PREDICTION SANDBOX
# =============================================================
with tab_predict:
    st.subheader("🔮 Interactive What-If Prediction Sandbox & Inference Engine")
    
    if st.session_state.automl_results is None or st.session_state.preprocessor is None:
        st.info("Train a model in the 'AutoML Arena' tab to unlock the interactive prediction sandbox.")
    else:
        res = st.session_state.automl_results
        best_model = res["best_model"]
        prep = st.session_state.preprocessor
        is_classif = "Classification" in p_info["problem_type"]
        target_classes = p_info.get("classes")
        
        pred_sub1, pred_sub2, pred_sub3 = st.tabs([
            "🎛️ Single Observation Predictor",
            "📑 Batch CSV Inference",
            "💾 Model Artifact Export (.pkl)"
        ])
        
        with pred_sub1:
            st.markdown("#### Adjust feature values to test real-time predictions:")
            
            # Dynamically generate input fields for original features
            orig_features = [c for c in df_current.columns if c != st.session_state.target_col]
            input_data = {}
            
            cols_grid = st.columns(3)
            for i, feat in enumerate(orig_features[:15]):  # limit to top 15 for clean UI
                col_target = cols_grid[i % 3]
                s = df_current[feat].dropna()
                
                with col_target:
                    if pd.api.types.is_numeric_dtype(s):
                        min_v = float(s.min())
                        max_v = float(s.max())
                        default_v = float(s.median())
                        if min_v == max_v:
                            max_v = min_v + 1.0
                        input_data[feat] = st.slider(f"{feat}", min_v, max_v, default_v)
                    else:
                        unique_opts = [str(u) for u in s.unique()]
                        input_data[feat] = st.selectbox(f"{feat}", unique_opts)
                        
            if st.button("🎯 Calculate Prediction"):
                pred_out = PredictionEngine.predict_single_instance(
                    best_model, prep, input_data, is_classif, target_classes
                )
                
                st.markdown("---")
                col_pr1, col_pr2 = st.columns(2)
                with col_pr1:
                    st.markdown(f"""
                    <div class="metric-card" style="text-align:center; padding:30px;">
                        <div class="metric-title">Predicted {st.session_state.target_col}</div>
                        <div class="metric-val" style="font-size:36px; color:#00f0ff;">
                            {pred_out['prediction_label']}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                with col_pr2:
                    if pred_out.get("gauge_fig") is not None:
                        st.plotly_chart(pred_out["gauge_fig"], use_container_width=True)
                    else:
                        st.info("Continuous regression value calculated.")

        with pred_sub2:
            st.markdown("#### Upload unlabelled CSV to generate batch predictions:")
            batch_file = st.file_uploader("Upload CSV for Batch Scoring:", type=["csv"], key="batch_csv")
            if batch_file is not None:
                df_batch_raw = pd.read_csv(batch_file)
                df_scored = PredictionEngine.batch_predict(
                    best_model, prep, df_batch_raw, is_classif, target_classes
                )
                st.dataframe(df_scored.head(10), use_container_width=True)
                
                csv_bytes = df_scored.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "📥 Download Scored CSV Dataset",
                    data=csv_bytes,
                    file_name="ai_scored_predictions.csv",
                    mime="text/csv"
                )

        with pred_sub3:
            st.markdown("#### 📦 Export Serialized Pipeline Package (.pkl)")
            st.caption("Download the trained model, fitted encoders, scalers, and metadata for direct production API deployment.")
            
            pkg_bytes = PredictionEngine.export_model_package(
                best_model, prep, {
                    "model_name": res["best_model_name"],
                    "problem_type": p_info["problem_type"],
                    "target_column": st.session_state.target_col
                }
            )
            st.download_button(
                label=f"💾 Download {res['best_model_name']}_Pipeline.pkl",
                data=pkg_bytes,
                file_name=f"{res['best_model_name'].replace(' ', '_').lower()}_pipeline.pkl",
                mime="application/octet-stream"
            )

# =============================================================
# TAB 8: AI AGENT CHAT & EXECUTIVE REPORT GENERATOR
# =============================================================
with tab_chat:
    st.subheader("💬 AI Principal Data Scientist Agent & Strategic Advisor")
    
    agent = AIDataScientistAgent(provider=ai_provider, api_key=api_key_input)
    
    top_feat_list = (
        st.session_state.top_features_df["Feature"].tolist()
        if (st.session_state.top_features_df is not None and "Feature" in st.session_state.top_features_df.columns)
        else []
    )
    best_m_name = st.session_state.automl_results["best_model_name"] if st.session_state.automl_results else "Pending AutoML"
    best_m_score = str(st.session_state.automl_results["leaderboard"].iloc[0].to_dict()) if (st.session_state.automl_results is not None and not st.session_state.automl_results.get("leaderboard", pd.DataFrame()).empty) else "N/A"
    
    pipeline_ctx = {
        "dataset_name": st.session_state.metadata.get("filename", "Dataset"),
        "total_rows": profile["total_rows"],
        "total_cols": profile["total_columns"],
        "target_col": st.session_state.target_col,
        "problem_type": p_info["problem_type"] if p_info else "ML",
        "quality_score": profile["quality_score"],
        "missing_pct": profile["missing_pct"],
        "duplicate_rows": profile["duplicate_rows"],
        "best_model_name": best_m_name,
        "best_metric": best_m_score,
        "top_features": top_feat_list[:5],
        "eda_insights": InsightsEngine.generate_eda_insights(profile, [], st.session_state.target_col),
        "leaderboard_df": st.session_state.automl_results["leaderboard"] if st.session_state.automl_results else pd.DataFrame(),
        "top_features_df": st.session_state.top_features_df if st.session_state.top_features_df is not None else pd.DataFrame()
    }
    
    col_rep1, col_rep2 = st.columns([1, 1])
    with col_rep1:
        if st.button("📄 Generate Full Executive Analysis"):
            with st.spinner("Synthesizing strategic findings and mathematical insights..."):
                exec_summary = agent.generate_executive_summary(pipeline_ctx)
                st.session_state.executive_summary = exec_summary
                
    if st.session_state.executive_summary:
        st.markdown("### 📌 Executive Summary & Action Plan")
        st.markdown(st.session_state.executive_summary)
        
        pipeline_ctx["executive_summary"] = st.session_state.executive_summary
        
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            html_rep = ExecutiveReportGenerator.generate_html_report(pipeline_ctx)
            st.download_button(
                "📥 Download Standalone HTML Executive Report",
                data=html_rep,
                file_name="AI_Data_Scientist_Executive_Report.html",
                mime="text/html"
            )
        with col_d2:
            try:
                pdf_rep = ExecutiveReportGenerator.generate_pdf_report(pipeline_ctx)
                if pdf_rep is not None:
                    st.download_button(
                        "📥 Download PDF Executive Report",
                        data=pdf_rep,
                        file_name="AI_Data_Scientist_Executive_Report.pdf",
                        mime="application/pdf"
                    )
                else:
                    st.info("💡 Standalone HTML Report ready above (PDF requires reportlab).")
            except Exception as e:
                logger.warning(f"PDF creation note: {e}")

    st.divider()
    
    st.markdown("### 🗣️ Natural Language Chat Interface")
    st.caption("Ask questions about your data: *'What are the key drivers?'*, *'Why did the champion model win?'*, *'What strategic actions should the business take?'*")
    
    # Suggested Quick Prompts
    st.markdown("**Quick Prompts:**")
    qp_cols = st.columns(4)
    with qp_cols[0]:
        if st.button("🎯 Top Drivers?"):
            st.session_state.user_query_preset = "What are the most important feature drivers and why?"
    with qp_cols[1]:
        if st.button("🏆 Champion Model?"):
            st.session_state.user_query_preset = "Explain why the best model won and its reliability."
    with qp_cols[2]:
        if st.button("💼 Business Actions?"):
            st.session_state.user_query_preset = "What strategic actions should the business take based on this data?"
    with qp_cols[3]:
        if st.button("🧹 Data Quality?"):
            st.session_state.user_query_preset = "Give me an audit of data quality and any potential risks."
            
    default_q = st.session_state.get("user_query_preset", "")
    user_query = st.text_input("Enter your question for the AI Agent:", value=default_q, key="chat_input")
    
    if st.button("💬 Ask Agent", key="btn_ask") and user_query:
        with st.spinner("AI Agent analyzing dataset and models..."):
            ans = agent.answer_query(user_query, pipeline_ctx)
            st.session_state.agent_chat.append({"q": user_query, "a": ans})
            
    # Display Chat History
    if st.session_state.agent_chat:
        st.markdown("---")
        for chat in reversed(st.session_state.agent_chat):
            st.markdown(f"**🧑 User:** {chat['q']}")
            st.markdown(f"**🤖 AI Data Scientist:**\n\n{chat['a']}")
            st.markdown("---")
