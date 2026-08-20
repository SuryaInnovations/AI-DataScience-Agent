"""
Automated Pipeline Verification & Unit Tests
Tests every module from data loading to AutoML and report generation.
"""

import sys
import unittest
from pathlib import Path
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.data.sample_generator import generate_customer_churn_dataset, generate_housing_prices_dataset
from src.data.profiler import DataProfiler
from src.data.cleaner import DataCleaner
from src.features.engineering import FeatureEngineer
from src.features.encoding import FeaturePreprocessor
from src.features.selection import FeatureSelector
from src.models.problem_detector import ProblemDetector
from src.models.classification import ClassificationArena
from src.models.regression import RegressionArena
from src.models.prediction import PredictionEngine
from src.models.explainability import ModelExplainer
from src.ai.agent import AIDataScientistAgent
from src.ai.report import ExecutiveReportGenerator

class TestDataScientistPipeline(unittest.TestCase):
    """End-to-End Pipeline Unit Tests."""
    
    def setUp(self):
        self.churn_df = generate_customer_churn_dataset(n_samples=200, random_state=42)
        self.housing_df = generate_housing_prices_dataset(n_samples=200, random_state=42)

    def test_01_profiler(self):
        """Test dataset profiling and health scoring."""
        profile = DataProfiler.profile_dataset(self.churn_df)
        self.assertIn("quality_score", profile)
        self.assertEqual(profile["total_rows"], 200)
        self.assertGreater(profile["quality_score"], 50)
        self.assertFalse(profile["column_table"].empty)

    def test_02_cleaner(self):
        """Test missing value imputation and cleaning changelog."""
        cleaned_df, logs, stats = DataCleaner.clean_dataset(
            self.churn_df, num_impute_strategy="median", cat_impute_strategy="mode"
        )
        self.assertEqual(cleaned_df.isnull().sum().sum(), 0)
        self.assertTrue(len(logs) > 0)

    def test_03_problem_detector(self):
        """Test automatic target detection and classification."""
        cand, conf = ProblemDetector.detect_target_candidate(self.churn_df)
        self.assertEqual(cand, "Churn")
        
        info = ProblemDetector.classify_problem_type(self.churn_df, "Churn")
        self.assertEqual(info["problem_type"], "Binary Classification")
        
        info_reg = ProblemDetector.classify_problem_type(self.housing_df, "HousePrice")
        self.assertEqual(info_reg["problem_type"], "Regression")

    def test_04_feature_engineering_and_encoding(self):
        """Test feature engineering and preprocessor encoding."""
        df_eng, logs = FeatureEngineer.auto_engineer_features(self.churn_df)
        self.assertNotIn("CustomerID", df_eng.columns)
        
        prep = FeaturePreprocessor()
        X_trans, y_arr, feat_names = prep.fit_transform(df_eng, "Churn")
        self.assertEqual(len(X_trans), 200)
        self.assertEqual(len(y_arr), 200)
        self.assertGreater(len(feat_names), 5)

    def test_05_classification_arena(self):
        """Test AutoML classification tournament and leaderboard."""
        prep = FeaturePreprocessor()
        X_trans, y_arr, _ = prep.fit_transform(self.churn_df, "Churn")
        
        # Test candidate subset for speed
        results = ClassificationArena.run_arena(
            X_trans, y_arr, test_size=0.25, cv_folds=2,
            selected_model_names=["Logistic Regression", "Random Forest"]
        )
        self.assertIsNotNone(results["best_model"])
        self.assertFalse(results["leaderboard"].empty)
        self.assertIn("F1-Score", results["leaderboard"].columns)

    def test_06_regression_arena(self):
        """Test AutoML regression tournament and leaderboard."""
        prep = FeaturePreprocessor()
        X_trans, y_arr, _ = prep.fit_transform(self.housing_df, "HousePrice")
        
        results = RegressionArena.run_arena(
            X_trans, y_arr, test_size=0.25, cv_folds=2,
            selected_model_names=["Linear Regression", "Random Forest Regressor"]
        )
        self.assertIsNotNone(results["best_model"])
        self.assertFalse(results["leaderboard"].empty)
        self.assertIn("R² Score", results["leaderboard"].columns)

    def test_07_prediction_engine(self):
        """Test single and batch inference."""
        prep = FeaturePreprocessor()
        X_trans, y_arr, _ = prep.fit_transform(self.churn_df, "Churn")
        
        results = ClassificationArena.run_arena(
            X_trans, y_arr, test_size=0.25, cv_folds=2,
            selected_model_names=["Random Forest"]
        )
        model = results["best_model"]
        
        # Single prediction test
        single_sample = self.churn_df.drop(columns=["Churn"]).iloc[0].to_dict()
        pred_res = PredictionEngine.predict_single_instance(
            model, prep, single_sample, is_classification=True
        )
        self.assertIn("prediction_label", pred_res)
        
        # Batch prediction test
        df_batch = self.churn_df.drop(columns=["Churn"]).head(10)
        df_scored = PredictionEngine.batch_predict(
            model, prep, df_batch, is_classification=True
        )
        self.assertIn("AI_Predicted_Class", df_scored.columns)

    def test_08_ai_agent_and_report(self):
        """Test AI reasoning agent and executive report generation."""
        agent = AIDataScientistAgent(provider="builtin")
        ctx = {
            "dataset_name": "Customer Churn",
            "total_rows": 200,
            "total_cols": 14,
            "target_col": "Churn",
            "problem_type": "Binary Classification",
            "quality_score": 95,
            "best_model_name": "Random Forest",
            "best_metric": "F1: 0.86",
            "top_features": ["MonthlyCharges", "Tenure", "Contract"]
        }
        ans = agent.answer_query("What are the most important features?", ctx)
        self.assertIn("MonthlyCharges", ans)
        
        html_rep = ExecutiveReportGenerator.generate_html_report(ctx)
        self.assertIn("Customer Churn", html_rep)
        
        pdf_bytes = ExecutiveReportGenerator.generate_pdf_report(ctx)
        self.assertGreater(len(pdf_bytes), 100)

if __name__ == "__main__":
    unittest.main()
