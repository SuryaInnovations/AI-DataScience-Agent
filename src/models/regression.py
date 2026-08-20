"""
AutoML Regression Arena & Model Evaluator
Trains and benchmarks competitive regression algorithms.
"""

import time
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, List, Tuple, Optional

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
)
from sklearn.tree import DecisionTreeRegressor

# Graceful optional imports
try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    from lightgbm import LGBMRegressor
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

from src.utils.logger import logger
from src.utils.config import CYBER_PALETTE

class RegressionArena:
    """Trains and compares regression algorithms."""
    
    @classmethod
    def get_candidate_models(cls) -> Dict[str, Any]:
        """Return initialized candidate models."""
        models = {
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(alpha=1.0, random_state=42),
            "Lasso Regression": Lasso(alpha=0.1, random_state=42),
            "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
            "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42),
            "Extra Trees Regressor": ExtraTreesRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
            "Decision Tree Regressor": DecisionTreeRegressor(max_depth=6, random_state=42)
        }
        
        if HAS_XGBOOST:
            models["XGBoost Regressor"] = XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.08, random_state=42, n_jobs=-1)
        else:
            models["Hist Gradient Boosting Regressor"] = HistGradientBoostingRegressor(random_state=42)
            
        if HAS_LIGHTGBM:
            models["LightGBM Regressor"] = LGBMRegressor(n_estimators=100, max_depth=5, learning_rate=0.08, random_state=42, n_jobs=-1, verbose=-1)
            
        return models

    @classmethod
    def run_arena(
        cls,
        X: pd.DataFrame,
        y: np.ndarray,
        test_size: float = 0.20,
        cv_folds: int = 5,
        selected_model_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        if X is None or len(X) == 0 or y is None or len(y) == 0:
            raise ValueError(f"Cannot run regression tournament on empty dataset (X has {0 if X is None else len(X)} samples, y has {0 if y is None else len(y)} samples).")
            
        logger.info(f"Starting Regression Arena with {len(X)} samples and {len(X.columns)} features.")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        all_candidates = cls.get_candidate_models()
        if selected_model_names:
            candidates = {k: v for k, v in all_candidates.items() if k in selected_model_names}
        else:
            candidates = all_candidates
            
        leaderboard_records = []
        trained_models = {}
        evaluation_details = {}
        
        cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        for name, model in candidates.items():
            start_t = time.time()
            try:
                # Cross-validation R2
                cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='r2', n_jobs=-1)
                cv_r2_mean = float(np.mean(cv_scores))
                
                # Fit
                model.fit(X_train, y_train)
                train_time = time.time() - start_t
                
                # Evaluate on test set
                y_pred = model.predict(X_test)
                
                mae = mean_absolute_error(y_test, y_pred)
                mse = mean_squared_error(y_test, y_pred)
                rmse = np.sqrt(mse)
                r2 = r2_score(y_test, y_pred)
                
                # MAPE
                with np.errstate(divide='ignore', invalid='ignore'):
                    non_zero = y_test != 0
                    mape = np.mean(np.abs((y_test[non_zero] - y_pred[non_zero]) / y_test[non_zero])) * 100 if np.any(non_zero) else 0.0
                    
                leaderboard_records.append({
                    "Model": name,
                    "R² Score": round(r2, 4),
                    "RMSE": round(rmse, 4),
                    "MAE": round(mae, 4),
                    "MSE": round(mse, 4),
                    "MAPE (%)": round(mape, 2),
                    "CV R² (Mean)": round(cv_r2_mean, 4),
                    "Training Time (s)": round(train_time, 3)
                })
                
                trained_models[name] = model
                evaluation_details[name] = {
                    "y_pred": y_pred,
                    "residuals": y_test - y_pred
                }
                logger.info(f"Model {name} trained: R2={r2:.4f}, RMSE={rmse:.4f}, Time={train_time:.2f}s")
            except Exception as e:
                logger.error(f"Error training {name}: {e}")
                
        leaderboard_df = pd.DataFrame(leaderboard_records)
        if not leaderboard_df.empty:
            # Sort by R2 Score descending
            leaderboard_df = leaderboard_df.sort_values(by="R² Score", ascending=False).reset_index(drop=True)
            best_model_name = leaderboard_df.iloc[0]["Model"]
            best_model = trained_models[best_model_name]
        else:
            best_model_name = None
            best_model = None
            
        return {
            "leaderboard": leaderboard_df,
            "best_model_name": best_model_name,
            "best_model": best_model,
            "trained_models": trained_models,
            "evaluation_details": evaluation_details,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test
        }

    @classmethod
    def plot_actual_vs_predicted(cls, y_test: np.ndarray, y_pred: np.ndarray, model_name: str) -> go.Figure:
        """Plot Actual vs Predicted values with ideal 45-degree line."""
        df_plot = pd.DataFrame({"Actual": y_test, "Predicted": y_pred})
        
        fig = px.scatter(
            df_plot,
            x="Actual",
            y="Predicted",
            title=f"<b>Actual vs Predicted: {model_name}</b>",
            color_discrete_sequence=[CYBER_PALETTE[0]],
            opacity=0.7
        )
        
        # Add 45-degree reference line
        min_v = min(y_test.min(), y_pred.min())
        max_v = max(y_test.max(), y_pred.max())
        fig.add_shape(
            type="line", line=dict(dash='dash', color="#ff007f", width=2),
            x0=min_v, y0=min_v, x1=max_v, y1=max_v
        )
        
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(11, 14, 20, 0.8)",
            plot_bgcolor="rgba(18, 24, 38, 0.5)",
            font=dict(family="Inter, sans-serif", color="#e2e8f0"),
            title_font=dict(size=16, color="#00f0ff"),
            margin=dict(l=40, r=40, t=50, b=40)
        )
        return fig

    @classmethod
    def plot_residuals(cls, residuals: np.ndarray, model_name: str) -> go.Figure:
        """Plot residual error histogram."""
        fig = px.histogram(
            x=residuals,
            nbins=30,
            title=f"<b>Residual Error Distribution: {model_name}</b>",
            labels=dict(x="Residual (Actual - Predicted)", y="Count"),
            color_discrete_sequence=[CYBER_PALETTE[3]],
            marginal="box"
        )
        fig.add_vline(x=0, line_dash="dash", line_color="#ff007f")
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(11, 14, 20, 0.8)",
            plot_bgcolor="rgba(18, 24, 38, 0.5)",
            font=dict(family="Inter, sans-serif", color="#e2e8f0"),
            title_font=dict(size=16, color="#00f0ff"),
            margin=dict(l=40, r=40, t=50, b=40)
        )
        return fig
