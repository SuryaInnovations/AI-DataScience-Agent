"""
Feature Selection Engine
Ranks feature importance using Mutual Information, Tree Gini Gain, and Variance Thresholds.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, List, Tuple
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression, VarianceThreshold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from src.utils.config import CYBER_PALETTE

class FeatureSelector:
    """Calculates feature importance rankings and filters."""
    
    @classmethod
    def rank_features(
        cls, X: pd.DataFrame, y: np.ndarray, is_classification: bool, top_k: int = 15
    ) -> Tuple[pd.DataFrame, go.Figure]:
        """
        Rank features by Mutual Information and Tree Importance.
        Returns:
            Tuple of (importance_dataframe, importance_plotly_figure)
        """
        if X is None or X.empty or y is None or len(X.columns) == 0:
            return pd.DataFrame(columns=["Feature", "Mutual_Information", "Tree_Importance", "Composite_Importance"]), go.Figure()
            
        feature_names = list(X.columns)
        
        # 1. Mutual Information
        try:
            if is_classification:
                mi_scores = mutual_info_classif(X.fillna(0), y, random_state=42)
            else:
                mi_scores = mutual_info_regression(X.fillna(0), y, random_state=42)
        except Exception:
            mi_scores = np.zeros(len(feature_names))
            
        # 2. Random Forest Importance
        try:
            if is_classification:
                rf = RandomForestClassifier(n_estimators=50, max_depth=6, random_state=42, n_jobs=-1)
            else:
                rf = RandomForestRegressor(n_estimators=50, max_depth=6, random_state=42, n_jobs=-1)
            rf.fit(X.fillna(0), y)
            rf_importances = rf.feature_importances_
        except Exception:
            rf_importances = np.zeros(len(feature_names))
            
        # Combine into normalized score
        mi_norm = mi_scores / (mi_scores.max() if mi_scores.max() > 0 else 1.0)
        rf_norm = rf_importances / (rf_importances.max() if rf_importances.max() > 0 else 1.0)
        composite_score = (0.5 * mi_norm) + (0.5 * rf_norm)
        
        ranking_df = pd.DataFrame({
            "Feature": feature_names,
            "Mutual_Information": np.round(mi_scores, 4),
            "Tree_Importance": np.round(rf_importances, 4),
            "Composite_Importance": np.round(composite_score, 4)
        }).sort_values(by="Composite_Importance", ascending=False).reset_index(drop=True)
        
        top_df = ranking_df.head(top_k)
        
        # Generate Plotly Chart
        fig = px.bar(
            top_df.sort_values(by="Composite_Importance", ascending=True),
            x="Composite_Importance",
            y="Feature",
            orientation="h",
            text="Composite_Importance",
            title=f"<b>Top {min(top_k, len(ranking_df))} Feature Importance Drivers</b>",
            color="Composite_Importance",
            color_continuous_scale="Tealgrn"
        )
        fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(11, 14, 20, 0.8)",
            plot_bgcolor="rgba(18, 24, 38, 0.5)",
            font=dict(family="Inter, sans-serif", color="#e2e8f0"),
            title_font=dict(size=16, color="#00f0ff"),
            margin=dict(l=50, r=40, t=50, b=40)
        )
        
        return ranking_df, fig
