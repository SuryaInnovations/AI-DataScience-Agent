"""
Explainable AI (XAI) & SHAP Interpretability Engine
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, List, Tuple, Optional
from sklearn.inspection import permutation_importance
from src.utils.logger import logger
from src.utils.config import CYBER_PALETTE

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

class ModelExplainer:
    """Provides SHAP and Permutation feature explainability."""
    
    @classmethod
    def explain_model(
        cls,
        model: Any,
        X_test: pd.DataFrame,
        y_test: np.ndarray,
        is_classification: bool,
        top_k: int = 12
    ) -> Tuple[pd.DataFrame, go.Figure, str]:
        """
        Compute global feature importance via SHAP or Permutation Importance.
        Returns:
            Tuple of (importance_df, plotly_figure, explanation_text)
        """
        feature_names = list(X_test.columns)
        scores = None
        method_used = "Permutation Importance"
        
        # Try SHAP if available
        if HAS_SHAP:
            try:
                # TreeExplainer or LinearExplainer
                if hasattr(model, "estimators_") or hasattr(model, "get_booster") or hasattr(model, "tree_"):
                    sample_x = X_test.head(200)
                    explainer = shap.TreeExplainer(model)
                    shap_vals = explainer.shap_values(sample_x)
                    
                    if isinstance(shap_vals, list):
                        # Binary/multi-class list
                        shap_arr = np.abs(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0]).mean(axis=0)
                    elif len(shap_vals.shape) == 3:
                        shap_arr = np.abs(shap_vals).mean(axis=(0, 2))
                    else:
                        shap_arr = np.abs(shap_vals).mean(axis=0)
                        
                    scores = shap_arr
                    method_used = "Tree SHAP (Mean |SHAP value|)"
            except Exception as e:
                logger.warning(f"SHAP TreeExplainer fallback: {e}")
                
        if scores is None or len(scores) != len(feature_names):
            # Fallback to Permutation Importance
            perm = permutation_importance(model, X_test.head(300), y_test[:300], n_repeats=5, random_state=42, n_jobs=-1)
            scores = np.maximum(0, perm.importances_mean)
            method_used = "Permutation Feature Importance"
            
        imp_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": np.round(scores, 4)
        }).sort_values(by="Importance", ascending=False).reset_index(drop=True)
        
        top_df = imp_df.head(top_k)
        
        # Plotly Bar
        fig = px.bar(
            top_df.sort_values(by="Importance", ascending=True),
            x="Importance",
            y="Feature",
            orientation="h",
            text="Importance",
            title=f"<b>Model Explainability ({method_used})</b>",
            color="Importance",
            color_continuous_scale="Purp"
        )
        fig.update_traces(texttemplate='%{text:.4f}', textposition='outside')
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(11, 14, 20, 0.8)",
            plot_bgcolor="rgba(18, 24, 38, 0.5)",
            font=dict(family="Inter, sans-serif", color="#e2e8f0"),
            title_font=dict(size=16, color="#00f0ff"),
            margin=dict(l=50, r=40, t=50, b=40)
        )
        
        # Generate narrative text
        top_3 = top_df.head(3)["Feature"].tolist()
        summary_text = (
            f"According to {method_used}, the primary drivers influencing the model's predictions are "
            f"<b>{', '.join(top_3)}</b>. Changes in these variables carry the highest relative weight in determining the final outcome."
        )
        
        return imp_df, fig, summary_text
