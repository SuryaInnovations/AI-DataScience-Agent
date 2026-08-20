"""
Correlation & Multicollinearity Analysis Engine
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, List, Tuple, Optional
from src.utils.config import HEATMAP_COLORSCALE

class CorrelationEDA:
    """Calculates correlation matrices, collinearity warnings, and interactive heatmaps."""
    
    @classmethod
    def compute_correlations(
        cls, df: pd.DataFrame, method: str = "pearson"
    ) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
        """Compute correlation matrix and extract top correlated pairs."""
        num_df = df.select_dtypes(include=[np.number])
        if num_df.empty or num_df.shape[1] < 2:
            return pd.DataFrame(), []
            
        corr_matrix = num_df.corr(method=method)
        
        # Extract pairs above diagonal
        pairs = []
        cols = corr_matrix.columns
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                c1, c2 = cols[i], cols[j]
                val = corr_matrix.loc[c1, c2]
                if not np.isnan(val):
                    pairs.append({
                        "Feature 1": c1,
                        "Feature 2": c2,
                        "Correlation": round(float(val), 4),
                        "Abs_Correlation": round(abs(float(val)), 4),
                        "Strength": cls._classify_strength(val)
                    })
                    
        pairs_df = pd.DataFrame(pairs)
        if not pairs_df.empty:
            pairs_df = pairs_df.sort_values(by="Abs_Correlation", ascending=False).reset_index(drop=True)
            
        return corr_matrix, pairs_df.to_dict('records') if not pairs_df.empty else []

    @classmethod
    def plot_correlation_heatmap(cls, corr_matrix: pd.DataFrame, title: str = "Feature Correlation Matrix") -> go.Figure:
        """Create an interactive Plotly heatmap for correlation matrix."""
        if corr_matrix.empty:
            fig = go.Figure()
            fig.update_layout(title="Not enough numerical columns for correlation analysis.")
            return fig
            
        fig = px.imshow(
            corr_matrix,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            range_color=[-1, 1],
            title=f"<b>{title}</b>"
        )
        
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(11, 14, 20, 0.8)",
            plot_bgcolor="rgba(18, 24, 38, 0.5)",
            font=dict(family="Inter, sans-serif", color="#e2e8f0"),
            title_font=dict(size=16, color="#00f0ff"),
            margin=dict(l=50, r=50, t=50, b=50)
        )
        return fig

    @classmethod
    def _classify_strength(cls, val: float) -> str:
        abs_v = abs(val)
        if abs_v >= 0.8:
            return "Very Strong"
        elif abs_v >= 0.6:
            return "Strong"
        elif abs_v >= 0.4:
            return "Moderate"
        elif abs_v >= 0.2:
            return "Weak"
        else:
            return "Negligible"
