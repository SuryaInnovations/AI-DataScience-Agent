"""
Bivariate Analysis Engine
Visualizes relationships between features and the target variable or between feature pairs.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Optional
from src.utils.config import CYBER_PALETTE

class BivariateEDA:
    """Generates bivariate charts tailored to problem types."""
    
    @classmethod
    def plot_feature_vs_target(
        cls, df: pd.DataFrame, feature: str, target: str, is_target_categorical: bool
    ) -> go.Figure:
        """
        Generate feature vs target visualization.
        """
        if df is None or df.empty or not feature or feature not in df.columns or not target or target not in df.columns:
            fig = go.Figure()
            fig.update_layout(title="No data or invalid columns for bivariate analysis.")
            return fig
            
        is_feature_numeric = pd.api.types.is_numeric_dtype(df[feature])
        
        if is_target_categorical:
            if is_feature_numeric:
                # Numerical Feature vs Categorical Target -> Box / Violin Plot
                fig = px.box(
                    df,
                    x=target,
                    y=feature,
                    color=target,
                    points="outliers",
                    title=f"<b>{feature}</b> Distribution grouped by Target (<b>{target}</b>)",
                    color_discrete_sequence=CYBER_PALETTE
                )
            else:
                # Categorical Feature vs Categorical Target -> Stacked Proportion Bar Chart
                cross_tab = pd.crosstab(df[feature], df[target], normalize='index').reset_index()
                melted = pd.melt(cross_tab, id_vars=[feature], var_name=target, value_name="Proportion")
                
                fig = px.bar(
                    melted,
                    x=feature,
                    y="Proportion",
                    color=target,
                    title=f"Proportional Breakdown: <b>{feature}</b> vs Target (<b>{target}</b>)",
                    barmode="stack",
                    color_discrete_sequence=CYBER_PALETTE
                )
                fig.update_layout(yaxis=dict(tickformat=".0%"))
        else:
            # Target is Continuous (Regression)
            if is_feature_numeric:
                # Numerical vs Numerical -> Scatter Plot with Trendline
                fig = px.scatter(
                    df,
                    x=feature,
                    y=target,
                    trendline="ols" if len(df) < 5000 else None,
                    title=f"Scatter Analysis: <b>{feature}</b> vs Target (<b>{target}</b>)",
                    color_discrete_sequence=[CYBER_PALETTE[0]],
                    opacity=0.65
                )
            else:
                # Categorical Feature vs Numerical Target -> Box Plot
                fig = px.box(
                    df,
                    x=feature,
                    y=target,
                    color=feature,
                    title=f"Target (<b>{target}</b>) by Category (<b>{feature}</b>)",
                    color_discrete_sequence=CYBER_PALETTE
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
