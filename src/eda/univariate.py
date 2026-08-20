"""
Univariate Analysis Engine
Generates interactive Plotly charts for individual numerical and categorical features.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, Optional
from src.utils.config import CYBER_PALETTE

class UnivariateEDA:
    """Creates univariate distributions, boxplots, and frequency charts."""
    
    @classmethod
    def plot_numerical_distribution(cls, df: pd.DataFrame, column: str) -> go.Figure:
        """Create a combined Histogram + Box Plot for a numerical feature."""
        if df is None or df.empty or not column or column not in df.columns:
            fig = go.Figure()
            fig.update_layout(title="No data available to plot numerical distribution.")
            return fig
            
        series = df[column].dropna()
        if series.empty:
            fig = go.Figure()
            fig.update_layout(title=f"No valid data in column '{column}'.")
            return fig
            
        mean_val = series.mean()
        median_val = series.median()
        
        fig = px.histogram(
            df,
            x=column,
            marginal="box",
            nbins=35,
            title=f"Distribution of <b>{column}</b>",
            color_discrete_sequence=[CYBER_PALETTE[0]],
            opacity=0.85
        )
        
        # Add mean and median lines
        fig.add_vline(x=mean_val, line_dash="dash", line_color="#ff007f", annotation_text=f"Mean: {mean_val:.2f}", annotation_position="top right")
        fig.add_vline(x=median_val, line_dash="dot", line_color="#00ff88", annotation_text=f"Median: {median_val:.2f}", annotation_position="bottom right")
        
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(11, 14, 20, 0.8)",
            plot_bgcolor="rgba(18, 24, 38, 0.5)",
            font=dict(family="Inter, sans-serif", color="#e2e8f0"),
            title_font=dict(size=16, color="#00f0ff"),
            margin=dict(l=40, r=40, t=50, b=40),
            hovermode="x unified"
        )
        return fig

    @classmethod
    def plot_categorical_frequency(cls, df: pd.DataFrame, column: str, top_n: int = 15) -> go.Figure:
        """Create a frequency bar chart for a categorical feature."""
        if df is None or df.empty or not column or column not in df.columns:
            fig = go.Figure()
            fig.update_layout(title="No data available to plot categorical frequency.")
            return fig
            
        counts = df[column].astype(str).value_counts().head(top_n).reset_index()
        counts.columns = [column, "Count"]
        counts[column] = counts[column].astype(str)
        
        fig = px.bar(
            counts,
            x=column,
            y="Count",
            text="Count",
            title=f"Category Distribution: <b>{column}</b> (Top {top_n})",
            color="Count",
            color_continuous_scale="Viridis"
        )
        
        fig.update_traces(textposition='outside', marker_line_color='#00f0ff', marker_line_width=1)
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(11, 14, 20, 0.8)",
            plot_bgcolor="rgba(18, 24, 38, 0.5)",
            font=dict(family="Inter, sans-serif", color="#e2e8f0"),
            title_font=dict(size=16, color="#00f0ff"),
            margin=dict(l=40, r=40, t=50, b=40)
        )
        return fig
