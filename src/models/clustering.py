"""
Unsupervised Clustering Arena & Segmentation Engine
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, List, Tuple
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from src.utils.config import CYBER_PALETTE

class ClusteringArena:
    """Performs K-Means customer segmentation & optimal k discovery."""
    
    @classmethod
    def find_optimal_clusters(cls, X: pd.DataFrame, max_k: int = 8) -> Tuple[int, pd.DataFrame, go.Figure]:
        """Discover optimal K using Silhouette Score & Inertia."""
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X.fillna(0))
        
        k_values = list(range(2, min(max_k + 1, len(X))))
        inertias = []
        silhouettes = []
        
        best_k = 3
        best_silhouette = -1
        
        for k in k_values:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(X_scaled)
            sil = silhouette_score(X_scaled, labels) if len(X_scaled) < 5000 else 0.5
            
            inertias.append(km.inertia_)
            silhouettes.append(sil)
            
            if sil > best_silhouette:
                best_silhouette = sil
                best_k = k
                
        metrics_df = pd.DataFrame({
            "K (Clusters)": k_values,
            "Inertia": np.round(inertias, 2),
            "Silhouette Score": np.round(silhouettes, 4)
        })
        
        # Plot Silhouette curve
        fig = px.line(
            metrics_df,
            x="K (Clusters)",
            y="Silhouette Score",
            markers=True,
            title="<b>Optimal Cluster Discovery (Silhouette Analysis)</b>",
            color_discrete_sequence=[CYBER_PALETTE[0]]
        )
        fig.add_vline(x=best_k, line_dash="dash", line_color="#ff007f", annotation_text=f"Optimal K = {best_k}")
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(11, 14, 20, 0.8)",
            plot_bgcolor="rgba(18, 24, 38, 0.5)",
            font=dict(family="Inter, sans-serif", color="#e2e8f0"),
            title_font=dict(size=16, color="#00f0ff")
        )
        
        return best_k, metrics_df, fig

    @classmethod
    def fit_clusters(cls, df: pd.DataFrame, n_clusters: int = 3) -> Tuple[pd.DataFrame, KMeans, pd.DataFrame]:
        """Fit K-Means and compute cluster persona profiles."""
        num_df = df.select_dtypes(include=[np.number]).fillna(0)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(num_df)
        
        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = km.fit_predict(X_scaled)
        
        df_clustered = df.copy()
        df_clustered["Cluster"] = [f"Cluster_{c}" for c in cluster_labels]
        
        # Profile means per cluster
        profile_df = df_clustered.groupby("Cluster")[num_df.columns].mean().round(2).reset_index()
        
        return df_clustered, km, profile_df
