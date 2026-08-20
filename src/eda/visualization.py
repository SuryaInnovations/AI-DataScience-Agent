"""
Interactive 3D & Advanced Multi-Dimensional Visualizations
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from typing import Optional, List, Tuple
from src.utils.config import CYBER_PALETTE

class AdvancedVisualizer:
    """Generates cutting-edge 3D dimensional projections, response surfaces, and cluster manifolds."""
    
    @classmethod
    def plot_3d_pca_projection(
        cls, df: pd.DataFrame, target_col: Optional[str] = None, max_samples: int = 1500
    ) -> go.Figure:
        """Create an interactive 3D PCA projection manifold of the dataset."""
        if df is None or df.empty:
            fig = go.Figure()
            fig.update_layout(title="No data available for 3D PCA projection.", template="plotly_dark")
            return fig
            
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if target_col and target_col in num_cols:
            num_cols.remove(target_col)
            
        if len(num_cols) < 3:
            fig = go.Figure()
            fig.update_layout(
                title="Need at least 3 numerical features for 3D PCA projection.",
                template="plotly_dark",
                paper_bgcolor="rgba(11, 14, 20, 0.8)",
                font=dict(color="#e2e8f0")
            )
            return fig
            
        features = df[num_cols].copy()
        for c in num_cols:
            med = features[c].median()
            features[c] = features[c].fillna(med if pd.notnull(med) else 0)
            
        if len(features) < 3:
            fig = go.Figure()
            fig.update_layout(title="Need at least 3 samples for 3D PCA projection.", template="plotly_dark")
            return fig
            
        if len(features) > max_samples:
            sampled_idx = features.sample(max_samples, random_state=42).index
            features = features.loc[sampled_idx]
            target_series = df.loc[sampled_idx, target_col] if target_col and target_col in df.columns else None
        else:
            target_series = df.loc[features.index, target_col] if target_col and target_col in df.columns else None
            
        scaler = StandardScaler()
        scaled_x = scaler.fit_transform(features)
        
        pca = PCA(n_components=3, random_state=42)
        pca_coords = pca.fit_transform(scaled_x)
        var_explained = pca.explained_variance_ratio_ * 100
        
        pca_df = pd.DataFrame(pca_coords, columns=["PC1", "PC2", "PC3"])
        if target_series is not None:
            pca_df["Target"] = target_series.astype(str).values
            fig = px.scatter_3d(
                pca_df,
                x="PC1",
                y="PC2",
                z="PC3",
                color="Target",
                title=f"🌐 <b>3D PCA Manifold Space</b> (Explains {var_explained.sum():.1f}% Variance)",
                color_discrete_sequence=CYBER_PALETTE,
                opacity=0.85
            )
        else:
            fig = px.scatter_3d(
                pca_df,
                x="PC1",
                y="PC2",
                z="PC3",
                title=f"🌐 <b>3D PCA Manifold Space</b> (Explains {var_explained.sum():.1f}% Variance)",
                color_discrete_sequence=[CYBER_PALETTE[0]],
                opacity=0.85
            )
            
        fig.update_traces(marker=dict(size=4.5, line=dict(width=0.5, color='white')))
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(11, 14, 20, 0.8)",
            scene=dict(
                xaxis=dict(title=f"PC1 ({var_explained[0]:.1f}%)", backgroundcolor="rgba(18, 24, 38, 0.8)", gridcolor="#1e293b"),
                yaxis=dict(title=f"PC2 ({var_explained[1]:.1f}%)", backgroundcolor="rgba(18, 24, 38, 0.8)", gridcolor="#1e293b"),
                zaxis=dict(title=f"PC3 ({var_explained[2]:.1f}%)", backgroundcolor="rgba(18, 24, 38, 0.8)", gridcolor="#1e293b"),
                camera=dict(eye=dict(x=1.6, y=1.6, z=1.2))
            ),
            font=dict(family="Inter, sans-serif", color="#e2e8f0"),
            title_font=dict(size=16, color="#00f0ff"),
            margin=dict(l=10, r=10, t=50, b=10)
        )
        return fig

    @classmethod
    def plot_3d_custom_scatter(
        cls,
        df: pd.DataFrame,
        x_col: str,
        y_col: str,
        z_col: str,
        color_col: Optional[str] = None,
        size_col: Optional[str] = None,
        max_samples: int = 1500
    ) -> go.Figure:
        """Create a custom 3D scatter bubble plot mapping arbitrary features to X, Y, Z, Color, and Size."""
        if df is None or df.empty or not x_col or not y_col or not z_col:
            fig = go.Figure()
            fig.update_layout(title="Select X, Y, and Z columns for 3D scatter.", template="plotly_dark")
            return fig
            
        cols_needed = [c for c in [x_col, y_col, z_col, color_col, size_col] if c and c in df.columns]
        plot_df = df[cols_needed].dropna().copy()
        
        if len(plot_df) > max_samples:
            plot_df = plot_df.sample(max_samples, random_state=42)
            
        kwargs = {
            "data_frame": plot_df,
            "x": x_col,
            "y": y_col,
            "z": z_col,
            "opacity": 0.85,
            "title": f"🔮 <b>3D Multidimensional Bubble Space:</b> {x_col} vs {y_col} vs {z_col}"
        }
        
        if color_col and color_col in plot_df.columns:
            kwargs["color"] = color_col
            if pd.api.types.is_numeric_dtype(plot_df[color_col]):
                kwargs["color_continuous_scale"] = px.colors.sequential.Plasma
            else:
                kwargs["color_discrete_sequence"] = CYBER_PALETTE
                
        if size_col and size_col in plot_df.columns and pd.api.types.is_numeric_dtype(plot_df[size_col]):
            # Min-max scale size for clean 3D bubbles
            s = plot_df[size_col].copy()
            if s.max() > s.min():
                plot_df["_bubble_size"] = ((s - s.min()) / (s.max() - s.min()) * 15) + 3
            else:
                plot_df["_bubble_size"] = 6
            kwargs["size"] = "_bubble_size"
            
        fig = px.scatter_3d(**kwargs)
        fig.update_traces(marker=dict(line=dict(width=0.5, color='rgba(255,255,255,0.4)')))
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(11, 14, 20, 0.8)",
            scene=dict(
                xaxis=dict(title=x_col, backgroundcolor="rgba(18, 24, 38, 0.8)", gridcolor="#1e293b"),
                yaxis=dict(title=y_col, backgroundcolor="rgba(18, 24, 38, 0.8)", gridcolor="#1e293b"),
                zaxis=dict(title=z_col, backgroundcolor="rgba(18, 24, 38, 0.8)", gridcolor="#1e293b"),
                camera=dict(eye=dict(x=1.7, y=1.7, z=1.3))
            ),
            font=dict(family="Inter, sans-serif", color="#e2e8f0"),
            title_font=dict(size=16, color="#00f0ff"),
            margin=dict(l=10, r=10, t=50, b=10)
        )
        return fig

    @classmethod
    def plot_3d_surface_manifold(
        cls, df: pd.DataFrame, x_col: str, y_col: str, z_col: str, grid_size: int = 30
    ) -> go.Figure:
        """Create a continuous 3D Response Surface mesh connecting (X, Y) -> Z."""
        if df is None or df.empty or not x_col or not y_col or not z_col:
            fig = go.Figure()
            fig.update_layout(title="Select X, Y, and Z features for 3D Surface.", template="plotly_dark")
            return fig
            
        sub_df = df[[x_col, y_col, z_col]].dropna().copy()
        if len(sub_df) < 5:
            fig = go.Figure()
            fig.update_layout(title="Need at least 5 observations for 3D Surface.", template="plotly_dark")
            return fig
            
        # Create regular 2D grid
        x_vals = np.linspace(sub_df[x_col].quantile(0.01), sub_df[x_col].quantile(0.99), grid_size)
        y_vals = np.linspace(sub_df[y_col].quantile(0.01), sub_df[y_col].quantile(0.99), grid_size)
        X_grid, Y_grid = np.meshgrid(x_vals, y_vals)
        
        # Fit 2nd-degree polynomial regression surface to estimate Z over continuous grid
        from sklearn.preprocessing import PolynomialFeatures
        from sklearn.linear_model import Ridge
        poly = PolynomialFeatures(degree=2, include_bias=True)
        X_poly = poly.fit_transform(sub_df[[x_col, y_col]].values)
        model = Ridge(alpha=1.0)
        model.fit(X_poly, sub_df[z_col].values)
        
        grid_points = np.c_[X_grid.ravel(), Y_grid.ravel()]
        grid_poly = poly.transform(grid_points)
        Z_grid = model.predict(grid_poly).reshape(X_grid.shape)
        
        # Build 3D Surface with contour projections and actual observation scatter overlay
        fig = go.Figure()
        
        # Continuous Mesh Surface
        fig.add_trace(go.Surface(
            x=x_vals,
            y=y_vals,
            z=Z_grid,
            colorscale="Viridis",
            opacity=0.82,
            name="Response Surface",
            contours=dict(
                z=dict(show=True, usecolormap=True, highlightcolor="#00f0ff", project_z=True)
            )
        ))
        
        # Real observations scatter overlay
        sample_obs = sub_df.sample(min(400, len(sub_df)), random_state=42)
        fig.add_trace(go.Scatter3d(
            x=sample_obs[x_col],
            y=sample_obs[y_col],
            z=sample_obs[z_col],
            mode='markers',
            marker=dict(size=3, color='#00f0ff', opacity=0.9),
            name="Observed Data"
        ))
        
        fig.update_layout(
            title=f"⚡ <b>3D Interactive Response Surface:</b> {z_col} = f({x_col}, {y_col})",
            template="plotly_dark",
            paper_bgcolor="rgba(11, 14, 20, 0.8)",
            scene=dict(
                xaxis=dict(title=x_col, backgroundcolor="rgba(18, 24, 38, 0.8)", gridcolor="#1e293b"),
                yaxis=dict(title=y_col, backgroundcolor="rgba(18, 24, 38, 0.8)", gridcolor="#1e293b"),
                zaxis=dict(title=z_col, backgroundcolor="rgba(18, 24, 38, 0.8)", gridcolor="#1e293b"),
                camera=dict(eye=dict(x=1.7, y=1.7, z=1.3))
            ),
            font=dict(family="Inter, sans-serif", color="#e2e8f0"),
            title_font=dict(size=16, color="#00f0ff"),
            margin=dict(l=10, r=10, t=50, b=10)
        )
        return fig

    @classmethod
    def plot_3d_tsne_manifold(
        cls, df: pd.DataFrame, target_col: Optional[str] = None, max_samples: int = 1000
    ) -> go.Figure:
        """Create a 3D t-SNE non-linear manifold projection."""
        if df is None or df.empty:
            fig = go.Figure()
            fig.update_layout(title="No data available for 3D t-SNE.", template="plotly_dark")
            return fig
            
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if target_col and target_col in num_cols:
            num_cols.remove(target_col)
            
        if len(num_cols) < 3:
            fig = go.Figure()
            fig.update_layout(title="Need at least 3 numerical features for 3D t-SNE.", template="plotly_dark")
            return fig
            
        features = df[num_cols].copy()
        for c in num_cols:
            features[c] = features[c].fillna(features[c].median() if pd.notnull(features[c].median()) else 0)
            
        if len(features) > max_samples:
            sampled_idx = features.sample(max_samples, random_state=42).index
            features = features.loc[sampled_idx]
            target_series = df.loc[sampled_idx, target_col] if target_col and target_col in df.columns else None
        else:
            target_series = df.loc[features.index, target_col] if target_col and target_col in df.columns else None
            
        scaled_x = StandardScaler().fit_transform(features)
        
        # Run t-SNE in 3D
        perplexity = min(30, max(5, len(scaled_x) // 5))
        tsne = TSNE(n_components=3, perplexity=perplexity, random_state=42, n_iter=1000)
        tsne_coords = tsne.fit_transform(scaled_x)
        
        tsne_df = pd.DataFrame(tsne_coords, columns=["t-SNE Dimension 1", "t-SNE Dimension 2", "t-SNE Dimension 3"])
        if target_series is not None:
            tsne_df["Target"] = target_series.astype(str).values
            fig = px.scatter_3d(
                tsne_df,
                x="t-SNE Dimension 1",
                y="t-SNE Dimension 2",
                z="t-SNE Dimension 3",
                color="Target",
                title="🧬 <b>3D t-SNE Non-Linear Manifold Embedding</b>",
                color_discrete_sequence=CYBER_PALETTE,
                opacity=0.85
            )
        else:
            fig = px.scatter_3d(
                tsne_df,
                x="t-SNE Dimension 1",
                y="t-SNE Dimension 2",
                z="t-SNE Dimension 3",
                title="🧬 <b>3D t-SNE Non-Linear Manifold Embedding</b>",
                color_discrete_sequence=[CYBER_PALETTE[1]],
                opacity=0.85
            )
            
        fig.update_traces(marker=dict(size=4.5, line=dict(width=0.5, color='white')))
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(11, 14, 20, 0.8)",
            scene=dict(
                xaxis=dict(title="t-SNE Dim 1", backgroundcolor="rgba(18, 24, 38, 0.8)", gridcolor="#1e293b"),
                yaxis=dict(title="t-SNE Dim 2", backgroundcolor="rgba(18, 24, 38, 0.8)", gridcolor="#1e293b"),
                zaxis=dict(title="t-SNE Dim 3", backgroundcolor="rgba(18, 24, 38, 0.8)", gridcolor="#1e293b"),
                camera=dict(eye=dict(x=1.7, y=1.7, z=1.3))
            ),
            font=dict(family="Inter, sans-serif", color="#e2e8f0"),
            title_font=dict(size=16, color="#00f0ff"),
            margin=dict(l=10, r=10, t=50, b=10)
        )
        return fig

    @classmethod
    def plot_3d_cluster_hulls(
        cls, df: pd.DataFrame, n_clusters: int = 3, max_samples: int = 1200
    ) -> go.Figure:
        """Runs 3D K-Means clustering and renders 3D cluster geometries and centroids."""
        if df is None or df.empty:
            fig = go.Figure()
            fig.update_layout(title="No data available for 3D Clustering.", template="plotly_dark")
            return fig
            
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(num_cols) < 3:
            fig = go.Figure()
            fig.update_layout(title="Need at least 3 numerical features for 3D Clustering.", template="plotly_dark")
            return fig
            
        features = df[num_cols].fillna(df[num_cols].median()).copy()
        if len(features) > max_samples:
            features = features.sample(max_samples, random_state=42)
            
        scaled_x = StandardScaler().fit_transform(features)
        pca = PCA(n_components=3, random_state=42)
        pca_coords = pca.fit_transform(scaled_x)
        
        # Fit K-Means
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(pca_coords)
        
        fig = go.Figure()
        
        # Add points for each cluster
        for k in range(n_clusters):
            mask = cluster_labels == k
            color = CYBER_PALETTE[k % len(CYBER_PALETTE)]
            fig.add_trace(go.Scatter3d(
                x=pca_coords[mask, 0],
                y=pca_coords[mask, 1],
                z=pca_coords[mask, 2],
                mode='markers',
                marker=dict(size=4, color=color, opacity=0.8),
                name=f"Cluster {k+1}"
            ))
            
        # Add Centroids
        centroids = kmeans.cluster_centers_
        fig.add_trace(go.Scatter3d(
            x=centroids[:, 0],
            y=centroids[:, 1],
            z=centroids[:, 2],
            mode='markers',
            marker=dict(size=10, color='#ffffff', symbol='diamond', line=dict(width=2, color='#ff007f')),
            name="Centroids"
        ))
        
        fig.update_layout(
            title=f"🪐 <b>3D Topological Cluster Geometry (K={n_clusters})</b>",
            template="plotly_dark",
            paper_bgcolor="rgba(11, 14, 20, 0.8)",
            scene=dict(
                xaxis=dict(title="Cluster Axis 1", backgroundcolor="rgba(18, 24, 38, 0.8)", gridcolor="#1e293b"),
                yaxis=dict(title="Cluster Axis 2", backgroundcolor="rgba(18, 24, 38, 0.8)", gridcolor="#1e293b"),
                zaxis=dict(title="Cluster Axis 3", backgroundcolor="rgba(18, 24, 38, 0.8)", gridcolor="#1e293b"),
                camera=dict(eye=dict(x=1.7, y=1.7, z=1.3))
            ),
            font=dict(family="Inter, sans-serif", color="#e2e8f0"),
            title_font=dict(size=16, color="#00f0ff"),
            margin=dict(l=10, r=10, t=50, b=10)
        )
        return fig

    @classmethod
    def plot_target_distribution(cls, df: pd.DataFrame, target_col: str) -> go.Figure:
        """Create class balance donut or histogram for target variable."""
        if df is None or df.empty or not target_col or target_col not in df.columns:
            fig = go.Figure()
            fig.update_layout(title="No target column selected.")
            return fig
        series = df[target_col].dropna()
        if pd.api.types.is_numeric_dtype(series) and series.nunique() > 10:
            fig = px.histogram(
                df,
                x=target_col,
                marginal="box",
                nbins=30,
                title=f"Target Distribution: <b>{target_col}</b> (Regression)",
                color_discrete_sequence=[CYBER_PALETTE[3]]
            )
        else:
            counts = series.value_counts().reset_index()
            counts.columns = [target_col, "Count"]
            counts[target_col] = counts[target_col].astype(str)
            
            fig = px.pie(
                counts,
                names=target_col,
                values="Count",
                hole=0.45,
                title=f"Target Class Balance: <b>{target_col}</b>",
                color_discrete_sequence=CYBER_PALETTE
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(11, 14, 20, 0.8)",
            plot_bgcolor="rgba(18, 24, 38, 0.5)",
            font=dict(family="Inter, sans-serif", color="#e2e8f0"),
            title_font=dict(size=16, color="#00f0ff"),
            margin=dict(l=30, r=30, t=50, b=30)
        )
        return fig
