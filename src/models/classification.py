"""
AutoML Classification Arena & Model Evaluator
Trains and benchmarks multiple competitive classification algorithms.
"""

import time
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, List, Tuple, Optional

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, KFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve, precision_recall_curve
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# Graceful optional imports
try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    from lightgbm import LGBMClassifier
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

from src.utils.logger import logger
from src.utils.config import CYBER_PALETTE

class ClassificationArena:
    """Automated benchmark arena for tabular classification."""
    
    @classmethod
    def get_candidate_models(cls) -> Dict[str, Any]:
        """Returns dictionary of baseline candidate models."""
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
            "Extra Trees": ExtraTreesClassifier(n_estimators=100, random_state=42),
            "Hist Gradient Boosting": HistGradientBoostingClassifier(random_state=42),
            "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
            "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
            "Support Vector Machine": SVC(probability=True, random_state=42)
        }
        
        if HAS_XGBOOST:
            models["XGBoost"] = XGBClassifier(eval_metric="logloss", random_state=42)
            
        if HAS_LIGHTGBM:
            models["LightGBM"] = LGBMClassifier(random_state=42, verbose=-1)
            
        return models

    @classmethod
    def run_arena(
        cls,
        X: pd.DataFrame,
        y: np.ndarray,
        test_size: float = 0.20,
        cv_folds: int = 5,
        target_names: Optional[List[str]] = None,
        selected_model_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        if X is None or len(X) == 0 or y is None or len(y) == 0:
            raise ValueError(f"Cannot run classification tournament on empty dataset (X has {0 if X is None else len(X)} samples, y has {0 if y is None else len(y)} samples).")
            
        logger.info(f"Starting Classification Arena with {len(X)} samples and {len(X.columns)} features.")
        
        # Check minimum class representation for safe stratification
        unique_vals, val_counts = np.unique(y, return_counts=True)
        min_class_count = int(np.min(val_counts)) if len(val_counts) > 0 else 0
        can_stratify = (min_class_count >= 2) and (len(unique_vals) > 1)
        
        # Train / Test split with safe stratification fallback
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y if can_stratify else None
        )
        
        all_candidates = cls.get_candidate_models()
        if selected_model_names:
            candidates = {k: v for k, v in all_candidates.items() if k in selected_model_names}
        else:
            candidates = all_candidates
            
        is_binary = len(unique_vals) == 2
        leaderboard_records = []
        trained_models = {}
        evaluation_details = {}
        
        # Adaptive Cross-Validation strategy
        train_unique, train_counts = np.unique(y_train, return_counts=True)
        train_min_count = int(np.min(train_counts)) if len(train_counts) > 0 else 0
        
        if train_min_count >= cv_folds and len(train_unique) > 1:
            cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        elif train_min_count >= 2 and len(train_unique) > 1:
            safe_folds = min(cv_folds, train_min_count)
            cv = StratifiedKFold(n_splits=safe_folds, shuffle=True, random_state=42)
        else:
            safe_folds = min(cv_folds, max(2, len(X_train)))
            cv = KFold(n_splits=safe_folds, shuffle=True, random_state=42)
        
        for name, model in candidates.items():
            start_t = time.time()
            try:
                # Cross validation score
                cv_f1_mean = 0.0
                try:
                    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1_weighted', n_jobs=-1)
                    cv_f1_mean = float(np.mean(cv_scores))
                except Exception as cv_err:
                    logger.debug(f"CV score fallback for {name}: {cv_err}")
                
                # Fit on full train set
                model.fit(X_train, y_train)
                train_time = time.time() - start_t
                
                # Evaluate on holdout test set
                y_pred = model.predict(X_test)
                
                acc = accuracy_score(y_test, y_pred)
                prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
                rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
                f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
                
                # ROC-AUC if probability available
                roc_auc = 0.5
                y_proba = None
                if hasattr(model, "predict_proba"):
                    try:
                        y_proba = model.predict_proba(X_test)
                        if is_binary:
                            roc_auc = roc_auc_score(y_test, y_proba[:, 1])
                        else:
                            roc_auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='weighted')
                    except Exception:
                        pass
                        
                cm = confusion_matrix(y_test, y_pred)
                cr = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
                
                leaderboard_records.append({
                    "Model": name,
                    "Accuracy": round(acc, 4),
                    "Precision": round(prec, 4),
                    "Recall": round(rec, 4),
                    "F1-Score": round(f1, 4),
                    "ROC-AUC": round(roc_auc, 4),
                    "CV F1 (Mean)": round(cv_f1_mean, 4),
                    "Training Time (s)": round(train_time, 3)
                })
                
                trained_models[name] = model
                evaluation_details[name] = {
                    "confusion_matrix": cm,
                    "classification_report": cr,
                    "y_pred": y_pred,
                    "y_proba": y_proba
                }
                logger.info(f"Model {name} trained: Accuracy={acc:.4f}, F1={f1:.4f}, Time={train_time:.2f}s")
            except Exception as e:
                logger.error(f"Error training {name}: {e}")
                
        leaderboard_df = pd.DataFrame(leaderboard_records)
        if not leaderboard_df.empty:
            # Sort by F1-Score
            leaderboard_df = leaderboard_df.sort_values(by="F1-Score", ascending=False).reset_index(drop=True)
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
            "y_test": y_test,
            "target_names": target_names or [str(i) for i in np.unique(y)],
            "is_binary": is_binary
        }

    @classmethod
    def plot_confusion_matrix(cls, cm: np.ndarray, class_names: List[str], model_name: str) -> go.Figure:
        """Interactive Confusion Matrix Heatmap."""
        fig = px.imshow(
            cm,
            text_auto=True,
            x=class_names,
            y=class_names,
            labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
            title=f"<b>Confusion Matrix: {model_name}</b>",
            color_continuous_scale="Purples"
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
    def plot_roc_curve(cls, y_test: np.ndarray, y_proba: np.ndarray, model_name: str) -> go.Figure:
        """Interactive ROC-AUC curve."""
        if y_proba is None or len(np.unique(y_test)) != 2:
            return go.Figure()
            
        fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
        auc_score = roc_auc_score(y_test, y_proba[:, 1])
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode='lines',
            name=f'{model_name} (AUC = {auc_score:.3f})',
            line=dict(color=CYBER_PALETTE[0], width=3)
        ))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            name='Random Chance (AUC = 0.50)',
            line=dict(dash='dash', color='#64748b')
        ))
        
        fig.update_layout(
            title=f"<b>ROC Curve: {model_name}</b> (AUC: {auc_score:.3f})",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            template="plotly_dark",
            paper_bgcolor="rgba(11, 14, 20, 0.8)",
            plot_bgcolor="rgba(18, 24, 38, 0.5)",
            font=dict(family="Inter, sans-serif", color="#e2e8f0"),
            title_font=dict(size=16, color="#00f0ff"),
            margin=dict(l=40, r=40, t=50, b=40)
        )
        return fig
