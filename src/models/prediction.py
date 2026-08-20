"""
Prediction Inference Engine & Model Serialization
Handles interactive What-If feature predictions, batch scoring, and model pickle export.
"""

import io
import joblib
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from typing import Dict, Any, Tuple, Optional
from pathlib import Path
from src.utils.config import SAVED_MODELS_DIR
from src.utils.logger import logger

class PredictionEngine:
    """Inference engine for single-instance and batch predictions."""
    
    @classmethod
    def predict_single_instance(
        cls,
        model: Any,
        preprocessor: Any,
        input_dict: Dict[str, Any],
        is_classification: bool,
        target_classes: Optional[list] = None
    ) -> Dict[str, Any]:
        """
        Run inference on a single feature dictionary.
        """
        df_single = pd.DataFrame([input_dict])
        
        # Transform via fitted preprocessor
        X_trans = preprocessor.transform(df_single)
        
        raw_pred = model.predict(X_trans)[0]
        
        result = {
            "prediction_raw": raw_pred,
            "prediction_label": str(raw_pred),
            "probabilities": None,
            "confidence": None,
            "gauge_fig": None
        }
        
        if is_classification:
            if target_classes is not None and isinstance(raw_pred, (int, np.integer)) and int(raw_pred) < len(target_classes):
                result["prediction_label"] = str(target_classes[int(raw_pred)])
            else:
                result["prediction_label"] = str(raw_pred)
                
            if hasattr(model, "predict_proba"):
                try:
                    proba = model.predict_proba(X_trans)[0]
                    result["probabilities"] = proba.tolist()
                    top_prob = float(np.max(proba))
                    result["confidence"] = round(top_prob * 100, 2)
                    
                    # Create Confidence Gauge
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=result["confidence"],
                        domain={'x': [0, 1], 'y': [0, 1]},
                        title={'text': f"Confidence: {result['prediction_label']}", 'font': {'size': 18, 'color': '#00f0ff'}},
                        gauge={
                            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#e2e8f0"},
                            'bar': {'color': "#00ff88"},
                            'bgcolor': "rgba(18, 24, 38, 0.6)",
                            'borderwidth': 2,
                            'bordercolor': "#3b82f6",
                            'steps': [
                                {'range': [0, 50], 'color': 'rgba(239, 68, 68, 0.3)'},
                                {'range': [50, 75], 'color': 'rgba(234, 179, 8, 0.3)'},
                                {'range': [75, 100], 'color': 'rgba(16, 185, 129, 0.3)'}
                            ]
                        }
                    ))
                    fig.update_layout(
                        paper_bgcolor="rgba(11, 14, 20, 0.8)",
                        font={'color': "#e2e8f0", 'family': "Inter, sans-serif"},
                        height=220,
                        margin=dict(l=20, r=20, t=30, b=10)
                    )
                    result["gauge_fig"] = fig
                except Exception as e:
                    logger.warning(f"Probability error: {e}")
        else:
            # Continuous Regression
            pred_val = float(raw_pred)
            result["prediction_label"] = f"{pred_val:,.2f}"
            
        return result

    @classmethod
    def batch_predict(
        cls,
        model: Any,
        preprocessor: Any,
        df_batch: pd.DataFrame,
        is_classification: bool,
        target_classes: Optional[list] = None
    ) -> pd.DataFrame:
        """Score entire dataset and append predictions."""
        X_trans = preprocessor.transform(df_batch)
        preds = model.predict(X_trans)
        
        res_df = df_batch.copy()
        
        if is_classification:
            if target_classes:
                labels = [str(target_classes[int(p)]) if isinstance(p, (int, np.integer)) and int(p) < len(target_classes) else str(p) for p in preds]
            else:
                labels = [str(p) for p in preds]
            res_df["AI_Predicted_Class"] = labels
        else:
            res_df["AI_Prediction"] = preds
            
        if is_classification and hasattr(model, "predict_proba"):
            try:
                probas = model.predict_proba(X_trans)
                res_df["AI_Confidence_%"] = np.round(np.max(probas, axis=1) * 100, 2)
            except Exception:
                pass
                
        return res_df

    @classmethod
    def export_model_package(
        cls, model: Any, preprocessor: Any, metadata: Dict[str, Any], filename: str = "trained_model_pipeline.pkl"
    ) -> bytes:
        """Export serialized pipeline and metadata as bytes."""
        package = {
            "model": model,
            "preprocessor": preprocessor,
            "metadata": metadata
        }
        buf = io.BytesIO()
        joblib.dump(package, buf)
        buf.seek(0)
        return buf.read()
