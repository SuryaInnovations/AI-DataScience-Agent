"""
Automatic Target Candidate & Problem Type Detector
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from src.utils.logger import logger

class ProblemDetector:
    """Detects target candidates and determines whether the task is Classification, Regression, or Clustering."""
    
    TARGET_KEYWORDS = [
        "churn", "target", "label", "price", "sale_price", "houseprice", "salary", 
        "income", "default", "attrition", "status", "class", "outcome", "converted", 
        "buy", "subscribed", "fraud", "risk", "revenue", "response", "y", "is_churn"
    ]
    
    @classmethod
    def detect_target_candidate(cls, df: pd.DataFrame) -> Tuple[Optional[str], float]:
        """
        Identify the most likely target column and confidence score.
        Returns:
            Tuple of (detected_column_name, confidence_0_to_1)
        """
        cols = list(df.columns)
        if not cols:
            return None, 0.0
            
        scores = {}
        for col in cols:
            score = 0.0
            col_l = col.lower().strip()
            
            # Check keyword match
            for kw in cls.TARGET_KEYWORDS:
                if col_l == kw:
                    score += 0.70
                    break
                elif kw in col_l:
                    score += 0.40
                    break
                    
            # Check position: last column often is target in ML datasets
            if col == cols[-1]:
                score += 0.20
                
            # Exclude obvious ID columns
            if any(id_token in col_l for id_token in ['customerid', 'id', 'guid', 'uuid', 'index']) and df[col].nunique() > len(df) * 0.7:
                score -= 0.60
                
            # Binary columns have high likelihood of being target
            if df[col].nunique() == 2:
                score += 0.15
                
            scores[col] = max(0.0, score)
            
        best_col = max(scores, key=scores.get)
        confidence = min(1.0, scores[best_col])
        
        if confidence < 0.20:
            # Fallback to last non-ID column
            valid_cols = [c for c in cols if df[c].nunique() < len(df) * 0.8]
            best_col = valid_cols[-1] if valid_cols else cols[-1]
            confidence = 0.35
            
        logger.info(f"Detected target candidate '{best_col}' with confidence {confidence:.2f}")
        return best_col, confidence

    @classmethod
    def classify_problem_type(cls, df: pd.DataFrame, target_col: Optional[str]) -> Dict[str, Any]:
        """
        Classify problem into Binary Classification, Multi-class Classification, Regression, or Clustering.
        """
        if not target_col or target_col not in df.columns:
            return {
                "problem_type": "Clustering",
                "is_supervised": False,
                "description": "Unsupervised Customer/Data Segmentation (No target variable specified)",
                "classes": None,
                "n_classes": 0
            }
            
        target_series = df[target_col].dropna()
        n_unique = target_series.nunique()
        is_numeric = pd.api.types.is_numeric_dtype(target_series)
        
        if not is_numeric:
            if n_unique == 2:
                p_type = "Binary Classification"
            else:
                p_type = "Multi-class Classification"
            classes = [str(c) for c in target_series.unique()[:10]]
        else:
            # Numeric target
            if n_unique == 2:
                p_type = "Binary Classification"
                classes = [str(c) for c in target_series.unique()]
            elif n_unique <= 10 and (target_series % 1 == 0).all():
                # Discrete small integers -> Likely classification
                p_type = "Multi-class Classification"
                classes = [str(int(c)) for c in sorted(target_series.unique())]
            else:
                p_type = "Regression"
                classes = None
                
        return {
            "problem_type": p_type,
            "is_supervised": True,
            "target_column": target_col,
            "description": f"{p_type} task predicting target '{target_col}' ({n_unique} unique values)",
            "classes": classes,
            "n_classes": n_unique if p_type != "Regression" else 0,
            "is_imbalanced": cls._check_imbalance(target_series) if p_type == "Binary Classification" else False
        }

    @classmethod
    def _check_imbalance(cls, series: pd.Series) -> bool:
        """Check if binary target has class imbalance ratio > 75:25."""
        counts = series.value_counts(normalize=True)
        return float(counts.max()) > 0.75 if len(counts) == 2 else False
