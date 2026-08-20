"""
Automated Hyperparameter Optimization Engine
"""

import time
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from src.utils.logger import logger

class HyperparameterTuner:
    """Performs randomized grid search for the best model candidates."""
    
    @classmethod
    def tune_model(
        cls,
        model_name: str,
        model_instance: Any,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        is_classification: bool,
        n_iter: int = 8,
        cv_folds: int = 3
    ) -> Tuple[Any, Dict[str, Any], float]:
        """
        Execute hyperparameter search.
        Returns:
            Tuple of (best_tuned_model, best_params_dict, score_improvement)
        """
        logger.info(f"Starting Hyperparameter Tuning for {model_name}...")
        start_t = time.time()
        
        param_grid = {}
        if "Random Forest" in model_name:
            param_grid = {
                "n_estimators": [50, 100, 150, 200],
                "max_depth": [4, 6, 8, 12, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4]
            }
        elif "Gradient Boosting" in model_name or "XGBoost" in model_name or "LightGBM" in model_name:
            param_grid = {
                "n_estimators": [50, 100, 150],
                "max_depth": [3, 4, 6, 8],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "subsample": [0.7, 0.85, 1.0]
            }
        else:
            # Generic parameters for linear/neighbors/etc
            if hasattr(model_instance, "C"):
                param_grid = {"C": [0.01, 0.1, 1.0, 10.0]}
            elif hasattr(model_instance, "alpha"):
                param_grid = {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}
            elif hasattr(model_instance, "n_neighbors"):
                param_grid = {"n_neighbors": [3, 5, 7, 11]}
                
        if not param_grid:
            return model_instance, {}, 0.0
            
        scoring = "f1_weighted" if is_classification else "r2"
        search = RandomizedSearchCV(
            estimator=model_instance,
            param_distributions=param_grid,
            n_iter=min(n_iter, np.prod([len(v) for v in param_grid.values()])),
            scoring=scoring,
            cv=cv_folds,
            random_state=42,
            n_jobs=-1
        )
        
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        best_params = search.best_params_
        best_score = search.best_score_
        
        logger.info(f"Tuning finished in {time.time()-start_t:.2f}s. Best score: {best_score:.4f}")
        return best_model, best_params, best_score
