"""
Feature Encoding & Scaling Pipeline
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, LabelEncoder, StandardScaler, RobustScaler, MinMaxScaler
from src.utils.logger import logger

class FeaturePreprocessor:
    """Encodes categorical features and scales numerical features for ML models."""
    
    def __init__(self, scaling_method: str = "standard", max_onehot_cardinality: int = 15):
        self.scaling_method = scaling_method
        self.max_onehot_cardinality = max_onehot_cardinality
        self.scaler = None
        self.label_encoders = {}
        self.target_encoder = None
        self.feature_names = []
        self.categorical_cols = []
        self.numerical_cols = []
        self.onehot_columns = []
        self.ordinal_columns = []
        
    def fit_transform(
        self, df: pd.DataFrame, target_col: Optional[str] = None
    ) -> Tuple[pd.DataFrame, Optional[np.ndarray], List[str]]:
        """
        Fit encoders/scalers and transform the DataFrame.
        Returns:
            Tuple of (X_transformed_df, y_array, feature_names)
        """
        X = df.copy()
        y = None
        
        if target_col and target_col in X.columns:
            # Drop rows where target itself is missing/NaN
            valid_mask = X[target_col].notnull()
            if not valid_mask.all():
                X = X[valid_mask].reset_index(drop=True)
                
            y_raw = X[target_col].copy()
            X.drop(columns=[target_col], inplace=True)
            
            # Encode Target if categorical
            if not pd.api.types.is_numeric_dtype(y_raw) or (y_raw.nunique() < 10 and not pd.api.types.is_float_dtype(y_raw)):
                self.target_encoder = LabelEncoder()
                y = self.target_encoder.fit_transform(np.asarray(y_raw.astype(str)))
            else:
                y = pd.to_numeric(y_raw, errors='coerce').fillna(0).values.astype(float)
                
        # Identify feature types
        self.numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
        
        # 1. Process Categorical Columns
        encoded_dfs = []
        
        for col in self.categorical_cols:
            s = X[col].astype(str).fillna("Missing")
            n_unique = s.nunique()
            
            if n_unique <= self.max_onehot_cardinality:
                # One-Hot Encode
                dummies = pd.get_dummies(s, prefix=col, drop_first=True, dtype=int)
                encoded_dfs.append(dummies)
                self.onehot_columns.append(col)
            else:
                # Ordinal Encode for high cardinality
                oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
                encoded_col = oe.fit_transform(np.asarray(s).reshape(-1, 1))
                df_ord = pd.DataFrame(encoded_col, columns=[col], index=X.index)
                encoded_dfs.append(df_ord)
                self.label_encoders[col] = oe
                self.ordinal_columns.append(col)
                
        # 2. Process Numerical Columns
        if self.numerical_cols:
            num_data = X[self.numerical_cols].fillna(0)
            if self.scaling_method == "standard":
                self.scaler = StandardScaler()
            elif self.scaling_method == "robust":
                self.scaler = RobustScaler()
            elif self.scaling_method == "minmax":
                self.scaler = MinMaxScaler()
            else:
                self.scaler = None
                
            if self.scaler is not None:
                scaled_num = self.scaler.fit_transform(num_data)
                df_num = pd.DataFrame(scaled_num, columns=self.numerical_cols, index=X.index)
            else:
                df_num = num_data
            encoded_dfs.insert(0, df_num)
            
        if encoded_dfs:
            X_transformed = pd.concat(encoded_dfs, axis=1)
        else:
            X_transformed = pd.DataFrame(index=X.index)
            
        self.feature_names = list(X_transformed.columns)
        return X_transformed, y, self.feature_names

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new/unseen data using fitted parameters."""
        X = df.copy()
        encoded_dfs = []
        
        # Categorical
        for col in self.categorical_cols:
            if col in X.columns:
                s = X[col].astype(str).fillna("Missing")
                if col in self.onehot_columns:
                    dummies = pd.get_dummies(s, prefix=col, drop_first=True, dtype=int)
                    encoded_dfs.append(dummies)
                elif col in self.ordinal_columns and col in self.label_encoders:
                    oe = self.label_encoders[col]
                    encoded_col = oe.transform(np.asarray(s).reshape(-1, 1))
                    df_ord = pd.DataFrame(encoded_col, columns=[col], index=X.index)
                    encoded_dfs.append(df_ord)
                    
        # Numerical
        if self.numerical_cols:
            avail_num = [c for c in self.numerical_cols if c in X.columns]
            num_data = X[avail_num].fillna(0)
            if self.scaler is not None:
                scaled = self.scaler.transform(num_data)
                df_num = pd.DataFrame(scaled, columns=avail_num, index=X.index)
            else:
                df_num = num_data
            encoded_dfs.insert(0, df_num)
            
        if encoded_dfs:
            X_transformed = pd.concat(encoded_dfs, axis=1)
        else:
            X_transformed = pd.DataFrame(index=X.index)
            
        # Align with fitted feature names
        for feat in self.feature_names:
            if feat not in X_transformed.columns:
                X_transformed[feat] = 0
                
        return X_transformed[self.feature_names]
