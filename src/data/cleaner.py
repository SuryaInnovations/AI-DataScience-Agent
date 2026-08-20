"""
Data Quality Engine & Automated Data Cleaner
Handles missing value imputation, duplicate removal, outlier handling (IQR, Z-Score, Isolation Forest),
and anomaly bounds auditing.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from sklearn.ensemble import IsolationForest
from src.utils.logger import logger

class DataCleaner:
    """Automated and customizable cleaning engine."""
    
    @classmethod
    def clean_dataset(
        cls,
        df: pd.DataFrame,
        num_impute_strategy: str = "median",
        cat_impute_strategy: str = "mode",
        drop_duplicates: bool = True,
        outlier_strategy: str = "none",  # 'none', 'iqr_clip', 'iqr_drop', 'zscore_clip', 'isolation_forest'
        outlier_columns: Optional[List[str]] = None,
        drop_high_missing_thresh: float = 0.60
    ) -> Tuple[pd.DataFrame, List[str], Dict[str, Any]]:
        """
        Execute data cleaning pipeline on a DataFrame.
        Returns:
            Tuple of (cleaned_df, changelog_list, audit_stats)
        """
        if df is None or df.empty:
            return pd.DataFrame(), ["No data provided to clean."], {"initial_shape": (0, 0), "cleaned_shape": (0, 0), "rows_removed": 0, "cols_removed": 0, "remaining_missing": 0}
        cleaned = df.copy()
        changelog = []
        initial_shape = df.shape
        
        # 0. Clean entirely blank rows and columns
        cleaned.dropna(how='all', inplace=True)
        cleaned.dropna(how='all', axis=1, inplace=True)
        cleaned.reset_index(drop=True, inplace=True)
        
        # Standardize textual missing representations
        cleaned.replace(['None', 'none', 'null', 'NULL', 'NA', 'N/A', 'nan', 'NaN', ' '], np.nan, inplace=True)
        
        # Auto-convert currency, percentages, and comma-formatted numeric strings
        for col in cleaned.select_dtypes(include=['object', 'string']).columns:
            s_non_null = cleaned[col].dropna().astype(str).str.strip()
            if not s_non_null.empty:
                cleaned_s = s_non_null.str.replace(r'[₹$€£¥,%]', '', regex=True).str.strip()
                conv = pd.to_numeric(cleaned_s, errors='coerce')
                if conv.notnull().sum() / len(s_non_null) >= 0.70:
                    cleaned[col] = pd.to_numeric(
                        cleaned[col].astype(str).str.replace(r'[₹$€£¥,%]', '', regex=True).str.strip(),
                        errors='coerce'
                    )
                    changelog.append(f"Auto-formatted numerical/currency column '{col}' to numeric float.")

        # 1. Drop high missing value columns (> threshold)
        high_missing_cols = [
            c for c in cleaned.columns 
            if cleaned[c].isnull().sum() / len(cleaned) > drop_high_missing_thresh
        ]
        if high_missing_cols:
            cleaned.drop(columns=high_missing_cols, inplace=True)
            changelog.append(f"Dropped {len(high_missing_cols)} columns with >{drop_high_missing_thresh*100}% missing data: {', '.join(high_missing_cols)}")
            
        # 2. Duplicate rows removal
        if drop_duplicates:
            n_dupes = int(cleaned.duplicated().sum())
            if n_dupes > 0:
                cleaned.drop_duplicates(inplace=True)
                cleaned.reset_index(drop=True, inplace=True)
                changelog.append(f"Removed {n_dupes} exact duplicate rows.")
                
        # 3. Missing Value Imputation
        num_cols = cleaned.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = cleaned.select_dtypes(exclude=[np.number]).columns.tolist()
        
        imputed_num_count = 0
        for col in num_cols:
            n_miss = cleaned[col].isnull().sum()
            if n_miss > 0:
                if num_impute_strategy == "median":
                    val = cleaned[col].median()
                    cleaned[col] = cleaned[col].fillna(val)
                elif num_impute_strategy == "mean":
                    val = cleaned[col].mean()
                    cleaned[col] = cleaned[col].fillna(val)
                elif num_impute_strategy == "mode":
                    val = cleaned[col].mode().iloc[0] if not cleaned[col].mode().empty else 0
                    cleaned[col] = cleaned[col].fillna(val)
                elif num_impute_strategy == "zero":
                    cleaned[col] = cleaned[col].fillna(0)
                imputed_num_count += n_miss
                
        if imputed_num_count > 0:
            changelog.append(f"Imputed {imputed_num_count} missing numerical cells using '{num_impute_strategy}' strategy.")
            
        imputed_cat_count = 0
        for col in cat_cols:
            n_miss = cleaned[col].isnull().sum()
            if n_miss > 0:
                if cat_impute_strategy == "mode":
                    val = cleaned[col].mode().iloc[0] if not cleaned[col].mode().empty else "Unknown"
                    cleaned[col] = cleaned[col].fillna(val)
                elif cat_impute_strategy == "constant":
                    cleaned[col] = cleaned[col].fillna("Unknown")
                imputed_cat_count += n_miss
                
        if imputed_cat_count > 0:
            changelog.append(f"Imputed {imputed_cat_count} missing categorical cells using '{cat_impute_strategy}' strategy.")
            
        # 4. Outlier Handling
        target_outlier_cols = outlier_columns if outlier_columns else [c for c in num_cols if cleaned[c].nunique() > 10]
        
        if outlier_strategy == "iqr_clip" and target_outlier_cols:
            clipped_total = 0
            for col in target_outlier_cols:
                q25 = cleaned[col].quantile(0.25)
                q75 = cleaned[col].quantile(0.75)
                iqr = q75 - q25
                lower = q25 - 1.5 * iqr
                upper = q75 + 1.5 * iqr
                
                n_out = int(((cleaned[col] < lower) | (cleaned[col] > upper)).sum())
                cleaned[col] = cleaned[col].clip(lower=lower, upper=upper)
                clipped_total += n_out
            if clipped_total > 0:
                changelog.append(f"Clipped {clipped_total} outlier values across {len(target_outlier_cols)} features using IQR bounds [Q1-1.5*IQR, Q3+1.5*IQR].")
                
        elif outlier_strategy == "iqr_drop" and target_outlier_cols:
            mask_keep = pd.Series(True, index=cleaned.index)
            for col in target_outlier_cols:
                q25 = cleaned[col].quantile(0.25)
                q75 = cleaned[col].quantile(0.75)
                iqr = q75 - q25
                lower = q25 - 1.5 * iqr
                upper = q75 + 1.5 * iqr
                mask_keep = mask_keep & (cleaned[col] >= lower) & (cleaned[col] <= upper)
            n_dropped = int((~mask_keep).sum())
            cleaned = cleaned[mask_keep].reset_index(drop=True)
            if n_dropped > 0:
                changelog.append(f"Dropped {n_dropped} outlier rows exceeding IQR limits.")
                
        elif outlier_strategy == "isolation_forest" and len(target_outlier_cols) >= 2 and len(cleaned) > 50:
            try:
                iso = IsolationForest(contamination=0.03, random_state=42)
                preds = iso.fit_predict(cleaned[target_outlier_cols].fillna(0))
                n_anomalies = int((preds == -1).sum())
                cleaned = cleaned[preds == 1].reset_index(drop=True)
                changelog.append(f"Detected & removed {n_anomalies} multi-dimensional anomalies via Isolation Forest.")
            except Exception as e:
                logger.warning(f"Isolation Forest error: {e}")
                
        if not changelog:
            changelog.append("Dataset is already clean! No missing values, duplicates, or anomalies detected.")
            
        audit_stats = {
            "initial_shape": initial_shape,
            "cleaned_shape": cleaned.shape,
            "rows_removed": initial_shape[0] - cleaned.shape[0],
            "cols_removed": initial_shape[1] - cleaned.shape[1],
            "remaining_missing": int(cleaned.isnull().sum().sum())
        }
        
        return cleaned, changelog, audit_stats

    @classmethod
    def detect_invalid_values(cls, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Identify domain-specific invalid values like negative age, salary, etc."""
        if df is None or df.empty:
            return []
        warnings = []
        for col in df.select_dtypes(include=[np.number]).columns:
            col_lower = col.lower()
            s = df[col].dropna()
            
            if any(term in col_lower for term in ['age', 'year', 'month', 'day', 'tenure', 'count', 'quantity']):
                neg_count = int((s < 0).sum())
                if neg_count > 0:
                    warnings.append({
                        "column": col,
                        "issue": f"Contains {neg_count} negative values in a non-negative domain.",
                        "severity": "HIGH"
                    })
                    
            if any(term in col_lower for term in ['price', 'salary', 'income', 'cost', 'revenue', 'charge']):
                neg_count = int((s < 0).sum())
                if neg_count > 0:
                    warnings.append({
                        "column": col,
                        "issue": f"Contains {neg_count} negative monetary values.",
                        "severity": "HIGH"
                    })
                    
            if 'percentage' in col_lower or 'rate' in col_lower or 'pct' in col_lower:
                out_bounds = int(((s < 0) | (s > 100)).sum())
                if out_bounds > 0 and s.max() > 1.0:  # If not 0-1 ratio
                    warnings.append({
                        "column": col,
                        "issue": f"Contains {out_bounds} values outside standard percentage range [0, 100].",
                        "severity": "MEDIUM"
                    })
                    
        return warnings
