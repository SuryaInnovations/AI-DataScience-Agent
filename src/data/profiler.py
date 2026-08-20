"""
Automatic Data Profiler
Extracts comprehensive statistical profiles, column classification, and data health scores.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple
from src.utils.helpers import format_bytes, format_number
from src.utils.logger import logger

class DataProfiler:
    """Calculates granular statistical profile and metadata for any dataset."""
    
    @classmethod
    def profile_dataset(cls, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate comprehensive profile dictionary for a DataFrame."""
        total_rows = len(df)
        total_cols = len(df.columns)
        memory_bytes = df.memory_usage(deep=True).sum()
        
        # Duplicate rows
        duplicate_rows = int(df.duplicated().sum())
        duplicate_pct = round((duplicate_rows / total_rows * 100), 2) if total_rows > 0 else 0
        
        # Missing values
        missing_per_col = df.isnull().sum().to_dict()
        total_missing = int(df.isnull().sum().sum())
        total_cells = total_rows * total_cols
        missing_pct = round((total_missing / total_cells * 100), 2) if total_cells > 0 else 0
        
        # Classify columns
        col_types = cls._classify_columns(df)
        
        # Numerical summary
        numerical_summary = cls._profile_numerical(df, col_types["numerical"])
        
        # Categorical summary
        categorical_summary = cls._profile_categorical(df, col_types["categorical"])
        
        # Calculate Data Quality Health Score (0 - 100)
        quality_score, quality_issues = cls._calculate_quality_score(
            total_rows, total_cols, total_missing, missing_pct, duplicate_rows, duplicate_pct, col_types
        )
        
        # Granular Column Profile Table
        column_table = []
        for col in df.columns:
            dtype_str = str(df[col].dtype)
            classified_type = "Unknown"
            for k, cols in col_types.items():
                if col in cols:
                    classified_type = k.capitalize()
                    break
            
            n_missing = int(df[col].isnull().sum())
            missing_rate = round((n_missing / total_rows * 100), 2) if total_rows > 0 else 0
            n_unique = int(df[col].nunique(dropna=True))
            
            sample_val = df[col].dropna().iloc[0] if not df[col].dropna().empty else "N/A"
            
            column_table.append({
                "Column": col,
                "Detected Type": classified_type,
                "Pandas Dtype": dtype_str,
                "Missing Count": n_missing,
                "Missing %": missing_rate,
                "Unique Values": n_unique,
                "Sample Value": str(sample_val)[:50]
            })
            
        profile = {
            "total_rows": total_rows,
            "total_columns": total_cols,
            "memory_usage_bytes": memory_bytes,
            "memory_usage_formatted": format_bytes(memory_bytes),
            "duplicate_rows": duplicate_rows,
            "duplicate_pct": duplicate_pct,
            "total_missing_cells": total_missing,
            "missing_pct": missing_pct,
            "column_types": col_types,
            "column_counts": {k: len(v) for k, v in col_types.items()},
            "column_table": pd.DataFrame(column_table),
            "numerical_summary": numerical_summary,
            "categorical_summary": categorical_summary,
            "quality_score": quality_score,
            "quality_issues": quality_issues
        }
        
        return profile

    @classmethod
    def _classify_columns(cls, df: pd.DataFrame) -> Dict[str, List[str]]:
        """Categorize columns into Numerical, Categorical, Datetime, Boolean, ID/Text."""
        numerical = []
        categorical = []
        datetime_cols = []
        boolean_cols = []
        id_or_text_cols = []
        
        for col in df.columns:
            series = df[col]
            n_unique = series.nunique(dropna=True)
            n_total = len(series)
            
            # Check boolean
            if pd.api.types.is_bool_dtype(series) or (n_unique == 2 and set(series.dropna().unique()).issubset({0, 1, '0', '1', True, False})):
                boolean_cols.append(col)
                continue
                
            # Check datetime
            if pd.api.types.is_datetime64_any_dtype(series):
                datetime_cols.append(col)
                continue
                
            # Try parsing date strings if object
            if series.dtype == 'object':
                sample = series.dropna().head(10).astype(str)
                if not sample.empty:
                    # Check common id names
                    col_lower = col.lower()
                    if any(id_token in col_lower for id_token in ['id', 'uuid', 'guid', 'code', 'key', 'index']) and n_unique > n_total * 0.8:
                        id_or_text_cols.append(col)
                        continue
                    
                    try:
                        # Test if date parseable
                        pd.to_datetime(sample, errors='raise', format='mixed')
                        datetime_cols.append(col)
                        continue
                    except Exception:
                        pass
            
            # Check numerical
            if pd.api.types.is_numeric_dtype(series):
                # If numeric but only contains ID pattern
                if any(id_token in col.lower() for id_token in ['id', 'uuid', 'code']) and n_unique == n_total:
                    id_or_text_cols.append(col)
                else:
                    numerical.append(col)
            else:
                # String / Object / Categorical
                if n_unique > n_total * 0.9 and n_total > 50:
                    id_or_text_cols.append(col)
                else:
                    categorical.append(col)
                    
        return {
            "numerical": numerical,
            "categorical": categorical,
            "datetime": datetime_cols,
            "boolean": boolean_cols,
            "id_or_text": id_or_text_cols
        }

    @classmethod
    def _profile_numerical(cls, df: pd.DataFrame, num_cols: List[str]) -> pd.DataFrame:
        """Compute advanced statistics for numerical columns."""
        if not num_cols:
            return pd.DataFrame()
            
        records = []
        for col in num_cols:
            s = df[col].dropna()
            if s.empty:
                continue
            
            mean_val = float(s.mean())
            std_val = float(s.std()) if len(s) > 1 else 0.0
            skew_val = float(s.skew()) if len(s) > 2 else 0.0
            kurt_val = float(s.kurtosis()) if len(s) > 3 else 0.0
            
            q25 = float(s.quantile(0.25))
            q50 = float(s.median())
            q75 = float(s.quantile(0.75))
            iqr = q75 - q25
            
            # Outlier count using IQR
            lower_bound = q25 - 1.5 * iqr
            upper_bound = q75 + 1.5 * iqr
            outlier_count = int(((s < lower_bound) | (s > upper_bound)).sum())
            outlier_pct = round((outlier_count / len(s) * 100), 2)
            
            records.append({
                "Feature": col,
                "Mean": round(mean_val, 4),
                "Std Dev": round(std_val, 4),
                "Min": round(float(s.min()), 4),
                "25%": round(q25, 4),
                "Median (50%)": round(q50, 4),
                "75%": round(q75, 4),
                "Max": round(float(s.max()), 4),
                "Skewness": round(skew_val, 3),
                "Kurtosis": round(kurt_val, 3),
                "IQR Outliers": outlier_count,
                "Outlier %": outlier_pct
            })
            
        return pd.DataFrame(records)

    @classmethod
    def _profile_categorical(cls, df: pd.DataFrame, cat_cols: List[str]) -> pd.DataFrame:
        """Compute statistics for categorical columns."""
        if not cat_cols:
            return pd.DataFrame()
            
        records = []
        for col in cat_cols:
            s = df[col].dropna()
            if s.empty:
                continue
                
            n_unique = int(s.nunique())
            mode_val = s.mode().iloc[0] if not s.mode().empty else "N/A"
            mode_freq = int((s == mode_val).sum())
            mode_pct = round((mode_freq / len(s) * 100), 2)
            
            records.append({
                "Feature": col,
                "Unique Count": n_unique,
                "Top Category": str(mode_val),
                "Top Frequency": mode_freq,
                "Dominance %": mode_pct
            })
            
        return pd.DataFrame(records)

    @classmethod
    def _calculate_quality_score(
        cls, rows: int, cols: int, missing: int, missing_pct: float, 
        dupes: int, dupe_pct: float, col_types: Dict[str, List[str]]
    ) -> Tuple[int, List[Dict[str, str]]]:
        """Calculates a dataset quality score from 0 to 100 and lists flagged issues."""
        score = 100
        issues = []
        
        # Missing values penalty
        if missing_pct > 30:
            score -= 30
            issues.append({"severity": "CRITICAL", "message": f"High missing data rate: {missing_pct}% of total cells are missing."})
        elif missing_pct > 10:
            score -= 15
            issues.append({"severity": "WARNING", "message": f"Moderate missing data rate: {missing_pct}% cells are missing."})
        elif missing_pct > 0:
            score -= 5
            issues.append({"severity": "INFO", "message": f"Minor missing data: {missing} cells missing ({missing_pct}%)."})
            
        # Duplicate rows penalty
        if dupe_pct > 15:
            score -= 20
            issues.append({"severity": "CRITICAL", "message": f"High duplicate rows: {dupes} rows ({dupe_pct}%) are exact duplicates."})
        elif dupe_pct > 2:
            score -= 10
            issues.append({"severity": "WARNING", "message": f"Duplicate rows detected: {dupes} rows ({dupe_pct}%)."})
        elif dupe_pct > 0:
            score -= 2
            issues.append({"severity": "INFO", "message": f"Found {dupes} duplicate rows."})
            
        # Feature sufficiency
        if rows < 50:
            score -= 20
            issues.append({"severity": "WARNING", "message": f"Small dataset size: only {rows} rows. High risk of model overfitting."})
            
        if cols < 2:
            score -= 30
            issues.append({"severity": "CRITICAL", "message": "Dataset has less than 2 columns; cannot build predictive models."})
            
        score = max(5, min(100, score))
        return score, issues
