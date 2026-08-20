"""
Automated Feature Engineering Engine
Extracts datetime components, text metadata heuristics, numerical binning, and interaction features.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from src.utils.logger import logger

class FeatureEngineer:
    """Automated feature creation and transformation pipeline."""
    
    @classmethod
    def auto_engineer_features(
        cls,
        df: pd.DataFrame,
        target_col: Optional[str] = None,
        extract_datetime: bool = True,
        extract_text_stats: bool = True,
        create_bins: bool = True,
        drop_original_id_cols: bool = True
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Create domain and statistical features automatically.
        Returns:
            Tuple of (engineered_df, changelog_list)
        """
        res = df.copy()
        changelog = []
        
        # 1. Datetime feature extraction
        if extract_datetime:
            for col in res.columns:
                if col == target_col:
                    continue
                if pd.api.types.is_datetime64_any_dtype(res[col]):
                    dt = res[col]
                    res[f"{col}_Year"] = dt.dt.year
                    res[f"{col}_Month"] = dt.dt.month
                    res[f"{col}_Day"] = dt.dt.day
                    res[f"{col}_DayOfWeek"] = dt.dt.dayofweek
                    res[f"{col}_IsWeekend"] = dt.dt.dayofweek.isin([5, 6]).astype(int)
                    res[f"{col}_Quarter"] = dt.dt.quarter
                    res.drop(columns=[col], inplace=True)
                    changelog.append(f"Decomposed datetime '{col}' into Year, Month, Day, DayOfWeek, IsWeekend, Quarter.")
                elif res[col].dtype == 'object':
                    # Try datetime parse if column name indicates date/time
                    col_l = col.lower()
                    if any(t in col_l for t in ['date', 'time', 'timestamp', 'created', 'joined', 'dob']):
                        try:
                            parsed_dt = pd.to_datetime(res[col], errors='coerce')
                            if parsed_dt.notnull().sum() > len(res) * 0.7:
                                res[f"{col}_Year"] = parsed_dt.dt.year.fillna(-1).astype(int)
                                res[f"{col}_Month"] = parsed_dt.dt.month.fillna(-1).astype(int)
                                res[f"{col}_Day"] = parsed_dt.dt.day.fillna(-1).astype(int)
                                res[f"{col}_DayOfWeek"] = parsed_dt.dt.dayofweek.fillna(-1).astype(int)
                                res.drop(columns=[col], inplace=True)
                                changelog.append(f"Parsed & extracted datetime features from '{col}'.")
                        except Exception:
                            pass

        # 2. Text column metadata statistics
        if extract_text_stats:
            for col in res.select_dtypes(include=['object', 'string']).columns:
                if col == target_col:
                    continue
                series = res[col].dropna().astype(str)
                if not series.empty:
                    avg_len = series.apply(len).mean()
                    # If long text strings (> 40 chars avg), extract text heuristics
                    if avg_len > 40:
                        res[f"{col}_CharLength"] = res[col].astype(str).apply(len)
                        res[f"{col}_WordCount"] = res[col].astype(str).apply(lambda s: len(s.split()))
                        res[f"{col}_DigitCount"] = res[col].astype(str).apply(lambda s: sum(c.isdigit() for c in s))
                        changelog.append(f"Extracted NLP metadata (CharLength, WordCount, DigitCount) from long text feature '{col}'.")

        # 3. Numerical Binning for continuous variables (e.g. Age, Income)
        if create_bins:
            num_cols = res.select_dtypes(include=[np.number]).columns
            for col in num_cols:
                if col == target_col:
                    continue
                col_l = col.lower()
                s = res[col].dropna()
                if 'age' in col_l and s.nunique() > 10:
                    bins = [0, 18, 30, 45, 60, 120]
                    labels = ['<18', '18-30', '31-45', '46-60', '60+']
                    res[f"{col}_Group"] = pd.cut(res[col], bins=bins, labels=labels, right=False).astype(str)
                    changelog.append(f"Created categorical age binning '{col}_Group'.")
                elif ('income' in col_l or 'salary' in col_l) and s.nunique() > 20:
                    try:
                        res[f"{col}_Quartile"] = pd.qcut(res[col], q=4, labels=['Low', 'Medium-Low', 'Medium-High', 'High'], duplicates='drop').astype(str)
                        changelog.append(f"Created categorical income quartile binning '{col}_Quartile'.")
                    except Exception:
                        pass
                        
        # 4. Remove high-cardinality unique ID columns
        if drop_original_id_cols:
            id_cols_to_drop = []
            for col in res.columns:
                if col == target_col:
                    continue
                col_l = col.lower()
                if any(t in col_l for t in ['customerid', 'user_id', 'id', 'uuid', 'guid', 'property_id']) and res[col].nunique() > len(res) * 0.7:
                    id_cols_to_drop.append(col)
            if id_cols_to_drop:
                res.drop(columns=id_cols_to_drop, inplace=True)
                changelog.append(f"Excluded high-cardinality identifier columns from feature matrix: {', '.join(id_cols_to_drop)}")
                
        if not changelog:
            changelog.append("No additional engineered features required.")
            
        return res, changelog
