"""
Dataset Ingestion and Multi-Format Loader
Supports CSV, Excel, Parquet, JSON with robust encoding and delimiter detection.
"""

import io
import os
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, Union
import pandas as pd
import numpy as np
from src.utils.logger import logger
from src.utils.helpers import format_bytes

class DataLoader:
    """Robust multi-format dataset loader."""
    
    ENCODINGS_TO_TRY = ["utf-8", "latin-1", "cp1252", "iso-8859-1"]
    
    @classmethod
    def load_file(cls, file_or_path: Union[str, Path, io.BytesIO], filename: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Load dataset from a file path or in-memory BytesIO object.
        Returns:
            Tuple of (DataFrame, metadata_dict)
        """
        if isinstance(file_or_path, (str, Path)):
            path = Path(file_or_path)
            file_name = filename or path.name
            file_size = path.stat().st_size if path.exists() else 0
            ext = path.suffix.lower()
        else:
            file_name = filename or "uploaded_dataset.csv"
            # Get buffer size
            file_or_path.seek(0, io.SEEK_END)
            file_size = file_or_path.tell()
            file_or_path.seek(0)
            ext = Path(file_name).suffix.lower()
            
        logger.info(f"Loading file: {file_name} ({format_bytes(file_size)})")
        
        df = None
        load_error = None
        
        if ext in [".csv", ".txt"]:
            df = cls._load_csv(file_or_path)
        elif ext in [".xlsx", ".xls"]:
            df = cls._load_excel(file_or_path)
        elif ext == ".parquet":
            df = pd.read_parquet(file_or_path)
        elif ext == ".json":
            df = pd.read_json(file_or_path)
        else:
            # Fallback: attempt CSV parsing
            try:
                df = cls._load_csv(file_or_path)
            except Exception as e:
                raise ValueError(f"Unsupported file extension '{ext}'. Please upload CSV or Excel.") from e
                
        if df is None or df.empty:
            raise ValueError(f"Failed to load dataset or dataset is empty from {file_name}")
            
        # Standardize textual missing representations first
        df = df.replace(['None', 'none', 'null', 'NULL', 'NA', 'N/A', 'nan', 'NaN', ' '], np.nan)
        
        # Clean truly blank rows and columns
        df = df.dropna(how='all').reset_index(drop=True)
        df = df.dropna(how='all', axis=1)
        
        # Auto-detect and parse currency / percentage formatted columns
        for col in df.select_dtypes(include=['object', 'string']).columns:
            s_non_null = df[col].dropna().astype(str).str.strip()
            if not s_non_null.empty:
                cleaned_s = s_non_null.str.replace(r'[₹$€£¥,%]', '', regex=True).str.strip()
                conv = pd.to_numeric(cleaned_s, errors='coerce')
                if conv.notnull().sum() / len(s_non_null) >= 0.70:
                    df[col] = pd.to_numeric(
                        df[col].astype(str).str.replace(r'[₹$€£¥,%]', '', regex=True).str.strip(),
                        errors='coerce'
                    )
            
        metadata = {
            "filename": file_name,
            "file_size_bytes": file_size,
            "file_size_formatted": format_bytes(file_size),
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns)
        }
        
        logger.info(f"Successfully loaded {file_name}: {len(df)} rows, {len(df.columns)} columns.")
        return df, metadata

    @classmethod
    def _load_csv(cls, file_or_path) -> pd.DataFrame:
        """Attempt loading CSV using standard delimiters and encodings without dropping valid rows."""
        # 1. First attempt: standard comma with C engine (fast and preserves quotes and multiline cells)
        for encoding in cls.ENCODINGS_TO_TRY:
            for sep in [',', '\t', ';', '|']:
                try:
                    if hasattr(file_or_path, 'seek'):
                        file_or_path.seek(0)
                    df = pd.read_csv(file_or_path, encoding=encoding, sep=sep, low_memory=False)
                    if len(df.columns) > 1 and len(df) > 0:
                        return df
                except Exception:
                    continue

        # 2. Second attempt: python engine with auto delimiter sniffer
        for encoding in cls.ENCODINGS_TO_TRY:
            try:
                if hasattr(file_or_path, 'seek'):
                    file_or_path.seek(0)
                df = pd.read_csv(file_or_path, encoding=encoding, sep=None, engine='python')
                if len(df) > 0:
                    return df
            except Exception:
                continue
                
        # 3. Fallback: load with standard utf-8
        if hasattr(file_or_path, 'seek'):
            file_or_path.seek(0)
        return pd.read_csv(file_or_path, encoding="utf-8", on_bad_lines="skip")

    @classmethod
    def _load_excel(cls, file_or_path) -> pd.DataFrame:
        """Load Excel files (.xlsx, .xls)."""
        if hasattr(file_or_path, 'seek'):
            file_or_path.seek(0)
        return pd.read_excel(file_or_path)
