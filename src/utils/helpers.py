"""
Helper functions and utilities for the AI Data Scientist Agent
"""

import time
import base64
import pandas as pd
import numpy as np
from typing import Dict, Any, Union

def format_bytes(size: int) -> str:
    """Format bytes into human-readable string (KB, MB, GB)."""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if abs(size) < 1024.0:
            return f"{size:3.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} PB"

def format_number(val: Union[int, float]) -> str:
    """Format large numbers with commas."""
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        if abs(val) < 0.001 and val != 0:
            return f"{val:.4e}"
        return f"{val:,.4f}"
    return str(val)

def generate_csv_download_link(df: pd.DataFrame, filename: str = "dataset.csv") -> str:
    """Generate a base64 download link for a pandas DataFrame."""
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    return f'<a href="data:file/csv;base64,{b64}" download="{filename}" class="cyber-download-btn">📥 Download {filename}</a>'

def timer_decorator(func):
    """Decorator to measure function execution time."""
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        duration = time.time() - start
        return result, duration
    return wrapper
