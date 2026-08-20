"""
File Security & Upload Validator
"""

import os
from pathlib import Path
from typing import Tuple, Optional
from src.utils.config import ALLOWED_EXTENSIONS, MAX_UPLOAD_SIZE_MB

class DataValidator:
    """Validates file upload integrity, extensions, and memory bounds."""
    
    @classmethod
    def validate_file(cls, filename: str, file_size_bytes: int) -> Tuple[bool, Optional[str]]:
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            return False, f"Unsupported file type '{ext}'. Allowed extensions: {', '.join(ALLOWED_EXTENSIONS)}"
            
        max_bytes = MAX_UPLOAD_SIZE_MB * 1024 * 1024
        if file_size_bytes > max_bytes:
            return False, f"File size exceeds maximum allowed threshold of {MAX_UPLOAD_SIZE_MB}MB."
            
        return True, None
