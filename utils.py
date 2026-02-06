#This code sets up logging, finds files in a directory by extension, and saves query results to JSON files.
#It also checks whether Tesseract OCR is properly installed and working.

import logging
import json
from pathlib import Path
from typing import List, Dict, Any
from config import LOG_FILE, LOG_LEVEL

def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL),
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(LOG_FILE),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def get_files_in_directory(directory: Path, extensions: List[str]) -> List[Path]:
    """Get all files with specified extensions in directory"""
    files = []
    for ext in extensions:
        files.extend(directory.glob(f"*.{ext}"))
        files.extend(directory.glob(f"*.{ext.upper()}"))
    return sorted(files)

def save_results(results: Dict[str, Any], filename: str):
    """Save query results to JSON file"""
    from config import OUTPUT_DIR
    output_path = OUTPUT_DIR / "results" / f"{filename}.json"
    output_path.parent.mkdir(exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"Results saved to: {output_path}")

def validate_tesseract():
    """Validate Tesseract installation"""
    import subprocess
    from config import TESSERACT_PATH
    
    try:
        # Set tesseract path if on Windows
        import pytesseract
        if TESSERACT_PATH:
            pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
        
        # Test tesseract
        result = subprocess.run(['tesseract', '--version'], 
                              capture_output=True, text=True)
        return True
    except Exception as e:
        print(f"Tesseract validation failed: {e}")
        return False
