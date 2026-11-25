import os
from pathlib import Path

import torch


PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_DIR / "data" / "raw"
VECTOR_DB_DIR = PROJECT_DIR / "vector_db"
COLLECTION_NAME = "manufacturing_knowledge"

API_HOST = os.getenv("MANUFACTURINGIQ_API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("MANUFACTURINGIQ_API_PORT", "8004"))

if torch.cuda.is_available():
    DEVICE = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"
