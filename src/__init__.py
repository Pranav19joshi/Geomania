"""
Geomania — geolocation inference package.

Importing this package points the library download caches at <project>/.cache
so nothing lands in the user's home folder. It has to happen here: this runs
before any src.* module imports open_clip / huggingface_hub, and those read
these variables once, at import time.
"""

import os
from pathlib import Path

_CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"

os.environ["HF_HOME"]      = str(_CACHE_DIR / "huggingface")
os.environ["HF_HUB_CACHE"] = str(_CACHE_DIR / "huggingface" / "hub")
os.environ["HF_XET_CACHE"] = str(_CACHE_DIR / "huggingface" / "xet")
os.environ["TORCH_HOME"]   = str(_CACHE_DIR / "torch")
