"""Support shared CPU helpers in pytest and standard-library test discovery."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
