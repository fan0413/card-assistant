"""Writable portable application directory, also when frozen by PyInstaller."""
from pathlib import Path
import sys

ROOT = Path(sys.executable).resolve().parent if getattr(sys,'frozen',False) else Path(__file__).resolve().parent
