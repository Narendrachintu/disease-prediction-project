from pathlib import Path
import runpy
import sys


ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"

sys.path.insert(0, str(SRC_DIR))
runpy.run_path(str(SRC_DIR / "app.py"), run_name="__main__")
