"""Convenience launcher for Windows. Installs nothing automatically."""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "dashboard.py")], cwd=ROOT, check=False)
