"""One command for the five native surfaces. Run in a fresh working directory."""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    for name in ("native", "dedup", "build", "parquet"):
        subprocess.run(
            [sys.executable, str(Path(__file__).with_name(name + ".py"))], check=True
        )
