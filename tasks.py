"""Task runner (Windows has no make). Usage: python tasks.py <task> [extra args]"""

import os
import subprocess
import sys
from pathlib import Path

PY = sys.executable
TASKS = {
    "test": [PY, "-m", "pytest", "-q"],
    "lint": [PY, "-m", "ruff", "check", "."],
    "train": [PY, "-m", "mini_inference.train"],
    "bench": [PY, "-m", "mini_inference.bench"],
    "gpt2": [PY, "-m", "mini_inference.compare_gpt2"],
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in TASKS:
        sys.exit(f"Tasks: {', '.join(TASKS)}")
    root = Path(__file__).parent
    env = {**os.environ, "PYTHONPATH": str(root / "src"), "PYTHONUNBUFFERED": "1"}
    sys.exit(subprocess.call(TASKS[sys.argv[1]] + sys.argv[2:], cwd=root, env=env))
