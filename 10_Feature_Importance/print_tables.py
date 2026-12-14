"""Print the current main-text and appendix permutation-importance tables.

Outputs: fixed_model_permutation_ten_seed/.
Uses saved summaries; does not repeat permutations or retrain models.
Run this file directly; no options are needed.
"""

from pathlib import Path
import subprocess
import sys


def main():
    folder = Path(__file__).resolve().parent
    subprocess.run(
        [sys.executable, "-B", str(folder / "08_export_permutation_tables.py")],
        cwd=folder,
        check=True,
    )


if __name__ == "__main__":
    main()
