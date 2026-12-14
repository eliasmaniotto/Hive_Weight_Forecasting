"""Print accuracy, pairwise DM, H versus HW DM and MCS tables.

Output: manuscript_tables/. Uses saved results; does not rerun DM or MCS.
Run this file directly; no options or model retraining are needed.
"""

from pathlib import Path
import subprocess
import sys


def main():
    folder = Path(__file__).resolve().parent
    subprocess.run(
        [sys.executable, "-B", str(folder / "04_Export_Manuscript_Tables.py")],
        cwd=folder,
        check=True,
    )


if __name__ == "__main__":
    main()
