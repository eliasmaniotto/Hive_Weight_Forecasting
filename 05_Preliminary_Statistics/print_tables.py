"""Print descriptive, input-definition, split and diagnostic tables.

Output: outputs/, with autocorrelation in outputs/target_regressor_autocorrelation/.
Recalculates descriptive statistics from existing data; no model estimation.
Run this file directly; no options are needed.
"""

from pathlib import Path
import subprocess
import sys


def main():
    folder = Path(__file__).resolve().parent
    for script in (
        "01_Preliminary_Statistics.py",
        "02_Hive_Post_Cleaning_Statistics.py",
        "03_Interpolated_Weather_Statistics.py",
        "04_Target_Regressor_Autocorrelation.py",
        "05_Additional_Manuscript_Tables.py",
    ):
        subprocess.run([sys.executable, "-B", str(folder / script)], cwd=folder, check=True)


if __name__ == "__main__":
    main()
