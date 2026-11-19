"""
src/evaluate.py
Modul evaluasi model: metrik evaluasi, confusion matrix, dan classification report.
"""

from pathlib import Path
from src.config import RESULTS_DIR, CLASSES


def evaluate_model(model, test_dataset, output_dir: Path = RESULTS_DIR):
    """
    Menghitung metrik evaluasi dan menyimpan hasil visualisasi/JSON.
    """
    # Placeholder: Implementasi kalkulasi confusion matrix dan JSON report
    pass


if __name__ == "__main__":
    print(f"Results directory: {RESULTS_DIR}")
