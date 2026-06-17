# utils/data_loader.py — Load hasil model dari file JSON atau mock data


import json
from pathlib import Path
from config import MOCK_RESULTS, MOCK_TRAINING


def load_results() -> dict:
    """
    Load hasil evaluasi model.
    Prioritas: data/results.json → MOCK_RESULTS

    Cara export dari notebook Colab:
        import json
        results_to_save = {
            "Decision Tree + TF-IDF": {
                "accuracy": float(acc_baseline),
                "f1_sdg2" : float(report_baseline["SDG 2"]["f1-score"]),
                ...
            },
            ...
        }
        with open("data/results.json","w") as f:
            json.dump(results_to_save, f, indent=2)
    """
    json_path = Path("data/results.json")
    if json_path.exists():
        with open(json_path) as f:
            return json.load(f)
    return MOCK_RESULTS


def load_training_history() -> dict:
    """
    Load training history (loss & acc per epoch).
    Prioritas: data/training.json → MOCK_TRAINING

    Cara export dari notebook Colab:
        training_to_save = {
            "BERT"      : bert_history,
            "DistilBERT": distilbert_history,
        }
        with open("data/training.json","w") as f:
            json.dump(training_to_save, f, indent=2)
    """
    json_path = Path("data/training.json")
    if json_path.exists():
        with open(json_path) as f:
            return json.load(f)
    return MOCK_TRAINING


def get_best_model(results: dict) -> str:
    """Kembalikan nama model dengan F1-Macro tertinggi."""
    return max(results, key=lambda m: results[m]["f1_macro"])